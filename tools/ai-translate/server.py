#!/usr/bin/env python3
"""AI manga translation proxy for Komikku.

Local llama-swap (OpenAI-compatible) pipeline, no external cloud:
  page image -> RapidOCR (exact line boxes, CPU) -> grouped speech blocks
             -> qwen4:35b-a3b translation with manga context/glossary
  raw text   -> translation only

Deps: pip install -r requirements.txt (rapidocr_onnxruntime, pillow, numpy)
Run:  venv/bin/python server.py [--host 127.0.0.1] [--port 8765]
Env: LLAMA_SWAP_URL (default http://127.0.0.1:8080/v1),
     OCR_MODEL (qwen4:35b-a3b fallback if RapidOCR finds no text),
     TRANSLATE_MODEL (qwen4:35b-a3b, or translategemma:12b),
     TRANSLATE_API_TOKEN (optional Bearer, empty = open),
     TRANSLATE_CACHE_DIR (default ./cache, "" disables),
     TRANSLATE_DEBUG_DIR (optional save uploaded page images for debugging).
"""
import argparse
import base64
import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

LLAMA_URL = os.environ.get("LLAMA_SWAP_URL", "http://127.0.0.1:8080/v1").rstrip("/")
OCR_MODEL = os.environ.get("OCR_MODEL", "qwen4:35b-a3b")
TRANSLATE_MODEL = os.environ.get("TRANSLATE_MODEL", "qwen4:35b-a3b")
API_TOKEN = os.environ.get("TRANSLATE_API_TOKEN", "")
CACHE_DIR = Path(os.environ.get("TRANSLATE_CACHE_DIR", "./cache")) if os.environ.get("TRANSLATE_CACHE_DIR", "./cache") else None
DEBUG_DIR = Path(os.environ["TRANSLATE_DEBUG_DIR"]) if os.environ.get("TRANSLATE_DEBUG_DIR") else None
DEFAULT_GLOSSARY = os.environ.get("TRANSLATE_GLOSSARY", "")
VISION_REFINE = os.environ.get("VISION_REFINE", "1") == "1"
VISION_BATCH = 16
CHUNK_CHARS = 1500
SENTENCE_RE = re.compile(r"(?<=[.!?。！？\n])\s+")
OCR_PROMPT = "Transcribe all text in this manga page exactly, preserving line order. Output only the transcribed text."
RAPID_TILE_HEIGHT = 2000
RAPID_TILE_OVERLAP = 200

_RAPID = None
_OCR_LOCK = threading.Lock()

LANG_NAMES = {
    "en": "English", "ru": "Russian", "ja": "Japanese", "ko": "Korean",
    "zh-Hans": "Simplified Chinese", "zh-Hant": "Traditional Chinese",
    "fr": "French", "de": "German", "es": "Spanish",
}


def chat(model, messages, max_tokens=1024, extra=None):
    body = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens}
    if extra:
        body.update(extra)
    req = urllib.request.Request(
        f"{LLAMA_URL}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            return json.load(resp)["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"llama-swap {e.code}: {e.read()[:300].decode('utf-8', 'replace')}") from e


def chunk_text(text, limit=CHUNK_CHARS):
    chunks, current = [], ""
    for piece in SENTENCE_RE.split(text.strip()):
        if not piece:
            continue
        if len(current) + len(piece) + 1 > limit and current:
            chunks.append(current)
            current = piece
        else:
            current = f"{current} {piece}".strip() if current else piece
    if current:
        chunks.append(current)
    return chunks


def system_prompt(source_lang, target_lang, glossary=None):
    src = LANG_NAMES.get(source_lang, source_lang)
    dst = LANG_NAMES.get(target_lang, target_lang)
    terms = [t.strip() for t in (glossary or "").split(",") if t.strip()]
    if target_lang == "ru":
        prompt = (
            f"Ты профессиональный переводчик корейских вебтунов и манги на русский язык "
            f"(исходный язык: {src}). Переводи диалоги естественно, точно и с учётом контекста, "
            "сохраняя смысл, тон, стиль и имена собственные. Названия компаний, брендов, "
            "продуктов, моделей и имена собственные НЕ переводи как обычные слова: сохраняй их "
            "в оригинальном латинском написании или используй единую транслитерацию "
            "(например, Fantasy — это компания/бренд, а не «фантастика»; Sunyang Card, "
            "HW Motors, Escuilo — названия). Не добавляй пояснений и не опускай детали."
        )
        if terms:
            prompt += " Глоссарий (сохраняй именно так): " + "; ".join(terms) + "."
        return prompt
    prompt = (
        f"You are a professional manga/webtoon translator translating from {src} to {dst}. "
        "Translate dialogue naturally and accurately, using context and keeping the tone. "
        "Do NOT translate company names, brands, products, model names or proper names as ordinary "
        "words: keep them in their original Latin spelling or consistent transliteration "
        "(e.g. Fantasy is a company/brand, not the genre 'fantasy'). "
        "Do not add explanations and do not omit details."
    )
    if terms:
        prompt += " Glossary (keep as is): " + "; ".join(terms) + "."
    return prompt


def translate_text(text, source_lang, target_lang, model=None, glossary=None):
    if not text.strip():
        return ""
    model = model or TRANSLATE_MODEL
    if "translategemma" in model:
        kwargs = {"source_lang_code": source_lang, "target_lang_code": target_lang}
        return "\n\n".join(
            chat(model, [{"role": "user", "content": chunk}], max_tokens=2048,
                 extra={"chat_template_kwargs": kwargs}).strip() for chunk in chunk_text(text)
        )
    return chat(
        model,
        [
            {"role": "system", "content": system_prompt(source_lang, target_lang, glossary)},
            {"role": "user", "content": text},
        ],
        max_tokens=2048,
    ).strip()


def translate_regions(regions, source_lang, target_lang, glossary=None):
    """Translate all region texts in one context-aware request, preserving order."""
    if not regions:
        return []
    texts = [r["text"] for r in regions]
    model = TRANSLATE_MODEL
    if "translategemma" in model:
        return [translate_text(t, source_lang, target_lang, model, glossary) for t in texts]
    system = system_prompt(source_lang, target_lang, glossary) + (
        ' Ответ верни строго в JSON: {"translations":["...", ...]} — по одной строке перевода '
        "на каждую строку из lines, в том же порядке."
    )
    raw = chat(
        model,
        [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps({"lines": texts}, ensure_ascii=False)},
        ],
        max_tokens=max(1024, 256 * len(texts)),
    )
    try:
        start, end = raw.find("{"), raw.rfind("}") + 1
        data = json.loads(raw[start:end])
        translations = data.get("translations") or data.get("lines") or []
        if isinstance(translations, list) and len(translations) == len(texts):
            return [str(t).strip() for t in translations]
    except (ValueError, TypeError, json.JSONDecodeError):
        pass
    # Fallback: translate each line individually.
    return [translate_text(t, source_lang, target_lang, model, glossary) for t in texts]


def ocr_regions(image_b64, model=OCR_MODEL):
    """Fallback: text regions with bbox [x_min, y_min, x_max, y_max] in 0..1000 coords."""
    prompt = ('Find all text regions in this manga page. Reply ONLY with JSON: '
              '{"regions":[{"text":"...","bbox":[x_min,y_min,x_max,y_max]}]}. '
              'Coordinates are integers 0-1000 relative to image width/height.')
    raw = chat(model, [{"role": "user", "content": [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
    ]}], max_tokens=1024)
    start, end = raw.find("{"), raw.rfind("}") + 1
    out = []
    for r in json.loads(raw[start:end]).get("regions", []):
        bbox = [int(v) for v in r.get("bbox") or r.get("bbox_2d") or []]
        if r.get("text") and len(bbox) == 4:
            out.append({"text": r["text"], "bbox": bbox})
    return out


def ocr_page(image_b64, model=OCR_MODEL):
    return chat(model, [{"role": "user", "content": [
        {"type": "text", "text": OCR_PROMPT},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
    ]}], max_tokens=1024)


def ocr_translate_regions(image_b64, source_lang, target_lang, glossary=None, model=OCR_MODEL):
    """Fallback when RapidOCR finds no text: OCR+translation with a vision model."""
    src = LANG_NAMES.get(source_lang, source_lang)
    dst = LANG_NAMES.get(target_lang, target_lang)
    terms = (" Glossary: " + glossary + ".") if glossary else ""
    prompt = (
        f"Find all text regions in this manga page. For each region transcribe the text "
        f"and translate it from {src} ({source_lang}) to {dst} ({target_lang}). "
        "Keep company/brand/proper names as names, do not translate them as ordinary words."
        f"{terms} "
        'Reply ONLY with JSON: {"regions":[{"text":"...","translated_text":"...",'
        '"bbox":[x_min,y_min,x_max,y_max]}]}. '
        "Coordinates are integers 0-1000 relative to image width/height."
    )
    raw = chat(model, [{"role": "user", "content": [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
    ]}], max_tokens=2048)
    start, end = raw.find("{"), raw.rfind("}") + 1
    out = []
    for r in json.loads(raw[start:end]).get("regions", []):
        bbox = [int(v) for v in r.get("bbox") or r.get("bbox_2d") or []]
        text = r.get("text") or ""
        translated = r.get("translated_text") or ""
        if translated and len(bbox) == 4:
            out.append({"text": text, "translated_text": translated, "bbox": bbox})
    if not out:
        for r in ocr_regions(image_b64):
            out.append({**r, "translated_text": translate_text(r["text"], source_lang, target_lang, glossary=glossary)})
    return out


def _rapid_engine():
    global _RAPID
    if _RAPID is None:
        from rapidocr_onnxruntime import RapidOCR  # optional dependency
        _RAPID = RapidOCR()
    return _RAPID


def group_ocr_lines(lines):
    """Merge OCR lines that belong to the same text block / speech bubble."""
    lines = sorted(lines, key=lambda l: (l["y1"], l["x1"]))
    groups = []
    for line in lines:
        merged = False
        for group in groups:
            gx1, gx2 = group["x1"], group["x2"]
            overlap = min(gx2, line["x2"]) - max(gx1, line["x1"])
            min_width = min(gx2 - gx1, line["x2"] - line["x1"])
            if overlap <= 0.25 * max(1.0, min_width):
                continue
            v_gap = line["y1"] - group["y2"]
            if v_gap <= 1.35 * max(group["last_h"], line["h"]) and v_gap >= -0.9 * line["h"]:
                group["text"] = group["text"] + " " + line["text"]
                group["x1"] = min(group["x1"], line["x1"])
                group["x2"] = max(group["x2"], line["x2"])
                group["y2"] = max(group["y2"], line["y2"])
                group["last_h"] = line["h"]
                merged = True
                break
        if not merged:
            groups.append({
                "text": line["text"],
                "x1": line["x1"], "x2": line["x2"], "y1": line["y1"], "y2": line["y2"],
                "last_h": line["h"],
            })
    return groups


def dedupe_ocr_lines(lines):
    """Remove duplicate detections from overlapping OCR tiles."""
    lines = sorted(lines, key=lambda l: (l["y1"], l["x1"]))
    out = []
    for line in lines:
        duplicate = False
        lw = max(1.0, line["x2"] - line["x1"])
        lh = max(1.0, line["y2"] - line["y1"])
        for kept in out:
            kw = max(1.0, kept["x2"] - kept["x1"])
            kh = max(1.0, kept["y2"] - kept["y1"])
            x_overlap = min(line["x2"], kept["x2"]) - max(line["x1"], kept["x1"])
            y_overlap = min(line["y2"], kept["y2"]) - max(line["y1"], kept["y1"])
            if x_overlap > 0.4 * min(lw, kw) and y_overlap > 0.4 * min(lh, kh):
                if line.get("score", 0.0) > kept.get("score", 0.0):
                    kept.update(line)
                duplicate = True
                break
        if not duplicate:
            out.append(dict(line))
    return out


def rapid_ocr_lines(image_b64):
    """Exact OCR line boxes via RapidOCR (tiled for long webtoon pages)."""
    import io

    import numpy as np
    from PIL import Image

    raw = base64.b64decode(image_b64)
    image = Image.open(io.BytesIO(raw)).convert("RGB")
    width, height = image.size
    strips = []
    if height <= RAPID_TILE_HEIGHT + RAPID_TILE_OVERLAP:
        strips.append((0, height))
    else:
        step = RAPID_TILE_HEIGHT - RAPID_TILE_OVERLAP
        y = 0
        while y < height:
            y2 = min(height, y + RAPID_TILE_HEIGHT)
            strips.append((y, y2))
            if y2 >= height:
                break
            y += step

    lines = []
    with _OCR_LOCK:
        engine = _rapid_engine()
        for top, bottom in strips:
            crop = image.crop((0, top, width, bottom))
            result, _ = engine(
                np.array(crop),
                box_thresh=0.3,
                unclip_ratio=1.7,
                text_score=0.35,
            )
            for item in result or []:
                box, text, score = item[0], item[1], item[2]
                if not text or not str(text).strip():
                    continue
                xs = [float(p[0]) for p in box]
                ys = [float(p[1]) + top for p in box]
                x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
                lines.append({
                    "text": str(text).strip(),
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "h": max(1.0, y2 - y1),
                    "score": float(score),
                })
    groups = group_ocr_lines(dedupe_ocr_lines(lines))
    for g in groups:
        g["bbox"] = [
            round(g["x1"] / width * 1000), round(g["y1"] / height * 1000),
            round(g["x2"] / width * 1000), round(g["y2"] / height * 1000),
        ]
    return groups


WATERMARK_RE = re.compile(r"hivetoon|1stkissmanga|discord\.gg|https?://|www\.", re.IGNORECASE)


def is_useful_region(text):
    """Skip watermarks, URLs, pure punctuation/digits and similar non-dialogue noise."""
    if not text or not any(ch.isalpha() for ch in text):
        return False
    if WATERMARK_RE.search(text):
        return False
    return True


def refine_translate_regions(image_b64, groups, source_lang, target_lang, glossary=None):
    """Crop each OCR region and let the vision LLM re-read + translate it with page context."""
    import io

    from PIL import Image

    raw = base64.b64decode(image_b64)
    image = Image.open(io.BytesIO(raw)).convert("RGB")
    width, height = image.size
    instruction = (
        " The attached images are speech/text regions from ONE manga page, in reading order (1..N). "
        "For each image, first read the stylized comic font carefully and fix any OCR mistakes in the "
        "draft, then translate it naturally into the target language using the whole page as context. "
        "Company names, brands, product/model names and proper names must stay names (original Latin "
        'spelling or consistent transliteration). Reply ONLY with JSON: '
        '{"regions":[{"text":"correct source transcription","translated_text":"translation"}]} '
        "with exactly one item per image, in the same order."
    )
    results = []
    for offset in range(0, len(groups), VISION_BATCH):
        batch = groups[offset:offset + VISION_BATCH]
        parts = [{"type": "text", "text": system_prompt(source_lang, target_lang, glossary) + instruction}]
        for i, g in enumerate(batch):
            x1, y1, x2, y2 = g["bbox"]
            px1, py1, px2, py2 = x1 / 1000 * width, y1 / 1000 * height, x2 / 1000 * width, y2 / 1000 * height
            pad_x = max(10, int(0.02 * width))
            pad_y = max(10, int(0.45 * max(1.0, py2 - py1)))
            crop = image.crop((
                max(0, int(px1) - pad_x), max(0, int(py1) - pad_y),
                min(width, int(px2) + pad_x), min(height, int(py2) + pad_y),
            ))
            buf = io.BytesIO()
            crop.save(buf, format="PNG")
            parts.append({"type": "text", "text": f"[{offset + i + 1}] OCR draft: {g['text']}"})
            parts.append({"type": "image_url", "image_url": {
                "url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(),
            }})
        messages = [{"role": "user", "content": parts}]
        raw_out = chat(TRANSLATE_MODEL, messages, max_tokens=max(1024, 220 * len(batch)))
        start, end = raw_out.find("{"), raw_out.rfind("}") + 1
        data = json.loads(raw_out[start:end])
        items = data.get("regions") or data.get("translations") or []
        if not isinstance(items, list) or len(items) != len(batch):
            raise ValueError("vision refine returned wrong region count")
        for g, item in zip(batch, items):
            if isinstance(item, str):
                text, translated = g["text"], item
            else:
                text = str(item.get("text") or g["text"]).strip()
                translated = str(item.get("translated_text") or "").strip()
            results.append({
                "text": text,
                "translated_text": translated,
                "bbox": g["bbox"],
            })
    return results


def ocr_rapid_regions(image_b64, source_lang, target_lang, glossary=None):
    groups = [g for g in rapid_ocr_lines(image_b64) if is_useful_region(g["text"])]
    if not groups:
        return []
    if VISION_REFINE and "translategemma" not in TRANSLATE_MODEL:
        try:
            return refine_translate_regions(image_b64, groups, source_lang, target_lang, glossary=glossary)
        except Exception as e:
            sys.stderr.write(f"vision refine failed, falling back to text-only: {e}\n")
    translations = translate_regions(groups, source_lang, target_lang, glossary=glossary)
    return [
        {"text": g["text"], "translated_text": translated, "bbox": g["bbox"]}
        for g, translated in zip(groups, translations)
    ]


def save_debug_image(image_b64):
    if not DEBUG_DIR:
        return
    try:
        DEBUG_DIR.mkdir(parents=True, exist_ok=True)
        raw = base64.b64decode(image_b64)
        name = time.strftime("page_%Y%m%d_%H%M%S.png")
        (DEBUG_DIR / name).write_bytes(raw)
        files = sorted(DEBUG_DIR.glob("page_*.png"))
        for old in files[:-20]:
            old.unlink(missing_ok=True)
    except Exception as e:  # debugging aid must never break translation
        sys.stderr.write(f"debug save failed: {e}\n")


def cache_get(key):
    if not CACHE_DIR:
        return None
    try:
        return json.loads((CACHE_DIR / f"{hashlib.sha256(key.encode()).hexdigest()}.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def cache_put(key, value):
    if not CACHE_DIR:
        return
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (CACHE_DIR / f"{hashlib.sha256(key.encode()).hexdigest()}.json").write_text(json.dumps(value, ensure_ascii=False))


def translate_page(image_b64, source_lang, target_lang, regions=False, glossary=None):
    glossary = glossary or DEFAULT_GLOSSARY
    key = f"page6|{OCR_MODEL}|{TRANSLATE_MODEL}|{source_lang}|{target_lang}|{glossary}|{image_b64}|regions={regions}"
    if (hit := cache_get(key)) is not None:
        return {**hit, "cached": True}
    save_debug_image(image_b64)
    if regions:
        try:
            result = {"regions": ocr_rapid_regions(image_b64, source_lang, target_lang, glossary=glossary)}
        except Exception as e:
            sys.stderr.write(f"rapidocr failed: {e}\n")
            result = {"regions": []}
        if not result["regions"]:
            result = {"regions": ocr_translate_regions(image_b64, source_lang, target_lang, glossary=glossary)}
    else:
        source_text = ocr_page(image_b64)
        result = {"source_text": source_text,
                  "translated_text": translate_text(source_text, source_lang, target_lang, glossary=glossary)}
    cache_put(key, result)
    return {**result, "cached": False}


def translate_text_api(text, source_lang, target_lang, glossary=None):
    glossary = glossary or DEFAULT_GLOSSARY
    key = f"text2|{TRANSLATE_MODEL}|{source_lang}|{target_lang}|{glossary}|{text}"
    if (hit := cache_get(key)) is not None:
        return {"translated_text": hit, "cached": True}
    result = translate_text(text, source_lang, target_lang, glossary=glossary)
    cache_put(key, result)
    return {"translated_text": result, "cached": False}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        data = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _authed(self):
        return not API_TOKEN or self.headers.get("Authorization") == f"Bearer {API_TOKEN}"

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"status": "ok", "llama_url": LLAMA_URL, "ocr_model": "rapidocr",
                             "fallback_ocr_model": OCR_MODEL, "translate_model": TRANSLATE_MODEL,
                             "rapid_tile_height": RAPID_TILE_HEIGHT, "vision_refine": VISION_REFINE})
        elif self.path == "/v1/languages":
            self._send(200, {"source_langs": ["ja", "en", "ko", "zh-Hans", "zh-Hant", "fr", "de", "es"],
                             "target_langs": ["ru", "en", "ja", "ko", "de", "fr", "es", "zh-Hans", "zh-Hant"],
                             "note": "ISO 639-1 codes."})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self._authed():
            return self._send(401, {"error": "unauthorized"})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            source, target = body["source_lang"], body["target_lang"]
            glossary = body.get("glossary")
            if isinstance(glossary, list):
                glossary = ", ".join(str(g) for g in glossary)
            if self.path == "/v1/translate/text":
                self._send(200, translate_text_api(body["text"], source, target, glossary=glossary))
            elif self.path == "/v1/translate/page":
                b64 = body.get("image_base64") or (base64.b64encode(body["image"]).decode() if "image" in body else None)
                if not b64:
                    return self._send(400, {"error": "image_base64 required"})
                self._send(200, translate_page(
                    b64, source, target,
                    regions=bool(body.get("regions", True)),
                    glossary=glossary,
                ))
            else:
                self._send(404, {"error": "not found"})
        except KeyError as e:
            self._send(400, {"error": f"missing field: {e}"})
        except Exception as e:  # upstream/network errors surface to the client
            self._send(502, {"error": str(e)})

    def log_message(self, *args):
        sys.stderr.write("%s - %s\n" % (self.address_string(), args[0] % args[1:] if len(args) > 1 else args[0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    print(f"ai-translate on http://{a.host}:{a.port} -> {LLAMA_URL} "
          f"(ocr=rapidocr/fallback {OCR_MODEL}, translate={TRANSLATE_MODEL})")
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
