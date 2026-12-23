#!/usr/bin/env python3
"""AI manga translation proxy for Komikku.

Local llama-swap (OpenAI-compatible) pipeline, no external cloud:
  page image -> OCR (qwen3-vl-8b) -> translation (translategemma:12b)
  raw text   -> translation only

Stdlib only. Run:  python3 server.py [--host 127.0.0.1] [--port 8765]
Env: LLAMA_SWAP_URL (default http://127.0.0.1:8080/v1),
     OCR_MODEL (qwen3-vl-8b), TRANSLATE_MODEL (translategemma:12b),
     TRANSLATE_API_TOKEN (optional Bearer, empty = open),
     TRANSLATE_CACHE_DIR (default ./cache, "" disables).
"""
import argparse
import base64
import hashlib
import json
import os
import re
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

LLAMA_URL = os.environ.get("LLAMA_SWAP_URL", "http://127.0.0.1:8080/v1").rstrip("/")
OCR_MODEL = os.environ.get("OCR_MODEL", "qwen3-vl-8b")
TRANSLATE_MODEL = os.environ.get("TRANSLATE_MODEL", "translategemma:12b")
API_TOKEN = os.environ.get("TRANSLATE_API_TOKEN", "")
CACHE_DIR = Path(os.environ.get("TRANSLATE_CACHE_DIR", "./cache")) if os.environ.get("TRANSLATE_CACHE_DIR", "./cache") else None
CHUNK_CHARS = 1500
SENTENCE_RE = re.compile(r"(?<=[.!?。！？\n])\s+")
OCR_PROMPT = "Transcribe all text in this manga page exactly, preserving line order. Output only the transcribed text."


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


def translate_text(text, source_lang, target_lang, model=TRANSLATE_MODEL):
    if not text.strip():
        return ""
    kwargs = {"source_lang_code": source_lang, "target_lang_code": target_lang}
    return "\n\n".join(
        chat(model, [{"role": "user", "content": chunk}], max_tokens=2048,
             extra={"chat_template_kwargs": kwargs}).strip() for chunk in chunk_text(text)
    )


def ocr_regions(image_b64, model=OCR_MODEL):
    """Text regions with bbox [x_min, y_min, x_max, y_max] in 0..1000 coords."""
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


LANG_NAMES = {
    "en": "English", "ru": "Russian", "ja": "Japanese", "ko": "Korean",
    "zh-Hans": "Simplified Chinese", "zh-Hant": "Traditional Chinese",
    "fr": "French", "de": "German", "es": "Spanish",
}


def ocr_translate_regions(image_b64, source_lang, target_lang, model=OCR_MODEL):
    """Single-pass OCR + translation: one vision model call per page (no model swap)."""
    src = LANG_NAMES.get(source_lang, source_lang)
    dst = LANG_NAMES.get(target_lang, target_lang)
    prompt = (
        f"Find all text regions in this manga page. For each region transcribe the text "
        f"and translate it from {src} ({source_lang}) to {dst} ({target_lang}). "
        'Reply ONLY with JSON: {"regions":[{"text":"...","translated_text":"...",'
        '"bbox":[x_min,y_min,x_max,y_max]}]}. '
        'Coordinates are integers 0-1000 relative to image width/height.'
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
        # Model returned regions without translations: fall back to text translator.
        for r in ocr_regions(image_b64):
            out.append({**r, "translated_text": translate_text(r["text"], source_lang, target_lang)})
    return out


def _rapid_engine():
    global _RAPID
    if _RAPID is None:
        from rapidocr_onnxruntime import RapidOCR  # optional dependency
        _RAPID = RapidOCR()
    return _RAPID


_RAPID = None
_OCR_LOCK = threading.Lock()


def rapid_ocr_lines(image_b64):
    """Exact OCR line boxes via RapidOCR. Returns [] if unavailable / no text."""
    import io
    import numpy as np
    from PIL import Image

    raw = base64.b64decode(image_b64)
    image = Image.open(io.BytesIO(raw)).convert("RGB")
    width, height = image.size
    with _OCR_LOCK:
        result, _ = _rapid_engine()(np.array(image))
    lines = []
    for item in result or []:
        box, text, score = item[0], item[1], item[2]
        if not text or not str(text).strip():
            continue
        xs = [float(p[0]) for p in box]
        ys = [float(p[1]) for p in box]
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        lines.append({
            "text": str(text).strip(),
            "y1": y1, "y2": y2, "x1": x1, "x2": x2,
            "h": max(1.0, y2 - y1),
        })
    groups = group_ocr_lines(lines)
    for g in groups:
        g["bbox"] = [
            round(g["x1"] / width * 1000), round(g["y1"] / height * 1000),
            round(g["x2"] / width * 1000), round(g["y2"] / height * 1000),
        ]
    return groups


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


def translate_regions(regions, source_lang, target_lang):
    """Translate each region text separately with TranslateGemma (better quality than batching)."""
    return [translate_text(r["text"], source_lang, target_lang) for r in regions]


def ocr_rapid_regions(image_b64, source_lang, target_lang):
    groups = rapid_ocr_lines(image_b64)
    if not groups:
        return []
    translations = translate_regions(groups, source_lang, target_lang)
    return [
        {"text": g["text"], "translated_text": translated, "bbox": g["bbox"]}
        for g, translated in zip(groups, translations)
    ]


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


def translate_page(image_b64, source_lang, target_lang, regions=False):
    key = f"page4|{OCR_MODEL}|{TRANSLATE_MODEL}|{source_lang}|{target_lang}|{image_b64}|regions={regions}"
    if (hit := cache_get(key)) is not None:
        return {**hit, "cached": True}
    if regions:
        try:
            result = {"regions": ocr_rapid_regions(image_b64, source_lang, target_lang)}
        except Exception as e:
            sys.stderr.write(f"rapidocr failed: {e}\n")
            result = {"regions": []}
        if not result["regions"]:
            result = {"regions": ocr_translate_regions(image_b64, source_lang, target_lang)}
    else:
        source_text = ocr_page(image_b64)
        result = {"source_text": source_text,
                  "translated_text": translate_text(source_text, source_lang, target_lang)}
    cache_put(key, result)
    return {**result, "cached": False}


def translate_text_api(text, source_lang, target_lang):
    key = f"text|{TRANSLATE_MODEL}|{source_lang}|{target_lang}|{text}"
    if (hit := cache_get(key)) is not None:
        return {"translated_text": hit, "cached": True}
    result = translate_text(text, source_lang, target_lang)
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
            self._send(200, {"status": "ok", "llama_url": LLAMA_URL, "ocr_model": OCR_MODEL, "translate_model": TRANSLATE_MODEL})
        elif self.path == "/v1/languages":
            self._send(200, {"source_langs": ["ja", "en", "ko", "zh-Hans", "zh-Hant", "fr", "de", "es"],
                             "target_langs": ["ru", "en", "ja", "ko", "de", "fr", "es", "zh-Hans", "zh-Hant"],
                             "note": "ISO 639-1 codes; translategemma supports ~55 languages."})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self._authed():
            return self._send(401, {"error": "unauthorized"})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            source, target = body["source_lang"], body["target_lang"]
            if self.path == "/v1/translate/text":
                self._send(200, translate_text_api(body["text"], source, target))
            elif self.path == "/v1/translate/page":
                b64 = body.get("image_base64") or base64.b64encode(body["image"]).decode()
                if not b64:
                    return self._send(400, {"error": "image_base64 required"})
                self._send(200, translate_page(b64, source, target, regions=bool(body.get("regions", True))))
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
    print(f"ai-translate on http://{a.host}:{a.port} -> {LLAMA_URL} (ocr={OCR_MODEL}, translate={TRANSLATE_MODEL})")
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
