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
import queue
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
import zlib
from concurrent.futures import Future
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

LLAMA_URL = os.environ.get("LLAMA_SWAP_URL", "http://127.0.0.1:8080/v1").rstrip("/")
OCR_MODEL = os.environ.get("OCR_MODEL", "qwen4:35b-a3b")
TRANSLATE_MODEL = os.environ.get("TRANSLATE_MODEL", "qwen4:35b-a3b")
API_TOKEN = os.environ.get("TRANSLATE_API_TOKEN", "")
CACHE_DIR = Path(os.environ.get("TRANSLATE_CACHE_DIR", "./cache")) if os.environ.get("TRANSLATE_CACHE_DIR", "./cache") else None
DEBUG_DIR = Path(os.environ["TRANSLATE_DEBUG_DIR"]) if os.environ.get("TRANSLATE_DEBUG_DIR") else None
DEFAULT_GLOSSARY = os.environ.get("TRANSLATE_GLOSSARY", "")
TRANSLATE_PROVIDER = os.environ.get("TRANSLATE_PROVIDER", "local").strip().lower()
OPENCODE_GO_URL = os.environ.get("OPENCODE_GO_URL", "https://opencode.ai/zen/go/v1").rstrip("/")
OPENCODE_GO_API_KEY = os.environ.get("OPENCODE_GO_API_KEY", "")
OPENCODE_SESSION_ID = str(uuid.uuid4())
VISION_REFINE = os.environ.get("VISION_REFINE", "1") == "1"
VISION_BATCH = 16
PROFILES_DIR = Path(os.path.expanduser(os.environ.get("TRANSLATE_PROFILES_DIR", "~/ai-translate/profiles")))
PROFILE_MAX_CHARACTERS = 40
PROFILE_MAX_GLOSSARY = 120
PROFILE_MAX_SUMMARIES = 200
PROFILE_SUMMARY_WINDOW = 6
CHUNK_CHARS = 1500
SENTENCE_RE = re.compile(r"(?<=[.!?。！？\n])\s+")
OCR_PROMPT = "Transcribe all text in this manga page exactly, preserving line order. Output only the transcribed text."
RAPID_TILE_HEIGHT = 2000
RAPID_TILE_OVERLAP = 200
TRANSLATE_WORKERS = max(1, int(os.environ.get("TRANSLATE_WORKERS", "1") or "1"))

_RAPID = None
_OCR_LOCK = threading.Lock()

LANG_NAMES = {
    "en": "English", "ru": "Russian", "ja": "Japanese", "ko": "Korean",
    "zh-Hans": "Simplified Chinese", "zh-Hant": "Traditional Chinese",
    "fr": "French", "de": "German", "es": "Spanish",
}


def resolve_backend(model):
    requested = (model or TRANSLATE_MODEL).strip()
    if requested.startswith("opencode-go/"):
        return "opencode-go", requested.split("/", 1)[1]
    if requested.startswith("local/"):
        return "local", requested.split("/", 1)[1]
    if TRANSLATE_PROVIDER == "opencode-go":
        return "opencode-go", requested
    return "local", requested


def chat(model, messages, max_tokens=1024, extra=None):
    backend, actual_model = resolve_backend(model)
    body = {"model": actual_model, "messages": messages, "temperature": 0, "max_tokens": max_tokens}
    if extra:
        body.update(extra)
    if backend == "opencode-go":
        if not OPENCODE_GO_API_KEY:
            raise RuntimeError("opencode-go: OPENCODE_GO_API_KEY is not configured")
        url = f"{OPENCODE_GO_URL}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {OPENCODE_GO_API_KEY}",
            "User-Agent": "opencode/1.0",
            "x-opencode-session": OPENCODE_SESSION_ID,
        }
    else:
        url = f"{LLAMA_URL}/chat/completions"
        headers = {"Content-Type": "application/json"}
    for attempt in range(3):
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                return json.load(resp)["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as e:
            detail = e.read()[:300].decode("utf-8", "replace")
            lower = detail.lower()
            removable = (
                ("response_format" in lower and "response_format" in body)
                or ("temperature" in lower and "temperature" in body)
            )
            if e.code == 400 and attempt < 2 and removable:
                body.pop("response_format", None)
                body.pop("temperature", None)
                continue
            raise RuntimeError(f"{backend} {e.code}: {detail}") from e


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


_PROFILE_LOCKS = {}
_PROFILE_LOCKS_GUARD = threading.Lock()


def _profile_lock(series_id):
    with _PROFILE_LOCKS_GUARD:
        return _PROFILE_LOCKS.setdefault(str(series_id), threading.Lock())


def profile_path(series_id):
    name = hashlib.sha256(str(series_id).encode()).hexdigest()[:24] + ".json"
    return PROFILES_DIR / name


def load_profile(series_id):
    profile = {"series_id": str(series_id), "glossary": {}, "characters": [], "page_summaries": {}}
    if not PROFILES_DIR:
        return profile
    try:
        data = json.loads(profile_path(series_id).read_text())
        if isinstance(data, dict):
            profile["glossary"] = dict(data.get("glossary") or {})
            profile["characters"] = list(data.get("characters") or [])
            profile["page_summaries"] = dict(data.get("page_summaries") or {})
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        pass
    return profile


def save_profile(series_id, profile):
    if not PROFILES_DIR:
        return
    try:
        PROFILES_DIR.mkdir(parents=True, exist_ok=True)
        profile_path(series_id).write_text(json.dumps(profile, ensure_ascii=False, indent=2))
    except OSError as e:
        sys.stderr.write(f"profile save failed: {e}\n")


def _normalize_gender(value):
    v = str(value or "").strip().lower()
    if v in ("male", "m", "муж", "мужской"):
        return "male"
    if v in ("female", "f", "жен", "женский"):
        return "female"
    return "unknown"


def format_profile_context(profile, page_index=None, chapter_id=None):
    if not profile:
        return ""
    parts = []
    glossary = profile.get("glossary") or {}
    if glossary:
        items = [f"{k} — {v}" for k, v in list(glossary.items())[:PROFILE_MAX_GLOSSARY]]
        parts.append("Глоссарий серии (сохраняй эти написания): " + "; ".join(items))
    chars = profile.get("characters") or []
    if chars:
        citems = []
        for c in chars[:PROFILE_MAX_CHARACTERS]:
            if not isinstance(c, dict):
                continue
            name = str(c.get("name") or "").strip()
            if not name:
                continue
            bits = []
            gender = _normalize_gender(c.get("gender"))
            if gender == "male":
                bits.append("муж.")
            elif gender == "female":
                bits.append("жен.")
            role = str(c.get("role") or "").strip()
            if role:
                bits.append(role)
            speech = str(c.get("speech") or "").strip()
            if speech:
                bits.append("речь: " + speech)
            citems.append(name + (" — " + ", ".join(bits) if bits else ""))
        if citems:
            parts.append("Персонажи: " + "; ".join(citems))
    summaries = profile.get("page_summaries") or {}
    prev = []
    prefix = f"{chapter_id}:" if chapter_id is not None else None
    for k, v in summaries.items():
        if prefix is not None:
            if not str(k).startswith(prefix):
                continue
            idx_raw = str(k)[len(prefix):]
        else:
            if ":" in str(k):
                continue
            idx_raw = str(k)
        try:
            idx = int(idx_raw)
        except (TypeError, ValueError):
            continue
        if page_index is not None and idx >= page_index:
            continue
        prev.append((idx, str(v)))
    prev.sort()
    prev = prev[-PROFILE_SUMMARY_WINDOW:]
    if prev:
        parts.append("Содержание предыдущих страниц: " + " ".join(text for _, text in prev))
    return "\n".join(parts)


def analyze_page_profile(series_id, groups, page_index, profile, series_title=None, chapter_name=None, model=None):
    """Extract page summary, speakers, new characters and glossary terms from OCR drafts."""
    lines = [g["text"] for g in groups]
    if not lines:
        return {}
    sys_prompt = (
        "Ты — редактор перевода корейского вебтуна/манги. Проанализируй реплики страницы (в порядке чтения) "
        "и верни СТРОГО JSON без пояснений: "
        '{"page_summary":"1-2 предложения на русском о содержании страницы",'
        '"speakers":[null или имя говорящего для каждой реплики по порядку],'
        '"characters":[{"name":"...","gender":"male|female|unknown","role":"...","speech":"..."}],'
        '"glossary":{"SourceTerm":"каноническое написание и/или краткое пояснение"}}. '
        "Правила: не дублируй уже известные глоссарий и персонажей, добавляй только новых или уточняй пустые поля; "
        "имена собственные и названия компаний/брендов/моделей сохраняй (компании/бренды — латиницей); "
        "в glossary добавляй ТОЛЬКО имена собственные, компании, бренды, модели, ранги/должности и устойчивые термины — "
        "НЕ добавляй обычные слова, фразы и целые реплики (если таких терминов на странице нет — glossary пустой); "
        "speakers — имя персонажа или null, если непонятно; пол определяй по контексту/имени, иначе unknown; "
        "speech — кратко: манера речи и обращение (например, «официально, на вы», «грубо, на ты»)."
    )
    user = {
        "series_title": series_title or "",
        "chapter_name": chapter_name or "",
        "page_index": page_index,
        "existing_glossary": profile.get("glossary") or {},
        "existing_characters": profile.get("characters") or [],
        "lines": lines,
    }
    messages = [{"role": "system", "content": sys_prompt},
                {"role": "user", "content": json.dumps(user, ensure_ascii=False)}]
    for _attempt in range(2):
        raw = chat(
            model or TRANSLATE_MODEL,
            messages,
            max_tokens=max(1024, 128 * len(lines) + 512),
            extra={"response_format": {"type": "json_object"}},
        )
        start, end = raw.find("{"), raw.rfind("}") + 1
        if start < 0 or end <= start:
            continue
        try:
            data = json.loads(raw[start:end])
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            continue
    return {}


def merge_profile(series_id, profile, analysis, page_index, chapter_id=None):
    changed = False
    glossary = profile.setdefault("glossary", {})
    if isinstance(analysis.get("glossary"), dict):
        known = {str(k).lower() for k in glossary}
        for k, v in analysis["glossary"].items():
            ks, vs = str(k).strip(), str(v).strip()
            if not ks or not vs or len(ks) > 80 or len(vs) > 200:
                continue
            if len(ks.split()) > 5 or "\n" in ks or ks.endswith((".", "!", "?")):
                continue
            if any(re.search(r"[А-Яа-яЁё].*[A-Za-z]|[A-Za-z].*[А-Яа-яЁё]", tok) for tok in vs.split()):
                continue
            if ks.lower() in known or len(glossary) >= PROFILE_MAX_GLOSSARY:
                continue
            glossary[ks] = vs
            known.add(ks.lower())
            changed = True
    chars = profile.setdefault("characters", [])
    by_name = {str(c.get("name", "")).lower(): c for c in chars if isinstance(c, dict)}
    if isinstance(analysis.get("characters"), list):
        for item in analysis["characters"]:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "").strip()
            if not name or len(name) > 80:
                continue
            norm = {
                "name": name,
                "gender": _normalize_gender(item.get("gender")),
                "role": str(item.get("role") or "").strip()[:200],
                "speech": str(item.get("speech") or "").strip()[:200],
            }
            existing = by_name.get(name.lower())
            if existing is not None:
                for field in ("gender", "role", "speech"):
                    if field == "gender":
                        if _normalize_gender(existing.get("gender")) == "unknown" and norm["gender"] != "unknown":
                            existing["gender"] = norm["gender"]
                            changed = True
                    elif not existing.get(field) and norm[field]:
                        existing[field] = norm[field]
                        changed = True
            elif len(chars) < PROFILE_MAX_CHARACTERS:
                chars.append(norm)
                by_name[name.lower()] = norm
                changed = True
    summary = analysis.get("page_summary")
    if page_index is not None and isinstance(summary, str) and summary.strip():
        summaries = profile.setdefault("page_summaries", {})
        summary_key = f"{chapter_id}:{page_index}" if chapter_id is not None else str(page_index)
        summaries[summary_key] = summary.strip()[:600]
        if len(summaries) > PROFILE_MAX_SUMMARIES:
            def _summary_sort_key(item):
                key = str(item)
                tail = key.rsplit(":", 1)[-1]
                return int(tail) if tail.isdigit() else 0
            keys = sorted(summaries, key=_summary_sort_key)
            for old_key in keys[:-PROFILE_MAX_SUMMARIES]:
                del summaries[old_key]
        changed = True
    if changed:
        profile["updated_at"] = time.time()
        save_profile(series_id, profile)
    return profile


def normalized_speakers(analysis, count):
    speakers = analysis.get("speakers") if isinstance(analysis, dict) else None
    if not isinstance(speakers, list) or len(speakers) != count:
        return None
    out = []
    for s in speakers:
        if s is None or str(s).strip().lower() in ("", "null", "none", "unknown"):
            out.append(None)
        else:
            out.append(str(s).strip())
    return out


def translate_regions(regions, source_lang, target_lang, glossary=None, profile_context="", speakers=None, model=None):
    """Translate all region texts in one context-aware request, preserving order."""
    if not regions:
        return []
    texts = [r["text"] for r in regions]
    model = model or TRANSLATE_MODEL
    if "translategemma" in model:
        return [translate_text(t, source_lang, target_lang, model, glossary) for t in texts]
    system = system_prompt(source_lang, target_lang, glossary)
    if profile_context:
        system += "\n\nКонтекст произведения:\n" + profile_context
    system += (
        ' Ответ верни строго в JSON: {"translations":["...", ...]} — по одной строке перевода '
        "на каждую строку из lines, в том же порядке. Учитывай говорящего (speaker): род, тон и обращения."
    )
    if speakers and len(speakers) == len(texts):
        lines_payload = [
            {"speaker": speakers[i], "text": text} if speakers[i] else text
            for i, text in enumerate(texts)
        ]
    else:
        lines_payload = texts
    raw = chat(
        model,
        [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps({"lines": lines_payload}, ensure_ascii=False)},
        ],
        max_tokens=max(1024, 256 * len(texts)),
        extra={"response_format": {"type": "json_object"}},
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
        for r in ocr_regions(image_b64, model=model):
            out.append({**r, "translated_text": translate_text(
                r["text"], source_lang, target_lang, model=model, glossary=glossary,
            )})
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
            if overlap <= 0.15 * max(1.0, min_width):
                continue
            v_gap = line["y1"] - group["y2"]
            if v_gap <= 2.6 * max(group["last_h"], line["h"]) and v_gap >= -1.6 * max(group["last_h"], line["h"]):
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


WATERMARK_RE = re.compile(r"hivetoon|1stkissmanga|kaynscan|smanqa|toonily|discord|invite you to join|translations?\s*credits?\s*goes?|ko-fi|kofi|patreon|shadoman|support me on|https?://|www\.|asurascans|asura\.gg|join our discord|reaper\s*scans|flame\s*scans|manhuatop|manhuaplus|\b[\w-]+\.(?:com|org|net|gg|me|io|xyz|site|to)\b", re.IGNORECASE)


def is_useful_region(text):
    """Skip watermarks, URLs, pure punctuation/digits and similar non-dialogue noise."""
    if not text or not any(ch.isalpha() for ch in text):
        return False
    if WATERMARK_RE.search(text):
        return False
    return True


def refine_translate_regions(
    image_b64,
    groups,
    source_lang,
    target_lang,
    glossary=None,
    profile_context="",
    speakers=None,
    page_context="",
    model=None,
):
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
        "Use the series glossary, characters (gender, role, manner of speech), previous-page summary "
        "and the speaker labels to choose correct gender forms, tone and forms of address. "
        "Company names, brands, product/model names and proper names must stay names (original Latin "
        'spelling or consistent transliteration). Reply ONLY with JSON: '
        '{"regions":[{"text":"correct source transcription","translated_text":"translation"}]} '
        "with exactly one item per image, in the same order."
    )
    base_system = system_prompt(source_lang, target_lang, glossary)
    if page_context:
        base_system += "\n\n" + page_context
    if profile_context:
        base_system += "\n\nКонтекст произведения:\n" + profile_context
    base_system += instruction
    results = []
    for offset in range(0, len(groups), VISION_BATCH):
        batch = groups[offset:offset + VISION_BATCH]
        parts = [{"type": "text", "text": base_system}]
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
            speaker = speakers[offset + i] if speakers and offset + i < len(speakers) else None
            label = f"[{offset + i + 1}]" + (f" (говорит: {speaker})" if speaker else "")
            parts.append({"type": "text", "text": f"{label} OCR draft: {g['text']}"})
            parts.append({"type": "image_url", "image_url": {
                "url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(),
            }})
        messages = [{"role": "user", "content": parts}]
        max_tokens = max(1536, 300 * len(batch))
        data = None
        last_error = None
        for _attempt in range(2):
            raw_out = chat(
                model or TRANSLATE_MODEL, messages, max_tokens=max_tokens,
                extra={"response_format": {"type": "json_object"}},
            )
            try:
                start, end = raw_out.find("{"), raw_out.rfind("}") + 1
                parsed = json.loads(raw_out[start:end])
                items = parsed.get("regions") or parsed.get("translations") or []
                if isinstance(items, list) and len(items) == len(batch):
                    data = items
                    break
                last_error = ValueError("vision refine returned wrong region count")
            except (ValueError, json.JSONDecodeError, AttributeError) as e:
                last_error = e
        if data is None:
            raise last_error or ValueError("vision refine failed")
        for g, item in zip(batch, data):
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


def ocr_rapid_regions(
    image_b64,
    source_lang,
    target_lang,
    glossary=None,
    profile_context="",
    speakers=None,
    page_context="",
    model=None,
):
    groups = [g for g in rapid_ocr_lines(image_b64) if is_useful_region(g["text"])]
    if not groups:
        return []
    if VISION_REFINE and "translategemma" not in (model or TRANSLATE_MODEL):
        try:
            return refine_translate_regions(
                image_b64, groups, source_lang, target_lang, glossary=glossary,
                profile_context=profile_context, speakers=speakers, page_context=page_context,
                model=model,
            )
        except Exception as e:
            sys.stderr.write(f"vision refine failed, falling back to text-only: {e}\n")
    translations = translate_regions(
        groups, source_lang, target_lang, glossary=glossary,
        profile_context=profile_context, speakers=speakers, model=model,
    )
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
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None


def cache_put(key, value):
    if not CACHE_DIR:
        return
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path = CACHE_DIR / f"{hashlib.sha256(key.encode()).hexdigest()}.json"
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(value, ensure_ascii=False))
        os.replace(tmp, path)
    except OSError as e:
        sys.stderr.write(f"cache write failed: {e}\n")


PAGE_CACHE_VERSION = "page12"


def image_crc(image_b64):
    raw = base64.b64decode(image_b64)
    return zlib.crc32(raw) & 0xFFFFFFFF, len(raw)


def page_cache_key_from_crc(
    crc, size, source_lang, target_lang, regions=False, glossary=None, series_id=None, model=None,
):
    return (
        f"{PAGE_CACHE_VERSION}|crc={crc:08x}|size={size}|{OCR_MODEL}|{model or TRANSLATE_MODEL}|"
        f"{source_lang}|{target_lang}|{glossary or ''}|{series_id or ''}|regions={regions}"
    )


def page_cache_key(image_b64, source_lang, target_lang, regions=False, glossary=None, series_id=None, model=None):
    crc, size = image_crc(image_b64)
    return page_cache_key_from_crc(
        crc, size, source_lang, target_lang, regions=regions, glossary=glossary, series_id=series_id,
        model=model,
    )


_WORK_QUEUE = queue.Queue()
_WORKERS = []
_WORKERS_LOCK = threading.Lock()
_IN_FLIGHT = {}
_IN_FLIGHT_LOCK = threading.Lock()


def _log(message):
    sys.stderr.write(f"{time.strftime('%H:%M:%S')} {message}\n")


def _worker_loop():
    while True:
        job_key, fn, future, enqueued_at, label = _WORK_QUEUE.get()
        try:
            if future.set_running_or_notify_cancel():
                wait = time.time() - enqueued_at
                if wait > 0.5:
                    _log(f"worker start wait={wait:.1f}s {label}")
                future.set_result(fn())
        except BaseException as e:
            if not future.done():
                future.set_exception(e)
        finally:
            with _IN_FLIGHT_LOCK:
                _IN_FLIGHT.pop(job_key, None)
            _WORK_QUEUE.task_done()


def _ensure_workers():
    with _WORKERS_LOCK:
        while len(_WORKERS) < TRANSLATE_WORKERS:
            thread = threading.Thread(
                target=_worker_loop,
                name=f"translate-worker-{len(_WORKERS) + 1}",
                daemon=True,
            )
            thread.start()
            _WORKERS.append(thread)


def enqueue_translate(job_key, fn, label=""):
    _ensure_workers()
    with _IN_FLIGHT_LOCK:
        pending = _IN_FLIGHT.get(job_key)
        if pending is not None:
            _log(f"dedup {label}")
            return pending
        future = Future()
        _IN_FLIGHT[job_key] = future
    _log(f"queued {label} depth={_WORK_QUEUE.qsize() + 1}")
    _WORK_QUEUE.put((job_key, fn, future, time.time(), label))
    return future


def translate_page(
    image_b64,
    source_lang,
    target_lang,
    regions=False,
    glossary=None,
    series_id=None,
    chapter_id=None,
    page_index=None,
    series_title=None,
    chapter_name=None,
    model=None,
):
    glossary = glossary or DEFAULT_GLOSSARY
    crc, size = image_crc(image_b64)
    key = page_cache_key_from_crc(
        crc, size, source_lang, target_lang, regions=regions, glossary=glossary, series_id=series_id,
        model=model,
    )
    if (hit := cache_get(key)) is not None:
        _log(f"cache hit page={page_index} model={model or TRANSLATE_MODEL}")
        return {**hit, "cached": True}

    def job():
        lock = _profile_lock(series_id) if series_id else nullcontext()
        with lock:
            return translate_page_locked(
                image_b64, source_lang, target_lang, regions=regions, glossary=glossary,
                series_id=series_id, chapter_id=chapter_id, page_index=page_index,
                series_title=series_title, chapter_name=chapter_name, model=model,
            )

    label = f"page={page_index} chapter={chapter_id} model={model or TRANSLATE_MODEL}"
    return enqueue_translate(key, job, label).result()


def translate_page_locked(
    image_b64,
    source_lang,
    target_lang,
    regions=False,
    glossary=None,
    series_id=None,
    chapter_id=None,
    page_index=None,
    series_title=None,
    chapter_name=None,
    model=None,
):
    glossary = glossary or DEFAULT_GLOSSARY
    crc, size = image_crc(image_b64)
    key = page_cache_key_from_crc(
        crc, size, source_lang, target_lang, regions=regions, glossary=glossary, series_id=series_id,
        model=model,
    )
    if (hit := cache_get(key)) is not None:
        return {**hit, "cached": True}
    save_debug_image(image_b64)
    if regions:
        groups = []
        raw_groups = []
        ocr_failed = False
        try:
            raw_groups = rapid_ocr_lines(image_b64)
            groups = [g for g in raw_groups if is_useful_region(g["text"])]
        except Exception as e:
            ocr_failed = True
            sys.stderr.write(f"rapidocr failed: {e}\n")
        if groups:
            profile_context = ""
            speakers = None
            page_context = ""
            if series_id:
                profile = load_profile(series_id)
                try:
                    t0 = time.time()
                    analysis = analyze_page_profile(
                        series_id, groups, page_index, profile,
                        series_title=series_title, chapter_name=chapter_name, model=model,
                    )
                    if analysis:
                        speakers = normalized_speakers(analysis, len(groups))
                        merge_profile(series_id, profile, analysis, page_index, chapter_id=chapter_id)
                    sys.stderr.write(f"profile analysis {time.time() - t0:.1f}s page={page_index}\n")
                except Exception as e:
                    sys.stderr.write(f"profile analysis failed: {e}\n")
                profile_context = format_profile_context(profile, page_index, chapter_id=chapter_id)
                bits = []
                if series_title:
                    bits.append(f"Произведение: {series_title}")
                if chapter_name:
                    bits.append(f"Глава: {chapter_name}")
                if page_index is not None:
                    bits.append(f"Страница: {page_index}")
                if bits:
                    page_context = "; ".join(bits) + "."
            t0 = time.time()
            result = {"regions": ocr_rapid_regions(
                image_b64, source_lang, target_lang, glossary=glossary,
                profile_context=profile_context, speakers=speakers, page_context=page_context,
                model=model,
            )}
            sys.stderr.write(f"translate {time.time() - t0:.1f}s page={page_index}\n")
        else:
            result = {"regions": []}
        if not result["regions"] and (ocr_failed or not raw_groups):
            result = {"regions": ocr_translate_regions(
                image_b64, source_lang, target_lang, glossary=glossary, model=model or OCR_MODEL,
            )}
    else:
        source_text = ocr_page(image_b64, model=model or OCR_MODEL)
        result = {"source_text": source_text,
                  "translated_text": translate_text(
                      source_text, source_lang, target_lang, model=model, glossary=glossary,
                  )}
    result = {**result, "crc": f"{crc:08x}", "size": size}
    cache_put(key, result)
    return {**result, "cached": False}


def translate_text_api(text, source_lang, target_lang, glossary=None, model=None):
    glossary = glossary or DEFAULT_GLOSSARY
    model = model or TRANSLATE_MODEL
    key = f"text2|{model}|{source_lang}|{target_lang}|{glossary}|{text}"
    if (hit := cache_get(key)) is not None:
        return {"translated_text": hit, "cached": True}

    def job():
        if (cached := cache_get(key)) is not None:
            return cached
        result = translate_text(text, source_lang, target_lang, model=model, glossary=glossary)
        cache_put(key, result)
        return result

    result = enqueue_translate(f"text:{key}", job, "text").result()
    return {"translated_text": result, "cached": False}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        data = json.dumps(obj, ensure_ascii=False).encode()
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _authed(self):
        return not API_TOKEN or self.headers.get("Authorization") == f"Bearer {API_TOKEN}"

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"status": "ok", "llama_url": LLAMA_URL, "ocr_model": "rapidocr",
                             "fallback_ocr_model": OCR_MODEL, "translate_model": TRANSLATE_MODEL,
                             "translate_provider": TRANSLATE_PROVIDER,
                             "opencode_go_configured": bool(OPENCODE_GO_API_KEY),
                             "queue_workers": TRANSLATE_WORKERS,
                             "rapid_tile_height": RAPID_TILE_HEIGHT, "vision_refine": VISION_REFINE,
                             "profiles_dir": str(PROFILES_DIR)})
        elif self.path == "/v1/languages":
            self._send(200, {"source_langs": ["ja", "en", "ko", "zh-Hans", "zh-Hant", "fr", "de", "es"],
                             "target_langs": ["ru", "en", "ja", "ko", "de", "fr", "es", "zh-Hans", "zh-Hant"],
                             "note": "ISO 639-1 codes."})
        elif self.path.startswith("/v1/profile"):
            if not self._authed():
                return self._send(401, {"error": "unauthorized"})
            from urllib.parse import parse_qs, urlparse
            series_id = (parse_qs(urlparse(self.path).query).get("series_id") or [None])[0]
            if not series_id:
                return self._send(400, {"error": "series_id required"})
            with _profile_lock(series_id):
                self._send(200, load_profile(series_id))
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
                self._send(200, translate_text_api(
                    body["text"], source, target, glossary=glossary, model=body.get("model"),
                ))
            elif self.path == "/v1/translate/page":
                b64 = body.get("image_base64") or (base64.b64encode(body["image"]).decode() if "image" in body else None)
                if not b64:
                    return self._send(400, {"error": "image_base64 required"})
                self._send(200, translate_page(
                    b64, source, target,
                    regions=bool(body.get("regions", True)),
                    glossary=glossary,
                    series_id=body.get("series_id"),
                    chapter_id=body.get("chapter_id"),
                    page_index=body.get("page_index"),
                    series_title=body.get("series_title"),
                    chapter_name=body.get("chapter_name"),
                    model=body.get("model"),
                ))
            elif self.path == "/v1/profile":
                series_id = body.get("series_id")
                if not series_id:
                    return self._send(400, {"error": "series_id required"})
                with _profile_lock(series_id):
                    profile = load_profile(series_id)
                    changed = False
                    if isinstance(body.get("glossary"), dict):
                        for k, v in body["glossary"].items():
                            profile.setdefault("glossary", {})[str(k).strip()] = str(v).strip()
                        changed = True
                    if isinstance(body.get("characters"), list):
                        chars = profile.setdefault("characters", [])
                        by_name = {str(c.get("name", "")).lower(): c for c in chars if isinstance(c, dict)}
                        for item in body["characters"]:
                            if not isinstance(item, dict) or not str(item.get("name", "")).strip():
                                continue
                            name = str(item["name"]).strip()
                            norm = {
                                "name": name,
                                "gender": _normalize_gender(item.get("gender")),
                                "role": str(item.get("role") or "").strip()[:200],
                                "speech": str(item.get("speech") or "").strip()[:200],
                            }
                            existing = by_name.get(name.lower())
                            if existing is not None:
                                existing.update(norm)
                            elif len(chars) < PROFILE_MAX_CHARACTERS:
                                chars.append(norm)
                                by_name[name.lower()] = norm
                        changed = True
                    if body.get("clear_summaries"):
                        profile["page_summaries"] = {}
                        changed = True
                    if changed:
                        profile["updated_at"] = time.time()
                        save_profile(series_id, profile)
                    self._send(200, profile)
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
