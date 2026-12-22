# AI manga translation (server-side)

Local-only translation for the Komikku fork. The app sends a page (or text)
to this server; the server runs OCR + translation on `llama-swap` on this
machine — no cloud, no API keys in the app repo.

Pipeline: page image → OCR `qwen3-vl-8b` → `translategemma:12b`
(`chat_template_kwargs: source_lang_code/target_lang_code`, ISO 639-1).
Text is chunked at ~1500 chars on sentence boundaries (model ctx 8192).
Results are cached by SHA-256 of (models, langs, payload) under `cache/`.

## Run

```bash
python3 server.py --host 127.0.0.1 --port 8765
# env: LLAMA_SWAP_URL=http://127.0.0.1:8080/v1 OCR_MODEL TRANSLATE_MODEL
#      TRANSLATE_API_TOKEN=... (optional Bearer auth) TRANSLATE_CACHE_DIR=./cache
```

## API

- `GET /health`, `GET /v1/languages`
- `POST /v1/translate/text` `{text, source_lang, target_lang}`
  → `{translated_text, cached}`
- `POST /v1/translate/page` `{image_base64, source_lang, target_lang}`
  → `{source_text, translated_text, cached}`; with `"regions": true` → `{regions: [{text, translated_text, bbox:[x_min,y_min,x_max,y_max] (0..1000)}], cached}` for overlay rendering in the app.

Expose on `*.ooosh.ru` only behind auth (see `TRANSLATE_API_TOKEN`) —
the server must not be public without it. Next step: Komikku client
(settings: endpoint/token/source+target lang, translate current page,
cache in Room) — task `komikku-05-ai-translate-client`.
