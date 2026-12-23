# Deploy

1. Local: `mkdir -p ~/.config/ai-translate ~/ai-translate`
   `printf 'TRANSLATE_API_TOKEN=<random>\n' > ~/.config/ai-translate/env` (chmod 600)
   Copy `tools/ai-translate/server.py` to `~/ai-translate/`, create venv: `python3 -m venv ~/ai-translate/venv && ~/ai-translate/venv/bin/pip install -r requirements.txt` (RapidOCR + Pillow + numpy).
   Install unit as `~/.config/systemd/user/ai-translate.service`, `systemctl --user daemon-reload && systemctl --user enable --now ai-translate`.
2. Router (192.168.137.2): add `nginx-ext-ai-translate.location` block to
   `/etc/nginx/conf.d/ext.location`, then `nginx -t -c /etc/nginx/uci.conf && /etc/init.d/nginx reload`.
3. Verify: `curl -H 'Authorization: Bearer <token>' https://ext.ooosh.ru/ai-translate/health`
