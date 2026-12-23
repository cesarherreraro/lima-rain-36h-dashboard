"""Notificador automático de alertas NARANJA / ROJO para GitHub Actions.

Canales soportados (opcionales, vía GitHub Secrets):
- Telegram: ``TELEGRAM_BOT_TOKEN`` y ``TELEGRAM_CHAT_ID``
- Webhook genérico (Discord / Slack / n8n / Make): ``ALERT_WEBHOOK_URL``

Deduplica usando ``outputs/last_alert_state.json`` para evitar alertas repetidas.
Si no hay secretos configurados, registra un mensaje limpio y sale con código 0.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
FC_PATH = ROOT / "outputs" / "live_forecast_36h_v12.json"
STATE_PATH = ROOT / "outputs" / "last_alert_state.json"
DASH_URL = "https://cesarherreraro.github.io/lima-rain-36h-dashboard/"


def main() -> None:
    if not FC_PATH.exists():
        print("[ALERT] No existe live_forecast_36h_v12.json; omitiendo.")
        return

    fc = json.loads(FC_PATH.read_text(encoding="utf-8"))
    high = [
        r for r in fc.get("summary", [])
        if r.get("alert_v12") in ("NARANJA", "ROJO")
    ]
    cur_state = {r["id"]: r["alert_v12"] for r in high}
    prev_state = json.loads(STATE_PATH.read_text(encoding="utf-8")) if STATE_PATH.exists() else {}

    # Trigger only when there is a new or escalated NARANJA/ROJO alert
    rank = {"VERDE": 0, "AMARILLO": 1, "NARANJA": 2, "ROJO": 3}
    escalated = [
        r for r in high
        if rank.get(r["alert_v12"], 0) > rank.get(prev_state.get(r["id"], "VERDE"), 0)
    ]

    STATE_PATH.write_text(json.dumps(cur_state, ensure_ascii=False, indent=2), encoding="utf-8")

    if not escalated:
        print(f"[ALERT] Sin nuevas alertas NARANJA/ROJO (activas ahora: {len(high)}).")
        return

    lines = ["⚠️ *Lima-Rain 48h — Alerta de Lluvias*", ""]
    for r in escalated[:10]:
        emoji = "🔴" if r["alert_v12"] == "ROJO" else "🟠"
        p90 = r.get("cum_p90_48h_mm", r.get("cum_p90_36h_mm", 0))
        lines.append(
            f"{emoji} *{r['alert_v12']}* — {r['name']} ({r['type']}): "
            f"P≥0.5={r['max_p_rain_05_pct']}%, P90 48h={p90} mm"
        )
    lines.append(f"\nVer mapa: {DASH_URL}")
    msg = "\n".join(lines)

    tg_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    tg_chat = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    webhook = os.environ.get("ALERT_WEBHOOK_URL", "").strip()

    sent_any = False
    if tg_token and tg_chat:
        r = requests.post(
            f"https://api.telegram.org/bot{tg_token}/sendMessage",
            json={"chat_id": tg_chat, "text": msg, "parse_mode": "Markdown"},
            timeout=15,
        )
        print(f"[ALERT] Telegram HTTP {r.status_code}")
        sent_any = r.ok

    if webhook:
        r = requests.post(webhook, json={"content": msg, "text": msg}, timeout=15)
        print(f"[ALERT] Webhook HTTP {r.status_code}")
        sent_any = sent_any or r.ok

    if not sent_any:
        print("[ALERT] Alertas escaladas detectadas, pero no hay TELEGRAM_*/ALERT_WEBHOOK_URL configurados:")
        print(msg)


if __name__ == "__main__":
    main()
