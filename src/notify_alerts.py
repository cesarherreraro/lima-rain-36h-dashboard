"""Notificador automático de alertas NARANJA / ROJO para GitHub Actions.

Canales soportados (opcionales, vía GitHub Secrets):
- Telegram: ``TELEGRAM_BOT_TOKEN`` y ``TELEGRAM_CHAT_ID``
- Webhook genérico (Discord / Slack / n8n / Make): ``ALERT_WEBHOOK_URL``

Garantías (auditoría #3):
- Solo persiste ``last_alert_state.json`` **después** de confirmar entrega HTTP OK,
  permitiendo reintento automático si un canal devuelve HTTP 500 o timeout.
- Formatea valores ``None`` como ``N/D`` (nunca ``None mm``).
- Divide >10 alertas en lotes para no truncar alertas activas.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parent.parent
FC_PATH = ROOT / "outputs" / "live_forecast_36h_v12.json"
STATE_PATH = ROOT / "outputs" / "last_alert_state.json"
DASH_URL = "https://cesarherreraro.github.io/lima-rain-36h-dashboard/"
BATCH_SIZE = 10


def _fmt_p90(r: dict[str, Any]) -> str:
    v = r.get("cum_p90_48h_mm")
    if v is None:
        return "N/D (degradado)"
    return f"{v} mm"


def send_alerts(
    fc: dict[str, Any],
    state_path: Path = STATE_PATH,
    tg_token: str | None = None,
    tg_chat: str | None = None,
    webhook: str | None = None,
    post_fn: Any = requests.post,
) -> dict[str, Any]:
    high = [r for r in fc.get("summary", []) if r.get("alert_v12") in ("NARANJA", "ROJO")]
    cur_state = {r["id"]: r["alert_v12"] for r in high}
    prev_state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}

    rank = {"VERDE": 0, "AMARILLO": 1, "NARANJA": 2, "ROJO": 3}
    escalated = [
        r for r in high
        if rank.get(r["alert_v12"], 0) > rank.get(prev_state.get(r["id"], "VERDE"), 0)
    ]

    if not escalated:
        # Clean recoveries only (no delivery needed for downgrades)
        if prev_state != cur_state:
            state_path.write_text(json.dumps(cur_state, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[ALERT] Sin nuevas alertas NARANJA/ROJO (activas ahora: {len(high)}).")
        return {"escalated": 0, "delivered": False, "state_updated": prev_state != cur_state}

    tg_token = (tg_token if tg_token is not None else os.environ.get("TELEGRAM_BOT_TOKEN", "")).strip()
    tg_chat = (tg_chat if tg_chat is not None else os.environ.get("TELEGRAM_CHAT_ID", "")).strip()
    webhook = (webhook if webhook is not None else os.environ.get("ALERT_WEBHOOK_URL", "")).strip()
    has_channel = bool((tg_token and tg_chat) or webhook)

    confirmed_state = dict(prev_state)
    # Keep non-high entries removed if recovered
    for k in list(confirmed_state.keys()):
        if k not in cur_state:
            confirmed_state.pop(k, None)

    batches = [escalated[i : i + BATCH_SIZE] for i in range(0, len(escalated), BATCH_SIZE)]
    any_ok = False
    had_error = False

    if not has_channel:
        print("[ALERT] Alertas escaladas detectadas, pero no hay canales configurados (TELEGRAM_*/ALERT_WEBHOOK_URL):")
        for b in batches:
            lines = ["⚠️ *Lima-Rain 48h — Alerta de Lluvias*", ""]
            for r in b:
                emoji = "🔴" if r["alert_v12"] == "ROJO" else "🟠"
                lines.append(
                    f"{emoji} *{r['alert_v12']}* — {r['name']} ({r['type']}): "
                    f"P≥0.5={r['max_p_rain_05_pct']}%, P90 48h={_fmt_p90(r)}"
                )
            lines.append(f"\nVer mapa: {DASH_URL}")
            print("\n".join(lines))
        return {"escalated": len(escalated), "delivered": False, "state_updated": False, "configured": False}

    for bi, b in enumerate(batches, 1):
        lines = [f"⚠️ *Lima-Rain 48h — Alerta de Lluvias* ({bi}/{len(batches)})", ""]
        for r in b:
            emoji = "🔴" if r["alert_v12"] == "ROJO" else "🟠"
            lines.append(
                f"{emoji} *{r['alert_v12']}* — {r['name']} ({r['type']}): "
                f"P≥0.5={r['max_p_rain_05_pct']}%, P90 48h={_fmt_p90(r)}"
            )
        lines.append(f"\nVer mapa: {DASH_URL}")
        msg = "\n".join(lines)

        batch_ok = False
        if tg_token and tg_chat:
            try:
                resp = post_fn(
                    f"https://api.telegram.org/bot{tg_token}/sendMessage",
                    json={"chat_id": tg_chat, "text": msg, "parse_mode": "Markdown"},
                    timeout=15,
                )
                print(f"[ALERT] Telegram lote {bi} HTTP {resp.status_code}")
                batch_ok = batch_ok or bool(resp.ok)
                if not resp.ok:
                    had_error = True
            except Exception as exc:
                print(f"[ALERT] Error Telegram lote {bi}: {exc}")
                had_error = True

        if webhook:
            try:
                resp = post_fn(webhook, json={"content": msg, "text": msg}, timeout=15)
                print(f"[ALERT] Webhook lote {bi} HTTP {resp.status_code}")
                batch_ok = batch_ok or bool(resp.ok)
                if not resp.ok:
                    had_error = True
            except Exception as exc:
                print(f"[ALERT] Error Webhook lote {bi}: {exc}")
                had_error = True

        if batch_ok:
            any_ok = True
            for r in b:
                confirmed_state[r["id"]] = r["alert_v12"]

    if any_ok:
        state_path.write_text(json.dumps(confirmed_state, ensure_ascii=False, indent=2), encoding="utf-8")
    elif had_error:
        print("[ALERT] Fallo de entrega en todos los canales; estado NO actualizado para reintentar en la próxima corrida.")

    return {"escalated": len(escalated), "delivered": any_ok, "had_error": had_error, "configured": True}


def main() -> None:
    if not FC_PATH.exists():
        print("[ALERT] No existe live_forecast_36h_v12.json; omitiendo.")
        return
    fc = json.loads(FC_PATH.read_text(encoding="utf-8"))
    send_alerts(fc)


if __name__ == "__main__":
    main()
