"""Notificador automático de alertas NARANJA / ROJO para GitHub Actions.

Canales soportados (opcionales, vía GitHub Secrets):
- Telegram: ``TELEGRAM_BOT_TOKEN`` y ``TELEGRAM_CHAT_ID``
- Webhook genérico (Discord / Slack / n8n / Make): ``ALERT_WEBHOOK_URL``

Garantías (auditorías #3 y #4):
- Estado separado **por canal** (``{"telegram": {...}, "webhook": {...}}``, retrocompatible
  con formato plano ``{uid: level}``): si Telegram responde 200 y Webhook responde 500,
  en la siguiente corrida se reintenta **únicamente Webhook**.
- Registra **descensos** inmediatamente en el mismo ciclo aunque otra unidad escale,
  de modo que ``ROJO -> NARANJA -> ROJO`` vuelve a disparar alerta en el segundo ascenso.
- Formatea ``None``, ``NaN`` e ``inf`` como ``N/D (degradado)`` (nunca ``nan mm`` ni ``None mm``).
- Divide ``>10`` alertas en lotes sin truncar alertas activas.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parent.parent
FC_PATH = ROOT / "outputs" / "live_forecast_36h_v12.json"
STATE_PATH = ROOT / "outputs" / "last_alert_state.json"
DASH_URL = "https://cesarherreraro.github.io/lima-rain-36h-dashboard/"
BATCH_SIZE = 10
RANK = {"VERDE": 0, "AMARILLO": 1, "NARANJA": 2, "ROJO": 3}


def _fmt_p90(r: dict[str, Any]) -> str:
    v = r.get("cum_p90_48h_mm")
    if v is None:
        return "N/D (degradado)"
    try:
        fv = float(v)
        if not math.isfinite(fv):
            return "N/D (degradado)"
        return f"{fv} mm"
    except Exception:
        return "N/D (degradado)"


def _load_channel_state(state_path: Path) -> dict[str, dict[str, str]]:
    if not state_path.exists():
        return {}
    raw = json.loads(state_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return {}
    # Migrate legacy flat {uid: level} format transparently
    if raw and all(isinstance(v, str) for v in raw.values()):
        return {"telegram": dict(raw), "webhook": dict(raw)}
    return {str(k): dict(v) for k, v in raw.items() if isinstance(v, dict)}


def _format_batch_msg(batch: list[dict[str, Any]], bi: int, n_batches: int) -> str:
    header = f"⚠️ *Lima-Rain 48h — Alerta de Lluvias* ({bi}/{n_batches})" if n_batches > 1 else "⚠️ *Lima-Rain 48h — Alerta de Lluvias*"
    lines = [header, ""]
    for r in batch:
        emoji = "🔴" if r["alert_v12"] == "ROJO" else "🟠"
        lines.append(
            f"{emoji} *{r['alert_v12']}* — {r['name']} ({r['type']}): "
            f"P≥0.5={r['max_p_rain_05_pct']}%, P90 48h={_fmt_p90(r)}"
        )
    lines.append(f"\nVer mapa: {DASH_URL}")
    return "\n".join(lines)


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

    tg_token = (tg_token if tg_token is not None else os.environ.get("TELEGRAM_BOT_TOKEN", "")).strip()
    tg_chat = (tg_chat if tg_chat is not None else os.environ.get("TELEGRAM_CHAT_ID", "")).strip()
    webhook = (webhook if webhook is not None else os.environ.get("ALERT_WEBHOOK_URL", "")).strip()

    channels: list[str] = []
    if tg_token and tg_chat:
        channels.append("telegram")
    if webhook:
        channels.append("webhook")

    all_state = _load_channel_state(state_path)
    if not channels:
        # Print preview without mutating delivery state
        ref_prev = all_state.get("webhook", {})
        escalated = [r for r in high if RANK.get(r["alert_v12"], 0) > RANK.get(ref_prev.get(r["id"], "VERDE"), 0)]
        if not escalated:
            print(f"[ALERT] Sin nuevas alertas NARANJA/ROJO (activas ahora: {len(high)}).")
            return {"escalated": 0, "delivered": False, "configured": False}
        print("[ALERT] Alertas escaladas detectadas, pero no hay canales configurados (TELEGRAM_*/ALERT_WEBHOOK_URL):")
        batches = [escalated[i : i + BATCH_SIZE] for i in range(0, len(escalated), BATCH_SIZE)]
        for bi, b in enumerate(batches, 1):
            print(_format_batch_msg(b, bi, len(batches)))
        return {"escalated": len(escalated), "delivered": False, "state_updated": False, "configured": False}

    any_delivered = False
    had_error = False
    total_escalated = 0
    state_changed = False

    for ch in channels:
        prev_ch = dict(all_state.get(ch, {}))
        # Apply downgrades immediately so ROJO -> NARANJA -> ROJO re-triggers!
        new_ch_state = dict(prev_ch)
        for uid, prev_lvl in list(prev_ch.items()):
            cur_lvl = cur_state.get(uid, "VERDE")
            if RANK.get(cur_lvl, 0) < RANK.get(prev_lvl, 0):
                state_changed = True
                if cur_lvl in ("NARANJA", "ROJO"):
                    new_ch_state[uid] = cur_lvl
                else:
                    new_ch_state.pop(uid, None)

        escalated_ch = [
            r for r in high
            if RANK.get(r["alert_v12"], 0) > RANK.get(new_ch_state.get(r["id"], "VERDE"), 0)
        ]
        total_escalated = max(total_escalated, len(escalated_ch))

        if escalated_ch:
            batches = [escalated_ch[i : i + BATCH_SIZE] for i in range(0, len(escalated_ch), BATCH_SIZE)]
            for bi, b in enumerate(batches, 1):
                msg = _format_batch_msg(b, bi, len(batches))
                ok = False
                try:
                    if ch == "telegram":
                        resp = post_fn(
                            f"https://api.telegram.org/bot{tg_token}/sendMessage",
                            json={"chat_id": tg_chat, "text": msg, "parse_mode": "Markdown"},
                            timeout=15,
                        )
                    else:
                        resp = post_fn(webhook, json={"content": msg, "text": msg}, timeout=15)
                    print(f"[ALERT] {ch} lote {bi} HTTP {resp.status_code}")
                    ok = bool(resp.ok)
                    if not ok:
                        had_error = True
                except Exception as exc:
                    print(f"[ALERT] Error {ch} lote {bi}: {exc}")
                    had_error = True
                if ok:
                    any_delivered = True
                    state_changed = True
                    for r in b:
                        new_ch_state[r["id"]] = r["alert_v12"]

        all_state[ch] = new_ch_state

    if state_changed:
        state_path.write_text(json.dumps(all_state, ensure_ascii=False, indent=2), encoding="utf-8")
    elif had_error and not any_delivered:
        print("[ALERT] Fallo de entrega; estado NO actualizado para reintentar en la próxima corrida.")

    return {"escalated": total_escalated, "delivered": any_delivered, "had_error": had_error, "configured": True}


def main() -> None:
    if not FC_PATH.exists():
        print("[ALERT] No existe live_forecast_36h_v12.json; omitiendo.")
        return
    fc = json.loads(FC_PATH.read_text(encoding="utf-8"))
    send_alerts(fc)


if __name__ == "__main__":
    main()
