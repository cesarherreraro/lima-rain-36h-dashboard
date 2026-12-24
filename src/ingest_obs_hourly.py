"""Ingesta ligera horaria de observaciones oficiales SENAMHI (A01).

Consume **1 sola llamada API por hora** (24/día de la cuota de 1,000/día).
Permite construir bloques reales completos de **3/3 horas** para la verificación
estricta de Lima-Rain 48h, sin depender de los 3 ciclos de pronóstico diarios.
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from senamhi_api import fetch_lima_live_snapshot
from verify_live import (
    EXCLUDED_STUCK_GAUGES,
    OBS_LOG_GZ_PATH,
    RETENTION_DAYS,
    _load_jsonl_any,
    _save_jsonl_gz,
    parse_senamhi_obs_time_utc,
)


def main() -> None:
    now = datetime.now(timezone.utc)
    cutoff_iso = (now - timedelta(days=RETENTION_DAYS)).strftime("%Y-%m-%dT%H:%M:%SZ")

    snap = fetch_lima_live_snapshot()
    fetched_utc = snap.get("fetched_at_utc") or now.strftime("%Y-%m-%dT%H:%M:%SZ")

    obs_rows = _load_jsonl_any(OBS_LOG_GZ_PATH)
    obs_map: dict[tuple[str, str], dict] = {
        (str(r.get("sid")), str(r.get("obs_hour_utc"))): r for r in obs_rows
    }

    new_obs = 0
    replaced_obs = 0
    fallback_count = 0
    for s in snap.get("stations", []):
        sid = str(s.get("stationId"))
        pp = s.get("rain_mmh")
        if pp is None or s.get("latitude") is None or s.get("longitude") is None:
            continue
        obs_time_utc, time_src = parse_senamhi_obs_time_utc(s, fetched_utc)
        if time_src != "station":
            fallback_count += 1
        obs_hour_utc = obs_time_utc[:13] + ":00:00Z"
        k = (sid, obs_hour_utc)
        pp_f = float(pp)
        if sid in EXCLUDED_STUCK_GAUGES:
            qc_status = "excluded_stuck"
        elif pp_f < 0.0:
            qc_status = "excluded_negative"
        elif time_src != "station":
            qc_status = "diagnostic_fallback_time"
        else:
            qc_status = "ok"
        existing = obs_map.get(k)
        if existing is not None:
            # Allow a valid official reading to replace a diagnostic/negative row
            if qc_status == "ok" and existing.get("qc_status") != "ok":
                replaced_obs += 1
            else:
                continue
        else:
            new_obs += 1
        obs_map[k] = {
            "sid": sid,
            "name": s.get("name"),
            "lat": float(s["latitude"]),
            "lon": float(s["longitude"]),
            "elev_m": float(s["altitude"]) if s.get("altitude") is not None else None,
            "obs_time_utc": obs_time_utc,
            "obs_hour_utc": obs_hour_utc,
            "obs_time_source": time_src,
            "fetched_at_utc": fetched_utc,
            "rain_mmh": pp_f,
            "qc_status": qc_status,
        }

    obs_rows = _save_jsonl_gz(OBS_LOG_GZ_PATH, list(obs_map.values()), cutoff_iso, "obs_hour_utc")
    print(
        f"[INGEST-OBS] OK: obs_total={len(obs_rows)} (+{new_obs} nuevas, {replaced_obs} actualizadas), "
        f"fallback_time={fallback_count}, archivo={OBS_LOG_GZ_PATH.name}"
    )


if __name__ == "__main__":
    main()
