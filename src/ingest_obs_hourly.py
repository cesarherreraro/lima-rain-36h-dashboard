"""Ingesta ligera de observaciones oficiales SENAMHI (A01 + backfill 48 h).

Usa ``/stations/{id}/time-series`` (48 lecturas horarias en **1 llamada API**
por estación) para las EMAs clave referenciadas por los pronósticos v1.4, de
modo que los retrasos del cron gratuito de GitHub Actions **no pierdan horas**
y los bloques estrictos ``3/3 h`` se completen automáticamente.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from senamhi_api import SenamhiClient, fetch_lima_live_snapshot
from verify_live import (
    ARCHIVE_GZ_PATH,
    EXCLUDED_STUCK_GAUGES,
    OBS_LOG_GZ_PATH,
    RETENTION_DAYS,
    _load_jsonl_any,
    _save_jsonl_gz,
    parse_senamhi_obs_time_utc,
)

# 8 EMAs QC-verificadas base (M01/M04) por si aún no existe forecast_archive
CORE_QC_STATIONS = [
    "111290",
    "112181",
    "112277",
    "47278214",
    "472AC278",
    "472CA750",
    "472CE45A",
    "472EC742",
]


def _extract_rain_from_reading(reading: dict[str, Any]) -> float | None:
    """Extrae el valor de lluvia horaria (N_LLUVIA / LLUVIA) de un registro de time-series."""
    for v in reading.get("values") or []:
        col = str(v.get("column") or v.get("code") or "").upper()
        if col in ("N_LLUVIA", "LLUVIA"):
            val = v.get("value")
            if val is None:
                return None
            try:
                return float(val)
            except (TypeError, ValueError):
                return None
    return None


def _upsert_obs_record(
    obs_map: dict[tuple[str, str], dict[str, Any]],
    *,
    sid: str,
    meta: dict[str, Any],
    obs_time_utc: str,
    time_src: str,
    fetched_utc: str,
    pp_f: float,
) -> str:
    """Inserta o actualiza un registro en ``obs_map`` respetando reglas QC.

    Devuelve ``"new"``, ``"replaced"`` o ``"skipped"``.
    """
    obs_hour_utc = obs_time_utc[:13] + ":00:00Z"
    k = (sid, obs_hour_utc)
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
        if qc_status == "ok" and existing.get("qc_status") != "ok":
            status = "replaced"
        else:
            return "skipped"
    else:
        status = "new"

    obs_map[k] = {
        "sid": sid,
        "name": meta.get("name"),
        "lat": float(meta["lat"]) if meta.get("lat") is not None else None,
        "lon": float(meta["lon"]) if meta.get("lon") is not None else None,
        "elev_m": float(meta["elev_m"]) if meta.get("elev_m") is not None else None,
        "obs_time_utc": obs_time_utc,
        "obs_hour_utc": obs_hour_utc,
        "obs_time_source": time_src,
        "fetched_at_utc": fetched_utc,
        "rain_mmh": pp_f,
        "qc_status": qc_status,
    }
    return status


def _target_backfill_sids(obs_rows: list[dict[str, Any]]) -> list[str]:
    """Obtiene las EMAs únicas referenciadas por el archivo v1.4 (+ núcleo QC)."""
    sids: set[str] = set(CORE_QC_STATIONS)
    if ARCHIVE_GZ_PATH.exists():
        for r in _load_jsonl_any(ARCHIVE_GZ_PATH):
            if r.get("run_id") and r.get("sid"):
                sid = str(r["sid"])
                if sid not in EXCLUDED_STUCK_GAUGES:
                    sids.add(sid)
    return sorted(sids)


def backfill_from_time_series(
    obs_map: dict[tuple[str, str], dict[str, Any]],
    station_ids: list[str],
    fetched_utc: str,
    client: SenamhiClient | None = None,
    ttl_s: float = 1800.0,
) -> tuple[int, int, int, int]:
    """Descarga las últimas 48 h horarias vía ``/stations/{id}/time-series``.

    Devuelve ``(new_obs, replaced_obs, errors, network_calls)``.
    """
    cli = client or SenamhiClient()
    meta_by_sid: dict[str, dict[str, Any]] = {}
    for r in obs_map.values():
        s = str(r.get("sid"))
        if s and (s not in meta_by_sid or r.get("lat") is not None):
            meta_by_sid[s] = {
                "name": r.get("name"),
                "lat": r.get("lat"),
                "lon": r.get("lon"),
                "elev_m": r.get("elev_m"),
            }

    new_obs = 0
    replaced_obs = 0
    errors = 0
    for sid in station_ids:
        if sid in EXCLUDED_STUCK_GAUGES:
            continue
        try:
            ts_payload = cli.station_time_series(sid, ttl_s=ttl_s)
        except Exception as exc:
            errors += 1
            print(f"[BACKFILL] WARN sid={sid}: {exc}")
            continue
        meta = meta_by_sid.get(sid, {"name": sid, "lat": None, "lon": None, "elev_m": None})
        for rd in (ts_payload or {}).get("readings") or []:
            pp = _extract_rain_from_reading(rd)
            if pp is None:
                continue
            obs_time_utc, time_src = parse_senamhi_obs_time_utc(rd, fetched_utc)
            if time_src != "station":
                continue
            st = _upsert_obs_record(
                obs_map,
                sid=sid,
                meta=meta,
                obs_time_utc=obs_time_utc,
                time_src=time_src,
                fetched_utc=fetched_utc,
                pp_f=pp,
            )
            if st == "new":
                new_obs += 1
            elif st == "replaced":
                replaced_obs += 1
    return new_obs, replaced_obs, errors, cli.network_calls


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingesta y backfill 48 h de observaciones SENAMHI")
    parser.add_argument(
        "--backfill-only",
        action="store_true",
        help="Solo ejecuta backfill /time-series en EMAs clave (evita llamada masiva a current-weather)",
    )
    parser.add_argument(
        "--no-backfill",
        action="store_true",
        help="Omite el backfill histórico de 48 h",
    )
    args = parser.parse_args()

    now = datetime.now(timezone.utc)
    cutoff_iso = (now - timedelta(days=RETENTION_DAYS)).strftime("%Y-%m-%dT%H:%M:%SZ")
    fetched_utc = now.strftime("%Y-%m-%dT%H:%M:%SZ")

    obs_rows = _load_jsonl_any(OBS_LOG_GZ_PATH)
    obs_map: dict[tuple[str, str], dict[str, Any]] = {
        (str(r.get("sid")), str(r.get("obs_hour_utc"))): r for r in obs_rows
    }

    new_obs = 0
    replaced_obs = 0
    fallback_count = 0

    if not args.backfill_only:
        snap = fetch_lima_live_snapshot()
        fetched_utc = snap.get("fetched_at_utc") or fetched_utc
        for s in snap.get("stations", []):
            sid = str(s.get("stationId"))
            pp = s.get("rain_mmh")
            if pp is None or s.get("latitude") is None or s.get("longitude") is None:
                continue
            obs_time_utc, time_src = parse_senamhi_obs_time_utc(s, fetched_utc)
            if time_src != "station":
                fallback_count += 1
            st = _upsert_obs_record(
                obs_map,
                sid=sid,
                meta={
                    "name": s.get("name"),
                    "lat": s["latitude"],
                    "lon": s["longitude"],
                    "elev_m": s.get("altitude"),
                },
                obs_time_utc=obs_time_utc,
                time_src=time_src,
                fetched_utc=fetched_utc,
                pp_f=float(pp),
            )
            if st == "new":
                new_obs += 1
            elif st == "replaced":
                replaced_obs += 1

    bf_new = bf_rep = bf_err = bf_calls = 0
    if not args.no_backfill:
        target_sids = _target_backfill_sids(obs_rows)
        bf_new, bf_rep, bf_err, bf_calls = backfill_from_time_series(
            obs_map,
            target_sids,
            fetched_utc=fetched_utc,
        )

    obs_rows = _save_jsonl_gz(OBS_LOG_GZ_PATH, list(obs_map.values()), cutoff_iso, "obs_hour_utc")
    print(
        f"[INGEST-OBS] OK: obs_total={len(obs_rows)} "
        f"(live: +{new_obs}/{replaced_obs}upd, backfill_48h: +{bf_new}/{bf_rep}upd, "
        f"err={bf_err}, api_calls_bf={bf_calls}), "
        f"fallback_time={fallback_count}, archivo={OBS_LOG_GZ_PATH.name}"
    )


if __name__ == "__main__":
    main()

