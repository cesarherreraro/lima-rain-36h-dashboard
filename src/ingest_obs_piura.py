"""Ingesta ligera de observaciones oficiales SENAMHI para Piura (departmentId='20').

Usa ``/stations/{id}/time-series`` (48 lecturas horarias en **1 llamada API**
por estación) para las 20 EMAs de Piura, con estricta separación de Lima:
- Escribe únicamente en ``outputs/piura_obs_log.jsonl.gz``.
- Carga exclusiones QC únicamente desde ``outputs/piura_ema_qc_report.json``
  (nunca usa las estaciones excluidas de Lima ``111286`` / ``472A0766``).
- Soporta ``--backfill-only`` para GitHub Actions ``ingest_obs.yml``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from senamhi_api import SenamhiClient
from verify_live import (
    RETENTION_DAYS,
    _load_jsonl_any,
    _save_jsonl_gz,
    parse_senamhi_obs_time_utc,
)

PIURA_DEPT_ID = "20"
PIURA_ARCHIVE_GZ_PATH = ROOT / "outputs" / "piura_forecast_archive.jsonl.gz"
PIURA_OBS_LOG_GZ_PATH = ROOT / "outputs" / "piura_obs_log.jsonl.gz"
PIURA_SNAPSHOT_PATH = ROOT / "outputs" / "piura_senamhi_live_snapshot.json"
PIURA_QC_REPORT_PATH = ROOT / "outputs" / "piura_ema_qc_report.json"

MAX_VALID_RAIN_MMH = 100.0


def fetch_piura_live_snapshot(client: SenamhiClient | None = None) -> dict[str, Any]:
    """Descarga el estado actual de las estaciones de Piura (departmentId='20') y avisos vigentes.

    Helper autocontenido (solo stdlib + ``SenamhiClient`` / ``requests``) para evitar
    importar ``run_live_piura`` (ML/geo) en ``.github/workflows/ingest_obs.yml``.
    """
    cli = client or SenamhiClient()
    reporting = cli.reporting_stations(PIURA_DEPT_ID)
    stations: list[dict[str, Any]] = []
    for item in reporting:
        sid = str(item["stationId"])
        try:
            cw = cli.current_weather(sid)
        except Exception as exc:
            stations.append({"stationId": sid, "ubigeo": item.get("ubigeo"), "error": str(exc)})
            continue
        vars_map = {
            v.get("code"): {"value": v.get("value"), "unit": v.get("unit")}
            for v in (cw.get("variables") or [])
        }
        stations.append(
            {
                "stationId": sid,
                "name": cw.get("name"),
                "ubigeo": cw.get("ubigeo") or item.get("ubigeo"),
                "latitude": float(cw["latitude"]) if cw.get("latitude") is not None else None,
                "longitude": float(cw["longitude"]) if cw.get("longitude") is not None else None,
                "altitude": cw.get("altitude"),
                "date": cw.get("date"),
                "time": cw.get("time"),
                "temp_c": (vars_map.get("TEMPERATURA") or {}).get("value"),
                "rain_mmh": (vars_map.get("LLUVIA") or {}).get("value"),
                "rh_pct": (vars_map.get("HUMEDAD") or {}).get("value"),
                "wind_dir_deg": (vars_map.get("VIENTO_DIRECCION") or {}).get("value"),
                "wind_ms": (vars_map.get("VIENTO_VELOCIDAD") or {}).get("value"),
                "water_level_m": (vars_map.get("NIVEL_DEL_AGUA") or {}).get("value"),
                "uv_index": (vars_map.get("INDICE_UV") or {}).get("value"),
            }
        )

    warnings = {
        "weather_active": cli.active_weather_warnings(),
        "short_term_active": cli.active_short_term_warnings(),
        "hydro_active": cli.active_hydro_warnings(),
    }
    snapshot = {
        "region": "piura",
        "department_id": PIURA_DEPT_ID,
        "source": "SENAMHI API Interoperabilidad v1.4.0",
        "fetched_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "network_calls": cli.network_calls,
        "stations_count": len(stations),
        "stations": stations,
        "warnings": warnings,
    }
    PIURA_SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    PIURA_SNAPSHOT_PATH.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
    return snapshot


def load_piura_qc_lists() -> tuple[list[str], set[str]]:
    """Lee la lista de EMAs de Piura y exclusiones QC desde ``piura_ema_qc_report.json``."""
    all_sids: list[str] = []
    excluded: set[str] = set()
    if PIURA_QC_REPORT_PATH.exists():
        qc = json.loads(PIURA_QC_REPORT_PATH.read_text(encoding="utf-8"))
        for key in ("qc_excluded_stations", "excluded_stations"):
            for item in qc.get(key) or []:
                sid = str(item.get("station_id") if isinstance(item, dict) else item)
                if sid:
                    excluded.add(sid)
        for s in qc.get("stations") or []:
            if not isinstance(s, dict):
                continue
            sid = str(s.get("station_id") or s.get("stationId") or "")
            if not sid:
                continue
            dec = str(s.get("decision") or "").upper()
            if dec in ("EXCLUDE", "EXCLUIR", "REJECT", "EXCLUDED_STUCK_ZERO"):
                excluded.add(sid)
            else:
                all_sids.append(sid)
    return sorted(set(all_sids)), excluded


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


def _upsert_piura_obs_record(
    obs_map: dict[tuple[str, str], dict[str, Any]],
    *,
    sid: str,
    meta: dict[str, Any],
    obs_time_utc: str,
    time_src: str,
    fetched_utc: str,
    pp_f: float,
    excluded_stuck: set[str],
) -> str:
    """Inserta o actualiza un registro en ``obs_map`` respetando reglas QC de Piura."""
    obs_hour_utc = obs_time_utc[:13] + ":00:00Z"
    k = (sid, obs_hour_utc)
    if sid in excluded_stuck:
        qc_status = "excluded_stuck"
    elif pp_f < 0.0:
        qc_status = "excluded_negative"
    elif pp_f > MAX_VALID_RAIN_MMH:
        qc_status = "excluded_spike"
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


def _seed_meta_from_snapshot(meta_by_sid: dict[str, dict[str, Any]]) -> None:
    if not PIURA_SNAPSHOT_PATH.exists():
        return
    try:
        snap = json.loads(PIURA_SNAPSHOT_PATH.read_text(encoding="utf-8"))
        for s in snap.get("stations") or []:
            sid = str(s.get("stationId") or "")
            if not sid:
                continue
            if sid not in meta_by_sid or meta_by_sid[sid].get("lat") is None:
                meta_by_sid[sid] = {
                    "name": s.get("name"),
                    "lat": s.get("latitude"),
                    "lon": s.get("longitude"),
                    "elev_m": s.get("altitude"),
                }
    except Exception:
        pass


def _target_backfill_sids(excluded_stuck: set[str]) -> list[str]:
    qc_sids, _ = load_piura_qc_lists()
    sids: set[str] = {s for s in qc_sids if s not in excluded_stuck}
    if PIURA_SNAPSHOT_PATH.exists():
        try:
            snap = json.loads(PIURA_SNAPSHOT_PATH.read_text(encoding="utf-8"))
            for s in snap.get("stations") or []:
                sid = str(s.get("stationId") or "")
                if sid and sid not in excluded_stuck:
                    sids.add(sid)
        except Exception:
            pass
    if PIURA_ARCHIVE_GZ_PATH.exists():
        for r in _load_jsonl_any(PIURA_ARCHIVE_GZ_PATH):
            if r.get("run_id") and r.get("sid"):
                sid = str(r["sid"])
                if sid not in excluded_stuck:
                    sids.add(sid)
    return sorted(sids)


def backfill_piura_time_series(
    obs_map: dict[tuple[str, str], dict[str, Any]],
    station_ids: list[str],
    fetched_utc: str,
    excluded_stuck: set[str],
    client: SenamhiClient | None = None,
    ttl_s: float = 1800.0,
) -> tuple[int, int, int, int]:
    """Descarga las últimas 48 h horarias vía ``/stations/{id}/time-series``."""
    cli = client or SenamhiClient()
    meta_by_sid: dict[str, dict[str, Any]] = {}
    for r in obs_map.values():
        s = str(r.get("sid") or "")
        if s and (s not in meta_by_sid or r.get("lat") is not None):
            meta_by_sid[s] = {
                "name": r.get("name"),
                "lat": r.get("lat"),
                "lon": r.get("lon"),
                "elev_m": r.get("elev_m"),
            }
    _seed_meta_from_snapshot(meta_by_sid)

    new_obs = 0
    replaced_obs = 0
    errors = 0
    for sid in station_ids:
        if sid in excluded_stuck:
            continue
        try:
            ts_payload = cli.station_time_series(sid, ttl_s=ttl_s)
        except Exception as exc:
            errors += 1
            print(f"[BACKFILL Piura] WARN sid={sid}: {exc}")
            continue
        meta = meta_by_sid.get(sid, {"name": sid, "lat": None, "lon": None, "elev_m": None})
        for rd in (ts_payload or {}).get("readings") or []:
            pp = _extract_rain_from_reading(rd)
            if pp is None:
                continue
            obs_time_utc, time_src = parse_senamhi_obs_time_utc(rd, fetched_utc)
            if time_src != "station":
                continue
            st = _upsert_piura_obs_record(
                obs_map,
                sid=sid,
                meta=meta,
                obs_time_utc=obs_time_utc,
                time_src=time_src,
                fetched_utc=fetched_utc,
                pp_f=pp,
                excluded_stuck=excluded_stuck,
            )
            if st == "new":
                new_obs += 1
            elif st == "replaced":
                replaced_obs += 1
    return new_obs, replaced_obs, errors, cli.network_calls


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingesta y backfill 48 h de observaciones SENAMHI para Piura")
    parser.add_argument(
        "--backfill-only",
        action="store_true",
        help="Solo ejecuta backfill /time-series en las 20 EMAs de Piura",
    )
    parser.add_argument(
        "--no-backfill",
        action="store_true",
        help="Omite el backfill histórico de 48 h",
    )
    args = parser.parse_args()

    _, excluded_stuck = load_piura_qc_lists()
    now = datetime.now(timezone.utc)
    cutoff_iso = (now - timedelta(days=RETENTION_DAYS)).strftime("%Y-%m-%dT%H:%M:%SZ")
    fetched_utc = now.strftime("%Y-%m-%dT%H:%M:%SZ")

    obs_rows = _load_jsonl_any(PIURA_OBS_LOG_GZ_PATH)
    obs_map: dict[tuple[str, str], dict[str, Any]] = {
        (str(r.get("sid")), str(r.get("obs_hour_utc"))): r for r in obs_rows
    }

    new_obs = 0
    replaced_obs = 0
    fallback_count = 0

    if not args.backfill_only:
        snap = fetch_piura_live_snapshot()
        fetched_utc = snap.get("fetched_at_utc") or fetched_utc
        for s in snap.get("stations", []):
            sid = str(s.get("stationId"))
            pp = s.get("rain_mmh")
            if pp is None or s.get("latitude") is None or s.get("longitude") is None:
                continue
            obs_time_utc, time_src = parse_senamhi_obs_time_utc(s, fetched_utc)
            if time_src != "station":
                fallback_count += 1
            st = _upsert_piura_obs_record(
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
                excluded_stuck=excluded_stuck,
            )
            if st == "new":
                new_obs += 1
            elif st == "replaced":
                replaced_obs += 1

    bf_new = bf_rep = bf_err = bf_calls = 0
    if not args.no_backfill:
        target_sids = _target_backfill_sids(excluded_stuck)
        bf_new, bf_rep, bf_err, bf_calls = backfill_piura_time_series(
            obs_map,
            target_sids,
            fetched_utc=fetched_utc,
            excluded_stuck=excluded_stuck,
        )

    obs_rows = _save_jsonl_gz(PIURA_OBS_LOG_GZ_PATH, list(obs_map.values()), cutoff_iso, "obs_hour_utc")
    print(
        f"[INGEST-OBS Piura] OK: obs_total={len(obs_rows)} "
        f"(stations_targeted={len(_target_backfill_sids(excluded_stuck))}, "
        f"excluded_stuck={sorted(excluded_stuck)}, "
        f"live: +{new_obs}/{replaced_obs}upd, backfill_48h: +{bf_new}/{bf_rep}upd, "
        f"err={bf_err}, api_calls_bf={bf_calls}), "
        f"fallback_time={fallback_count}, archivo={PIURA_OBS_LOG_GZ_PATH.name}"
    )


if __name__ == "__main__":
    main()
