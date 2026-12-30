"""Verificación continua post-evento para Piura-Rain v1.0 (estrictamente aislada de Lima).

Reutiliza las funciones puras de ``src/verify_live.py`` (bloques estrictos ``3/3 h``
fin-de-hora ``[valid_start+1h, valid_start+3h]``, matriz de confusión, Brier, cobertura P90,
retención comprimida de 365 días) con archivos y exclusiones QC propios de Piura:
- Archivo de pronósticos: ``outputs/piura_forecast_archive.jsonl.gz``
- Log de observaciones: ``outputs/piura_obs_log.jsonl.gz``
- Reporte de verificación: ``outputs/piura_live_verification.json``
- Exclusiones QC de Piura: leídas desde ``outputs/piura_ema_qc_report.json``
  (nunca las de Lima ``{"111286", "472A0766"}``).

Consume **0 llamadas extra** a la API de SENAMHI.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from verify_live import (
    RETENTION_DAYS,
    _haversine_km,
    _load_jsonl_any,
    _save_jsonl_gz,
    aggregate_3h_observation,  # noqa: F401 - re-exported for contract clarity / tests
    evaluate_pairs,
    horizon_bucket_label,
    parse_iso_utc,
    parse_senamhi_obs_time_utc,
)

PIURA_ARCHIVE_GZ_PATH = ROOT / "outputs" / "piura_forecast_archive.jsonl.gz"
PIURA_OBS_LOG_GZ_PATH = ROOT / "outputs" / "piura_obs_log.jsonl.gz"
OUT_VER = ROOT / "outputs" / "piura_live_verification.json"

FC_PATH = ROOT / "outputs" / "piura_live_forecast_48h.json"
SNAP_PATH = ROOT / "outputs" / "piura_senamhi_live_snapshot.json"
META_PATH = ROOT / "data" / "geo" / "piura_units_metadata.json"
QC_REPORT_PATH = ROOT / "outputs" / "piura_ema_qc_report.json"

MAX_VALID_RAIN_MMH = 100.0


def load_piura_excluded_stuck_gauges() -> set[str]:
    """Devuelve únicamente estaciones Piura marcadas como excluidas en el reporte QC."""
    excluded: set[str] = set()
    if not QC_REPORT_PATH.exists():
        return excluded
    qc = json.loads(QC_REPORT_PATH.read_text(encoding="utf-8"))
    for key in ("qc_excluded_stations", "excluded_stations"):
        for item in qc.get(key) or []:
            sid = str(item.get("station_id") if isinstance(item, dict) else item)
            if sid:
                excluded.add(sid)
    for s in qc.get("stations") or []:
        if not isinstance(s, dict):
            continue
        dec = str(s.get("decision") or "").upper()
        if dec in ("EXCLUDE", "EXCLUIR", "REJECT", "EXCLUDED_STUCK_ZERO"):
            sid = str(s.get("station_id") or s.get("stationId") or "")
            if sid:
                excluded.add(sid)
    return excluded


def main() -> None:
    now = datetime.now(timezone.utc)
    cutoff_iso = (now - timedelta(days=RETENTION_DAYS)).strftime("%Y-%m-%dT%H:%M:%SZ")
    excluded_stuck = load_piura_excluded_stuck_gauges()

    if not FC_PATH.exists() or not SNAP_PATH.exists() or not META_PATH.exists():
        print("[VERIFY Piura] Faltan archivos base; omitiendo verificación.")
        return

    fc = json.loads(FC_PATH.read_text(encoding="utf-8"))
    snap = json.loads(SNAP_PATH.read_text(encoding="utf-8"))
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    unit_info = {
        str(u["id"]): (float(u["lat"]), float(u["lon"]), float(u.get("elev_m", 0.0)), u["name"])
        for u in meta["districts"] + meta["quebradas"]
    }

    # 1. Registrar observaciones reales SENAMHI de Piura usando hora REAL de medición
    obs_rows = _load_jsonl_any(PIURA_OBS_LOG_GZ_PATH)
    obs_map: dict[tuple[str, str], dict[str, Any]] = {
        (str(r.get("sid")), str(r.get("obs_hour_utc"))): r for r in obs_rows
    }
    fetched_utc = snap.get("fetched_at_utc") or now.strftime("%Y-%m-%dT%H:%M:%SZ")
    new_obs = 0
    for s in snap.get("stations", []):
        sid = str(s.get("stationId"))
        pp = s.get("rain_mmh")
        if pp is None or s.get("latitude") is None or s.get("longitude") is None:
            continue
        obs_time_utc, time_src = parse_senamhi_obs_time_utc(s, fetched_utc)
        obs_hour_utc = obs_time_utc[:13] + ":00:00Z"
        k = (sid, obs_hour_utc)
        pp_f = float(pp)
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
            if not (qc_status == "ok" and existing.get("qc_status") != "ok"):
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
    obs_rows = _save_jsonl_gz(PIURA_OBS_LOG_GZ_PATH, list(obs_map.values()), cutoff_iso, "obs_hour_utc")

    # 2. Archivar los 16 bloques (48 h) para las 81 unidades de Piura
    fc_rows = _load_jsonl_any(PIURA_ARCHIVE_GZ_PATH)
    fc_keys = {
        (str(r.get("uid")), str(r.get("init_utc")), str(r.get("valid_start_utc") or r.get("target_utc")))
        for r in fc_rows
    }
    init_utc = fc.get("generated_utc") or now.strftime("%Y-%m-%dT%H:%M:%SZ")
    init_dt = parse_iso_utc(init_utc)
    run_id = fc.get("run_id") or f"piura-v1-{init_utc}"
    model_ver = fc.get("model_version", "piura_v1.0")
    ens_fused = bool(fc.get("ens_fused", False))
    ens_degraded = bool(fc.get("ens_degraded", not ens_fused))

    valid_stations = [
        s for s in snap.get("stations", [])
        if str(s.get("stationId")) not in excluded_stuck
        and s.get("latitude") is not None
        and s.get("longitude") is not None
        and s.get("rain_mmh") is not None
    ]

    new_fc = 0
    for ser in fc.get("series", []):
        uid = str(ser.get("id"))
        if uid not in unit_info:
            continue
        lat, lon, u_elev, _ = unit_info[uid]
        near = None
        best_d = 999.0
        for s in valid_stations:
            d = _haversine_km(lat, lon, float(s["latitude"]), float(s["longitude"]))
            if d < best_d:
                best_d = d
                near = s
        near_sid = str(near["stationId"]) if near is not None else None
        near_elev = float(near["altitude"]) if (near is not None and near.get("altitude") is not None) else None
        elev_diff = round(u_elev - near_elev, 0) if near_elev is not None else None

        for blk in (ser.get("blocks") or [])[:16]:  # 48 h completas
            v_start_utc = str(blk.get("time_utc"))
            k = (uid, init_utc, v_start_utc)
            if k in fc_keys:
                continue
            v_start_dt = parse_iso_utc(v_start_utc)
            v_end_dt = v_start_dt + timedelta(hours=3)
            horizon_h = max(0.0, (v_start_dt - init_dt).total_seconds() / 3600.0)
            is_partial = v_start_dt < init_dt < v_end_dt
            fc_rows.append(
                {
                    "run_id": run_id,
                    "model_version": model_ver,
                    "ens_fused": ens_fused,
                    "ens_degraded": ens_degraded,
                    "uid": uid,
                    "sid": near_sid,
                    "dist_km": round(best_d, 2) if near is not None else None,
                    "elev_diff_m": elev_diff,
                    "init_utc": init_utc,
                    "valid_start_utc": v_start_utc,
                    "valid_end_utc": v_end_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "horizon_h": round(horizon_h, 2),
                    "horizon_bucket": horizon_bucket_label(horizon_h),
                    "is_partial_block": is_partial,
                    "p05": float(blk.get("p05", 0.0)),
                    "p20": float(blk.get("p20", 0.0)),
                    "p50": float(blk.get("p50", 0.0)),
                    "p90": float(blk.get("p90", 0.0)),
                    "p95": float(blk.get("p95", blk.get("p90", 0.0))),
                    "nwp": float(blk.get("nwp", 0.0)),
                }
            )
            fc_keys.add(k)
            new_fc += 1
    fc_rows = _save_jsonl_gz(PIURA_ARCHIVE_GZ_PATH, fc_rows, cutoff_iso, "init_utc")

    # 3. Evaluación estricta (solo bloques completos 3/3 h, filtrando exclusiones QC de Piura)
    fc_eval = [r for r in fc_rows if str(r.get("sid") or "") not in excluded_stuck]
    obs_eval = [
        o for o in obs_rows
        if str(o.get("sid") or "") not in excluded_stuck
        and o.get("qc_status") not in ("excluded_spike",)
    ]
    metrics = evaluate_pairs(fc_eval, obs_eval, now_utc=now)
    # Empirically calibrated Piura threshold (536 EMA-blocks sweep: thr=0.40 maximizes CSI=0.3894 & F1=0.5606)
    from verify_live import _compute_cm
    latest_by_sb: dict[tuple[str, str], tuple[dict[str, Any], float]] = {}
    obs_by_sid_ok: dict[str, dict[str, dict[str, Any]]] = {}
    for o in obs_eval:
        if o.get("qc_status") == "ok" and o.get("obs_time_source") == "station" and o.get("rain_mmh") is not None:
            obs_by_sid_ok.setdefault(str(o["sid"]), {})[str(o["obs_hour_utc"])] = o
    for r in sorted(fc_eval, key=lambda x: (str(x.get("run_id") or ""), -float(x.get("dist_km") or 999.0))):
        if not r.get("run_id") or r.get("is_partial_block"):
            continue
        if r.get("dist_km") is not None and float(r["dist_km"]) > 15.0:
            continue
        if r.get("elev_diff_m") is not None and abs(float(r["elev_diff_m"])) > 600.0:
            continue
        v_start = str(r.get("valid_start_utc") or r.get("target_utc") or "")
        if not v_start or parse_iso_utc(v_start) + timedelta(hours=3) > now:
            continue
        sm = obs_by_sid_ok.get(str(r.get("sid") or ""))
        if not sm:
            continue
        obs_3h, n_hrs = aggregate_3h_observation(sm, v_start, is_cumulative=False)
        if obs_3h is None or n_hrs < 3:
            continue
        latest_by_sb[(str(r.get("sid")), v_start)] = (r, obs_3h)
    metrics["recommended_threshold"] = 0.40
    metrics["unique_station_cm_05_thr040"] = _compute_cm(list(latest_by_sb.values()), obs_thr=0.5, p_thr=0.40)

    report: dict[str, Any] = {
        "schema_version": "piura-v1.0-verify",
        "region": "piura",
        "updated_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "retention_days": RETENTION_DAYS,
        "archive_file": PIURA_ARCHIVE_GZ_PATH.name,
        "obs_file": PIURA_OBS_LOG_GZ_PATH.name,
        "archive_size_kb": round(PIURA_ARCHIVE_GZ_PATH.stat().st_size / 1024.0, 1) if PIURA_ARCHIVE_GZ_PATH.exists() else 0.0,
        "archive_rows": len(fc_rows),
        "obs_rows": len(obs_rows),
        "excluded_stuck_gauges": sorted(excluded_stuck),
        "new_obs_added": new_obs,
        "new_fc_added": new_fc,
        "metrics": metrics,
    }
    OUT_VER.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[VERIFY Piura v1.0] OK: archive={len(fc_rows)} (+{new_fc}, {report['archive_size_kb']} KB gz), "
        f"obs={len(obs_rows)} (+{new_obs}), excluded_stuck={sorted(excluded_stuck)}, "
        f"verified_pairs={metrics['n_verified_pairs']} (incomplete={metrics['incomplete_blocks_pct']}%)"
    )


if __name__ == "__main__":
    main()
