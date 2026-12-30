"""Verificación continua post-evento para Lima-Rain 48h (M01 + M02, v1.4).

Mejoras respecto a v1.3:
- M01 (temporalidad y acumulación 3 h):
  * Parsea la fecha y hora REAL de observación de cada EMA SENAMHI (``date`` + ``time``
    en hora local ``America/Lima``, UTC-5 -> UTC), conservando ``fetched_at_utc`` aparte.
  * Excluye pluviómetros atascados conocidos (QC: ``111286``, ``472A0766``).
  * Deduplica por ``(sid, obs_hour_utc)``.
  * Calcula el total real de 3 h sumando exactamente 3 lecturas horarias distintas dentro
    de ``[valid_start_utc, valid_end_utc)``. Nunca convierte horas faltantes en 0.0.
    Si un sensor reportara acumulado de contador (``is_cumulative=True``), calcula el
    incremento positivo y maneja reinicios.
  * Excluye bloques incompletos de la evaluación principal y reporta ``incomplete_blocks_pct``.
- M02 (48 h completas y retención >= 12 meses comprimida):
  * Archiva los **16 bloques (48 h)** para **las 68 unidades oficiales** (no solo 8 bloques
    ni solo unidades <= 15 km), con ``run_id``, ``model_version``, ``ens_fused``,
    ``ens_degraded``, ``is_partial_block`` y ``horizon_h``.
  * Retención de **365 días** en archivos comprimidos ``.jsonl.gz`` dentro del repo público.
  * Evalúa desempeño separado por horizonte: ``0-3h``, ``3-6h``, ``6-12h``, ``12-24h``,
    ``24-36h`` y ``36-48h``.

Consume **0 llamadas extra** a la API de SENAMHI.
"""

from __future__ import annotations

import gzip
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE_GZ_PATH = ROOT / "outputs" / "forecast_archive.jsonl.gz"
OBS_LOG_GZ_PATH = ROOT / "outputs" / "senamhi_obs_log.jsonl.gz"
LEGACY_ARCHIVE_PATH = ROOT / "outputs" / "forecast_archive.jsonl"
LEGACY_OBS_LOG_PATH = ROOT / "outputs" / "senamhi_obs_log.jsonl"
OUT_VER = ROOT / "outputs" / "live_verification.json"

RETENTION_DAYS = 365
EXCLUDED_STUCK_GAUGES = {"111286", "472A0766"}
PET_TZ = timezone(timedelta(hours=-5))
HORIZON_BUCKETS = [
    ("0-3h", 0, 3),
    ("3-6h", 3, 6),
    ("6-12h", 6, 12),
    ("12-24h", 12, 24),
    ("24-36h", 24, 36),
    ("36-48h", 36, 48),
]


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(math.sqrt(a))


def parse_senamhi_obs_time_utc(station: dict[str, Any], fetched_at_utc: str) -> tuple[str, str]:
    """Convierte ``date`` (DD/MM/YYYY) + ``time`` (HH:MM) en PET a UTC ISO-8601.

    Devuelve ``(obs_time_utc, source)`` donde ``source`` es ``"station"`` o ``"fetched_fallback"``.
    """
    d_str = str(station.get("date") or "").strip()
    t_str = str(station.get("time") or "").strip()
    if d_str and t_str:
        for fmt in ("%d/%m/%Y %H:%M", "%d/%m/%Y %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S"):
            try:
                dt_pet = datetime.strptime(f"{d_str} {t_str}", fmt).replace(tzinfo=PET_TZ)
                dt_utc = dt_pet.astimezone(timezone.utc)
                return dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ"), "station"
            except ValueError:
                continue
    return fetched_at_utc, "fetched_fallback"


def parse_iso_utc(ts: str) -> datetime:
    return datetime.strptime(ts[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)


def compute_rain_increment(prev_val: float | None, curr_val: float, is_cumulative: bool = False) -> float:
    """Devuelve incremento horario en mm; maneja reinicio de contador acumulado."""
    if not is_cumulative or prev_val is None:
        return max(0.0, float(curr_val))
    if curr_val < prev_val:
        # Reinicio de contador (p. ej. 00:00 PET)
        return max(0.0, float(curr_val))
    return max(0.0, float(curr_val) - float(prev_val))


def aggregate_3h_observation(
    obs_by_hour: dict[str, dict[str, Any]],
    valid_start_utc: str,
    is_cumulative: bool = False,
) -> tuple[float | None, int]:
    """Suma exactamente las 3 horas en convención fin-de-hora ``[valid_start+1h, valid_start+3h]``.

    Alineado con ``run_live_v14.py`` (Open-Meteo precipitación acumulada en la hora previa).
    Nunca convierte horas faltantes en 0.0. Devuelve ``(total_mm_or_None, n_hours_present)``.
    """
    t0 = parse_iso_utc(valid_start_utc)
    hours = [(t0 + timedelta(hours=i)).strftime("%Y-%m-%dT%H:00:00Z") for i in range(1, 4)]
    present_vals: list[float] = []
    for h_iso in hours:
        rec = obs_by_hour.get(h_iso)
        if rec is None or rec.get("rain_mmh") is None:
            continue
        present_vals.append(float(rec["rain_mmh"]))

    n_present = len(present_vals)
    if n_present < 3:
        return None, n_present

    if is_cumulative:
        prev_h = (t0 - timedelta(hours=1)).strftime("%Y-%m-%dT%H:00:00Z")
        prev_rec = obs_by_hour.get(prev_h)
        prev_v = float(prev_rec["rain_mmh"]) if (prev_rec and prev_rec.get("rain_mmh") is not None) else None
        total = 0.0
        cur_prev = prev_v
        for v in present_vals:
            total += compute_rain_increment(cur_prev, v, is_cumulative=True)
            cur_prev = v
        return round(total, 3), 3

    return round(sum(present_vals), 3), 3


def horizon_bucket_label(horizon_h: float) -> str:
    for label, lo, hi in HORIZON_BUCKETS:
        if lo <= horizon_h < hi or (label == "36-48h" and horizon_h == 48):
            return label
    return "other"


def _load_jsonl_any(gz_path: Path, legacy_path: Path | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if gz_path.exists():
        with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except Exception:
                    continue
    elif legacy_path and legacy_path.exists():
        for line in legacy_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return rows


def _save_jsonl_gz(gz_path: Path, rows: list[dict[str, Any]], cutoff_iso: str, ts_key: str) -> list[dict[str, Any]]:
    kept = [r for r in rows if str(r.get(ts_key, "")) >= cutoff_iso]
    gz_path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in kept) + ("\n" if kept else "")
    with gzip.open(gz_path, "wt", encoding="utf-8", compresslevel=6) as fh:
        fh.write(content)
    return kept


def _compute_cm(pairs: list[tuple[dict[str, Any], float]], obs_thr: float = 0.5, p_thr: float = 0.35) -> dict[str, Any]:
    if not pairs:
        return {"n_pairs": 0}
    tp = fp = fn = tn = 0
    for rec, y in pairs:
        yt = float(y) >= obs_thr
        yp = float(rec.get("p05", 0.0)) >= p_thr
        if yt and yp:
            tp += 1
        elif not yt and yp:
            fp += 1
        elif yt and not yp:
            fn += 1
        else:
            tn += 1
    pod = (tp / (tp + fn)) if (tp + fn) > 0 else None
    far = (fp / (tp + fp)) if (tp + fp) > 0 else None
    csi = (tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else None
    return {
        "n_pairs": len(pairs),
        "obs_thr_mm3h": obs_thr,
        "p_thr": p_thr,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "pod": round(pod, 4) if pod is not None else None,
        "far": round(far, 4) if far is not None else None,
        "csi": round(csi, 4) if csi is not None else None,
    }


def _compute_metrics_subset(pairs: list[tuple[dict[str, Any], float]]) -> dict[str, Any]:
    if not pairs:
        return {"n_pairs": 0}
    n = len(pairs)
    p05s = [float(p[0].get("p05", 0.0)) for p in pairs]
    p50s = [float(p[0].get("p50", 0.0)) for p in pairs]
    p90s = [float(p[0].get("p90", 0.0)) for p in pairs]
    nwps = [float(p[0].get("nwp", 0.0)) for p in pairs]
    ys = [float(p[1]) for p in pairs]
    y_bin = [1 if y >= 0.5 else 0 for y in ys]

    brier = sum((p - y) ** 2 for p, y in zip(p05s, y_bin)) / n
    mae_p50 = sum(abs(p - y) for p, y in zip(p50s, ys)) / n
    cov90 = sum(1 for q, y in zip(p90s, ys) if y <= q) / n
    wet_pairs = [(q, y) for q, y in zip(p90s, ys) if y >= 0.5]
    cov90_wet = (sum(1 for q, y in wet_pairs if y <= q) / len(wet_pairs)) if wet_pairs else None
    tp = sum(1 for p, y in zip(p05s, y_bin) if p >= 0.25 and y == 1)
    fp = sum(1 for p, y in zip(p05s, y_bin) if p >= 0.25 and y == 0)
    fn = sum(1 for p, y in zip(p05s, y_bin) if p < 0.25 and y == 1)
    pod = (tp / (tp + fn)) if (tp + fn) > 0 else None
    far = (fp / (tp + fp)) if (tp + fp) > 0 else None
    return {
        "n_pairs": n,
        "wet_rate_obs": round(sum(y_bin) / n, 4),
        "brier_05": round(brier, 4),
        "mae_p50_mm3h": round(mae_p50, 3),
        "empirical_p90_coverage": round(cov90, 4),
        "empirical_p90_coverage_wet_05": round(cov90_wet, 4) if cov90_wet is not None else None,
        "pod_05_thr025": round(pod, 4) if pod is not None else None,
        "far_05_thr025": round(far, 4) if far is not None else None,
        "cm_05_thr035": _compute_cm(pairs, obs_thr=0.5, p_thr=0.35),
        "mean_obs_mm3h": round(sum(ys) / n, 3),
        "mean_nwp_mm3h": round(sum(nwps) / n, 3),
        "mean_p90_mm3h": round(sum(p90s) / n, 3),
    }


def evaluate_pairs(
    fc_rows: list[dict[str, Any]],
    obs_rows: list[dict[str, Any]],
    now_utc: datetime | None = None,
    max_dist_km: float = 15.0,
    max_elev_diff_m: float = 600.0,
    spike_post_gap_mmh: float | None = None,
) -> dict[str, Any]:
    """Empareja pronósticos vencidos con acumulados completos de 3 h (M01 + M02)."""
    obs_by_sid: dict[str, dict[str, dict[str, Any]]] = {}
    n_fallback_obs = 0
    for o in obs_rows:
        if o.get("qc_status") in (
            "excluded_stuck",
            "excluded_negative",
            "diagnostic_fallback_time",
            "suspect_spike_post_gap",
        ):
            if o.get("qc_status") == "diagnostic_fallback_time":
                n_fallback_obs += 1
            continue
        if o.get("obs_time_source") != "station":
            n_fallback_obs += 1
            continue
        if o.get("rain_mmh") is None or float(o["rain_mmh"]) < 0.0:
            continue
        sid = str(o.get("sid"))
        obs_by_sid.setdefault(sid, {})[str(o["obs_hour_utc"])] = o

    # Optional QC: flag extreme single-hour spikes immediately following a missing hour (e.g. tipping-bucket release/glitch)
    n_suspect_spikes = 0
    if spike_post_gap_mmh is not None:
        for sid, sm in obs_by_sid.items():
            to_drop: list[str] = []
            for h_iso, rec in sm.items():
                if float(rec["rain_mmh"]) > spike_post_gap_mmh:
                    prev_iso = (parse_iso_utc(h_iso) - timedelta(hours=1)).strftime("%Y-%m-%dT%H:00:00Z")
                    if prev_iso not in sm:
                        to_drop.append(h_iso)
            for h_iso in to_drop:
                del sm[h_iso]
                n_suspect_spikes += 1

    now_dt = now_utc or datetime.now(timezone.utc)
    pairs_complete: list[tuple[dict[str, Any], float]] = []
    by_horizon: dict[str, list[tuple[dict[str, Any], float]]] = {}
    n_candidates_elapsed = 0
    n_incomplete = 0
    n_partial_skipped = 0
    n_legacy_excluded = 0

    for r in fc_rows:
        # Audit #5 P0: keep legacy rows (without run_id) out of current v1.4 metrics
        if not r.get("run_id"):
            n_legacy_excluded += 1
            continue
        v_start = r.get("valid_start_utc") or r.get("target_utc")
        if not v_start:
            continue
        v_start_dt = parse_iso_utc(v_start)
        v_end_dt = v_start_dt + timedelta(hours=3)
        is_partial = bool(r.get("is_partial_block", False))
        init_s = r.get("init_utc")
        if init_s:
            try:
                init_dt_r = parse_iso_utc(str(init_s))
                if v_start_dt < init_dt_r < v_end_dt:
                    is_partial = True
            except Exception:
                pass
        if is_partial:
            n_partial_skipped += 1
            continue
        sid = r.get("sid")
        if not sid or str(sid) in EXCLUDED_STUCK_GAUGES:
            continue
        if r.get("dist_km") is not None and float(r["dist_km"]) > max_dist_km:
            continue
        if r.get("elev_diff_m") is not None and abs(float(r["elev_diff_m"])) > max_elev_diff_m:
            continue
        if v_end_dt > now_dt:
            continue
        n_candidates_elapsed += 1
        sm = obs_by_sid.get(str(sid))
        if not sm:
            n_incomplete += 1
            continue
        obs_3h, n_hrs = aggregate_3h_observation(sm, v_start, is_cumulative=False)
        if obs_3h is None or n_hrs < 3:
            n_incomplete += 1
            continue
        pairs_complete.append((r, obs_3h))
        hb = r.get("horizon_bucket") or horizon_bucket_label(float(r.get("horizon_h", 0)))
        by_horizon.setdefault(hb, []).append((r, obs_3h))

    inc_pct = round(100.0 * n_incomplete / n_candidates_elapsed, 1) if n_candidates_elapsed > 0 else None
    metrics = _compute_metrics_subset(pairs_complete)
    metrics["n_verified_pairs"] = len(pairs_complete)
    metrics["n_candidates_elapsed"] = n_candidates_elapsed
    metrics["n_incomplete_excluded"] = n_incomplete
    metrics["incomplete_blocks_pct"] = inc_pct
    metrics["n_partial_blocks_excluded"] = n_partial_skipped
    metrics["n_legacy_rows_excluded"] = n_legacy_excluded
    metrics["n_fallback_obs_excluded"] = n_fallback_obs
    metrics["n_suspect_spikes_excluded"] = n_suspect_spikes
    metrics["unique_stations_in_pairs"] = len({str(p[0].get("sid")) for p in pairs_complete})
    metrics["unique_block_intervals"] = len({str(p[0].get("valid_start_utc") or p[0].get("target_utc")) for p in pairs_complete})
    metrics["n_wet_pairs_05"] = sum(1 for _, y in pairs_complete if y >= 0.5)
    latest_by_ub: dict[tuple[str, str], tuple[dict[str, Any], float]] = {}
    for rec, y in sorted(pairs_complete, key=lambda p: str(p[0].get("run_id") or "")):
        ub_key = (str(rec.get("uid")), str(rec.get("valid_start_utc") or rec.get("target_utc")))
        latest_by_ub[ub_key] = (rec, y)
    metrics["unique_cm_05_thr035"] = _compute_cm(list(latest_by_ub.values()), obs_thr=0.5, p_thr=0.35)

    # Second deduplicated matrix by (sid, valid_start_utc) to prevent shared-EMA pseudo-replication
    def _dist_tiebreak(rec: dict[str, Any]) -> tuple[float, float, str]:
        d_km = float(rec["dist_km"]) if rec.get("dist_km") is not None else float("inf")
        el_d = abs(float(rec["elev_diff_m"])) if rec.get("elev_diff_m") is not None else float("inf")
        return (d_km, el_d, str(rec.get("uid") or ""))

    best_by_sb: dict[tuple[str, str], tuple[dict[str, Any], float]] = {}
    for rec, y in latest_by_ub.values():
        sb_key = (str(rec.get("sid")), str(rec.get("valid_start_utc") or rec.get("target_utc")))
        cur = best_by_sb.get(sb_key)
        if cur is None:
            best_by_sb[sb_key] = (rec, y)
        else:
            run_new = str(rec.get("run_id") or "")
            run_cur = str(cur[0].get("run_id") or "")
            if run_new > run_cur or (run_new == run_cur and _dist_tiebreak(rec) < _dist_tiebreak(cur[0])):
                best_by_sb[sb_key] = (rec, y)
    sb_pairs = list(best_by_sb.values())
    metrics["unique_station_cm_05_thr035"] = _compute_cm(sb_pairs, obs_thr=0.5, p_thr=0.35)
    sb_wet = [(float(rec.get("p90", 0.0)), float(y)) for rec, y in sb_pairs if float(y) >= 0.5]
    metrics["unique_station_p90_coverage_wet_05"] = (
        round(sum(1 for q, y in sb_wet if y <= q) / len(sb_wet), 4) if sb_wet else None
    )

    metrics["by_horizon"] = {lbl: _compute_metrics_subset(by_horizon.get(lbl, [])) for lbl, _, _ in HORIZON_BUCKETS}
    if not pairs_complete:
        metrics["note"] = "Precisión de esta versión aún en evaluación (sin pares completos 3/3 h vencidos con run_id)."
    return metrics


def main() -> None:
    now = datetime.now(timezone.utc)
    cutoff_iso = (now - timedelta(days=RETENTION_DAYS)).strftime("%Y-%m-%dT%H:%M:%SZ")

    fc_path = ROOT / "outputs" / "live_forecast_48h_v14.json"
    if not fc_path.exists():
        fc_path = ROOT / "outputs" / "live_forecast_36h_v12.json"
    snap_path = ROOT / "outputs" / "senamhi_live_snapshot.json"
    meta_path = ROOT / "data" / "geo" / "units_68_metadata.json"

    if not fc_path.exists() or not snap_path.exists() or not meta_path.exists():
        print("[VERIFY] Faltan archivos base; omitiendo verificación.")
        return

    fc = json.loads(fc_path.read_text(encoding="utf-8"))
    snap = json.loads(snap_path.read_text(encoding="utf-8"))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    unit_info = {
        u["id"]: (float(u["lat"]), float(u["lon"]), float(u.get("elev_m", 0.0)), u["name"])
        for u in meta["districts"] + meta["quebradas"]
    }

    # 1. Registrar observaciones reales SENAMHI usando hora REAL de medición
    obs_rows = _load_jsonl_any(OBS_LOG_GZ_PATH, LEGACY_OBS_LOG_PATH)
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
    obs_rows = _save_jsonl_gz(OBS_LOG_GZ_PATH, list(obs_map.values()), cutoff_iso, "obs_hour_utc")

    # 2. Archivar los 16 bloques (48 h) para las 68 unidades oficiales
    fc_rows = _load_jsonl_any(ARCHIVE_GZ_PATH, LEGACY_ARCHIVE_PATH)
    fc_keys = {(str(r.get("uid")), str(r.get("init_utc")), str(r.get("valid_start_utc") or r.get("target_utc"))) for r in fc_rows}
    init_utc = fc.get("generated_utc") or now.strftime("%Y-%m-%dT%H:%M:%SZ")
    init_dt = parse_iso_utc(init_utc)
    run_id = fc.get("run_id") or init_utc
    model_ver = fc.get("model_version", "v1.4-FCST")
    ens_fused = bool(fc.get("ens_fused", False))
    ens_degraded = bool(fc.get("ens_degraded", not ens_fused))

    valid_stations = [
        s for s in snap.get("stations", [])
        if str(s.get("stationId")) not in EXCLUDED_STUCK_GAUGES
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
    fc_rows = _save_jsonl_gz(ARCHIVE_GZ_PATH, fc_rows, cutoff_iso, "init_utc")

    # 3. Evaluación estricta (solo bloques completos 3/3 h, no parciales; QC pico post-hueco >15 mm/h en Lima)
    metrics = evaluate_pairs(fc_rows, obs_rows, now_utc=now, spike_post_gap_mmh=15.0)
    report = {
        "schema_version": "v1.4-verify",
        "updated_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "retention_days": RETENTION_DAYS,
        "archive_file": ARCHIVE_GZ_PATH.name,
        "obs_file": OBS_LOG_GZ_PATH.name,
        "archive_size_kb": round(ARCHIVE_GZ_PATH.stat().st_size / 1024.0, 1) if ARCHIVE_GZ_PATH.exists() else 0.0,
        "archive_rows": len(fc_rows),
        "obs_rows": len(obs_rows),
        "new_obs_added": new_obs,
        "new_fc_added": new_fc,
        "metrics": metrics,
    }
    OUT_VER.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[VERIFY v1.4] OK: archive={len(fc_rows)} (+{new_fc}, {report['archive_size_kb']} KB gz), "
        f"obs={len(obs_rows)} (+{new_obs}), verified_pairs={metrics['n_verified_pairs']} "
        f"(incomplete={metrics['incomplete_blocks_pct']}%)"
    )


if __name__ == "__main__":
    main()
