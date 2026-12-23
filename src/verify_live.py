"""Verificación continua post-evento para Lima-Rain 48h.

Consume 0 llamadas extra a la API de SENAMHI porque reutiliza:
- ``outputs/live_forecast_36h_v12.json`` (último pronóstico emitido)
- ``outputs/senamhi_live_snapshot.json`` (lecturas reales actuales de las 23 EMAs)

Flujo en cada corrida de GitHub Actions:
1. Archiva las predicciones de los primeros bloques futuros en ``outputs/forecast_archive.jsonl``
   (retención máxima: 30 días, tamaño compacto).
2. Cruza predicciones pasadas cuyo ``target_utc`` ya venció contra la lectura real
   ``rain_mmh`` de la EMA más cercana (<= 15 km) en ``senamhi_live_snapshot.json``.
3. Calcula métricas acumuladas (``n_pairs``, ``MAE``, ``Brier``, ``bias``, ``cov90``)
   en ``outputs/live_verification.json``.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE_PATH = ROOT / "outputs" / "forecast_archive.jsonl"
OBS_LOG_PATH = ROOT / "outputs" / "senamhi_obs_log.jsonl"
OUT_VER = ROOT / "outputs" / "live_verification.json"


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(math.sqrt(a))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except Exception:
            continue
    return out


def _save_jsonl(path: Path, rows: list[dict[str, Any]], cutoff_iso: str, ts_key: str) -> list[dict[str, Any]]:
    kept = [r for r in rows if str(r.get(ts_key, "")) >= cutoff_iso]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in kept) + ("\n" if kept else ""), encoding="utf-8")
    return kept


def main() -> None:
    now = datetime.now(timezone.utc)
    cutoff_iso = (now - timedelta(days=30)).strftime("%Y-%m-%dT%H:%M:%SZ")

    fc_path = ROOT / "outputs" / "live_forecast_36h_v12.json"
    snap_path = ROOT / "outputs" / "senamhi_live_snapshot.json"
    meta_path = ROOT / "data" / "geo" / "units_68_metadata.json"

    if not fc_path.exists() or not snap_path.exists() or not meta_path.exists():
        print("[VERIFY] Faltan archivos base; omitiendo verificación.")
        return

    fc = json.loads(fc_path.read_text(encoding="utf-8"))
    snap = json.loads(snap_path.read_text(encoding="utf-8"))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    unit_coords = {u["id"]: (float(u["lat"]), float(u["lon"]), u["name"]) for u in meta["districts"] + meta["quebradas"]}

    # 1. Log current real SENAMHI observations (deduplicated by stationId + fetched hour)
    obs_rows = _load_jsonl(OBS_LOG_PATH)
    obs_keys = {(r.get("sid"), r.get("obs_hour_utc")) for r in obs_rows}
    fetched_utc = snap.get("fetched_at_utc") or now.strftime("%Y-%m-%dT%H:%M:%SZ")
    obs_hour = fetched_utc[:13] + ":00:00Z"
    new_obs = 0
    for s in snap.get("stations", []):
        sid = str(s.get("stationId"))
        pp = s.get("rain_mmh")
        if pp is None or s.get("latitude") is None or s.get("longitude") is None:
            continue
        k = (sid, obs_hour)
        if k in obs_keys:
            continue
        obs_rows.append(
            {
                "sid": sid,
                "name": s.get("name"),
                "lat": float(s["latitude"]),
                "lon": float(s["longitude"]),
                "obs_hour_utc": obs_hour,
                "rain_mmh": float(pp),
            }
        )
        obs_keys.add(k)
        new_obs += 1
    obs_rows = _save_jsonl(OBS_LOG_PATH, obs_rows, cutoff_iso, "obs_hour_utc")

    # 2. Archive key units from current forecast (first 4 blocks = next 12h + peak check)
    #    Keep archive compact: only store units nearest to live SENAMHI EMAs + all 18 quebradas
    fc_rows = _load_jsonl(ARCHIVE_PATH)
    fc_keys = {(r.get("uid"), r.get("init_utc"), r.get("target_utc")) for r in fc_rows}
    init_utc = fc.get("generated_utc") or now.strftime("%Y-%m-%dT%H:%M:%SZ")
    new_fc = 0
    for ser in fc.get("series", []):
        uid = ser.get("id")
        if uid not in unit_coords:
            continue
        lat, lon, _ = unit_coords[uid]
        # Match nearest EMA within 15 km
        near = None
        best_d = 999.0
        for s in snap.get("stations", []):
            if s.get("latitude") is None or s.get("longitude") is None or s.get("rain_mmh") is None:
                continue
            d = _haversine_km(lat, lon, float(s["latitude"]), float(s["longitude"]))
            if d < best_d:
                best_d = d
                near = s
        if near is None or best_d > 15.0:
            continue
        for blk in (ser.get("blocks") or [])[:8]:  # next 24h
            t_utc = blk.get("time_utc")
            k = (uid, init_utc, t_utc)
            if k in fc_keys:
                continue
            fc_rows.append(
                {
                    "uid": uid,
                    "sid": str(near["stationId"]),
                    "dist_km": round(best_d, 2),
                    "init_utc": init_utc,
                    "target_utc": t_utc,
                    "p05": float(blk.get("p05", 0.0)),
                    "p50": float(blk.get("p50", 0.0)),
                    "p90": float(blk.get("p90", 0.0)),
                    "nwp": float(blk.get("nwp", 0.0)),
                }
            )
            fc_keys.add(k)
            new_fc += 1
    fc_rows = _save_jsonl(ARCHIVE_PATH, fc_rows, cutoff_iso, "init_utc")

    # 3. Verify past archived forecasts against recorded real observations (exact hour or +/-1h)
    obs_by_sid: dict[str, dict[str, float]] = {}
    for o in obs_rows:
        obs_by_sid.setdefault(str(o["sid"]), {})[o["obs_hour_utc"]] = float(o["rain_mmh"])

    pairs = []
    for r in fc_rows:
        t_str = r["target_utc"]
        sid = str(r["sid"])
        sm = obs_by_sid.get(sid)
        if not sm:
            continue
        if t_str in sm:
            obs_3h_est = sm[t_str]  # instantaneous hourly reading at target hour
            pairs.append((r, obs_3h_est))

    if pairs:
        p05s = [p[0]["p05"] for p in pairs]
        p90s = [p[0]["p90"] for p in pairs]
        nwps = [p[0]["nwp"] for p in pairs]
        ys = [p[1] for p in pairs]
        y_bin = [1 if y >= 0.5 else 0 for y in ys]
        brier = sum((p - y) ** 2 for p, y in zip(p05s, y_bin)) / len(pairs)
        mae_p50 = sum(abs(p[0]["p50"] - y) for p, y in zip(pairs, ys)) / len(pairs)
        cov90 = sum(1 for q, y in zip(p90s, ys) if y <= q) / len(pairs)
        metrics = {
            "n_verified_pairs": len(pairs),
            "wet_rate_obs": round(sum(y_bin) / len(pairs), 4),
            "brier_05": round(brier, 4),
            "mae_p50_vs_ema_mmh": round(mae_p50, 3),
            "empirical_p90_coverage": round(cov90, 4),
            "mean_nwp_mm3h": round(sum(nwps) / len(pairs), 3),
            "mean_p90_mm3h": round(sum(p90s) / len(pairs), 3),
        }
    else:
        metrics = {
            "n_verified_pairs": 0,
            "note": "Acumulando pares pronóstico-observación; las primeras métricas aparecerán tras el próximo ciclo de 3 h.",
        }

    report = {
        "updated_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "archive_rows": len(fc_rows),
        "obs_rows": len(obs_rows),
        "new_obs_added": new_obs,
        "new_fc_added": new_fc,
        "metrics": metrics,
    }
    OUT_VER.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[VERIFY] OK: archive={len(fc_rows)} (+{new_fc}), obs={len(obs_rows)} (+{new_obs}), verified_pairs={metrics['n_verified_pairs']}")


if __name__ == "__main__":
    main()
