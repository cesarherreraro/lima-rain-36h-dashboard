"""Conector en vivo para GOES-19 (GOES-East) ABI-L2-CMIPF Banda 13 (~2 km) sobre Piura.

Reutiliza las funciones matemáticas y de lectura S3 de ``goes19_live.py`` usando el
bounding box de Piura (``[-6.50, -3.95, -81.45, -79.10]``) y las 16 cuencas/quebradas
de ``data/geo/piura_units_metadata.json``.

Salidas (estrictamente aisladas de Lima):
- ``outputs/goes19_live_piura.json``
- ``outputs/goes19_grid_piura.json``
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import netCDF4 as nc
import numpy as np
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from goes19_live import (
    CHANNEL_IR,
    CHANNEL_WV,
    S3_BASE,
    TB_CLOUD_K,
    TB_CONV_DEEP_K,
    TB_CONV_MOD_K,
    WV_IR_DEEP_MOIST_C,
    _abi_xy_to_latlon,
    _advected_upstream_tb,
    _convective_status,
    _find_recent_channel_keys,
    _latlon_to_abi_xy,
    _parse_iso_dt,
    _scan_stamp_from_key,
    estimate_cloud_motion_fft,
)

PIURA_BBOX = {
    "min_lat": -6.50,
    "max_lat": -3.95,
    "min_lon": -81.45,
    "max_lon": -79.10,
}

META_PATH = ROOT / "data" / "geo" / "piura_units_metadata.json"
OUT_LIVE = ROOT / "outputs" / "goes19_live_piura.json"
OUT_GRID = ROOT / "outputs" / "goes19_grid_piura.json"


def _download_and_slice_bbox(
    key: str, bbox: dict[str, float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any], float]:
    url = f"{S3_BASE}/{key}"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".nc", delete=False) as tf:
            tmp_path = Path(tf.name)
            with requests.get(url, stream=True, timeout=60) as r:
                r.raise_for_status()
                for chunk in r.iter_content(chunk_size=1024 * 512):
                    if chunk:
                        tf.write(chunk)
        size_mb = tmp_path.stat().st_size / (1024 * 1024)
        with nc.Dataset(tmp_path, "r") as ds:
            pv = ds.variables["goes_imager_projection"]
            info = {
                "H": float(pv.perspective_point_height),
                "r_eq": float(pv.semi_major_axis),
                "r_pol": float(pv.semi_minor_axis),
                "lon0": float(pv.longitude_of_projection_origin),
                "time_start": str(getattr(ds, "time_coverage_start", "")),
                "time_end": str(getattr(ds, "time_coverage_end", "")),
            }
            x_all = np.asarray(ds.variables["x"][:], dtype=np.float64)
            y_all = np.asarray(ds.variables["y"][:], dtype=np.float64)
            cx, cy = _latlon_to_abi_xy(
                np.array([bbox["min_lat"], bbox["min_lat"], bbox["max_lat"], bbox["max_lat"]]),
                np.array([bbox["min_lon"], bbox["max_lon"], bbox["min_lon"], bbox["max_lon"]]),
                info["H"],
                info["r_eq"],
                info["r_pol"],
                info["lon0"],
            )
            ix = np.where((x_all >= cx.min()) & (x_all <= cx.max()))[0]
            iy = np.where((y_all >= cy.min()) & (y_all <= cy.max()))[0]
            ix0, ix1 = int(ix[0]), int(ix[-1]) + 1
            iy0, iy1 = int(iy[0]), int(iy[-1]) + 1
            cmi = np.asarray(ds.variables["CMI"][iy0:iy1, ix0:ix1], dtype=np.float32)
            cmi = np.where((cmi < 150.0) | (cmi > 350.0), np.nan, cmi)
            return cmi, x_all[ix0:ix1], y_all[iy0:iy1], info, size_mb
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def fetch_goes19_live_piura() -> dict[str, Any]:
    ir_keys = _find_recent_channel_keys(CHANNEL_IR, lookback_hours=4, min_keys=6)
    latest_key = ir_keys[-1]
    prev10_key = ir_keys[-2] if len(ir_keys) >= 2 else None
    prev30_key = ir_keys[-4] if len(ir_keys) >= 4 else (ir_keys[0] if len(ir_keys) >= 3 else None)

    print(f"[GOES-19 Piura] Descargando IR C13 actual {latest_key} ...")
    cmi, x_sub, y_sub, info, size_mb = _download_and_slice_bbox(latest_key, PIURA_BBOX)
    dt_curr = _parse_iso_dt(info["time_start"])

    cmi_prev10 = None
    prev10_time_start = None
    if prev10_key and prev10_key != latest_key:
        try:
            print(f"[GOES-19 Piura] Descargando IR C13 -10m {prev10_key} ...")
            cmi_prev10, _, _, p10_info, _ = _download_and_slice_bbox(prev10_key, PIURA_BBOX)
            prev10_time_start = p10_info["time_start"]
            if cmi_prev10.shape != cmi.shape:
                cmi_prev10 = None
        except Exception as exc:
            print(f"[GOES-19 Piura] [WARN] Sin scan -10m: {exc}")

    cmi_prev = None
    prev_time_start = None
    if prev30_key and prev30_key not in (latest_key, prev10_key):
        try:
            print(f"[GOES-19 Piura] Descargando IR C13 -30m {prev30_key} ...")
            cmi_prev, _, _, pinfo, _ = _download_and_slice_bbox(prev30_key, PIURA_BBOX)
            prev_time_start = pinfo["time_start"]
            if cmi_prev.shape != cmi.shape:
                cmi_prev = None
        except Exception as exc:
            print(f"[GOES-19 Piura] [WARN] Sin scan -30m: {exc}")

    cmi_wv = None
    wv_key_used = None
    wv_time_start = None
    try:
        wv_keys = _find_recent_channel_keys(CHANNEL_WV, lookback_hours=4, min_keys=6)
        stamp_ir = _scan_stamp_from_key(latest_key)
        matched = [k for k in wv_keys if _scan_stamp_from_key(k) == stamp_ir] if stamp_ir else []
        wv_key = matched[-1] if matched else wv_keys[-1]
        print(f"[GOES-19 Piura] Descargando WV C09 {wv_key} ...")
        cmi_wv, _, _, wv_info, _ = _download_and_slice_bbox(wv_key, PIURA_BBOX)
        wv_key_used = wv_key
        wv_time_start = wv_info["time_start"]
        if cmi_wv.shape != cmi.shape:
            cmi_wv = None
    except Exception as exc:
        print(f"[GOES-19 Piura] [WARN] Sin banda WV C09: {exc}")

    motion = {"dx_km": 0.0, "dy_km": 0.0, "speed_kmh": 0.0, "bearing_deg": None, "window_min": 0.0, "valid": False}
    if cmi_prev is not None and dt_curr and _parse_iso_dt(prev_time_start):
        dt_m = max(5.0, (dt_curr - _parse_iso_dt(prev_time_start)).total_seconds() / 60.0)
        motion = estimate_cloud_motion_fft(cmi_prev, cmi, dt_minutes=dt_m)
    elif cmi_prev10 is not None and dt_curr and _parse_iso_dt(prev10_time_start):
        dt_m = max(5.0, (dt_curr - _parse_iso_dt(prev10_time_start)).total_seconds() / 60.0)
        motion = estimate_cloud_motion_fft(cmi_prev10, cmi, dt_minutes=dt_m)

    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    units_out: list[dict[str, Any]] = []
    for u in meta["quebradas"]:
        ux, uy = _latlon_to_abi_xy(
            float(u["lat"]), float(u["lon"]), info["H"], info["r_eq"], info["r_pol"], info["lon0"]
        )
        px = int(np.argmin(np.abs(x_sub - ux)))
        py = int(np.argmin(np.abs(y_sub - uy)))
        patch = cmi[max(0, py - 1) : py + 2, max(0, px - 1) : px + 2]
        tb_min = float(np.nanmin(patch)) if np.isfinite(patch).any() else float("nan")
        tb_mean = float(np.nanmean(patch)) if np.isfinite(patch).any() else float("nan")

        tb_prev10_c = None
        delta_10m = None
        if cmi_prev10 is not None and math.isfinite(tb_min):
            p10 = cmi_prev10[max(0, py - 1) : py + 2, max(0, px - 1) : px + 2]
            if np.isfinite(p10).any():
                tb_p10_k = float(np.nanmin(p10))
                tb_prev10_c = round(tb_p10_k - 273.15, 1)
                delta_10m = round(tb_min - tb_p10_k, 1)

        tb_prev_c = None
        delta_30m = None
        if cmi_prev is not None and math.isfinite(tb_min):
            pp = cmi_prev[max(0, py - 1) : py + 2, max(0, px - 1) : px + 2]
            if np.isfinite(pp).any():
                tb_prev_k = float(np.nanmin(pp))
                tb_prev_c = round(tb_prev_k - 273.15, 1)
                delta_30m = round(tb_min - tb_prev_k, 1)

        wv_tb_min_c = None
        wv_ir_diff_c = None
        deep_moist = False
        if cmi_wv is not None and cmi_wv.shape == cmi.shape and math.isfinite(tb_min):
            pw = cmi_wv[max(0, py - 1) : py + 2, max(0, px - 1) : px + 2]
            if np.isfinite(pw).any():
                wv_k = float(np.nanmin(pw))
                wv_tb_min_c = round(wv_k - 273.15, 1)
                wv_ir_diff_c = round(wv_k - tb_min, 1)
                deep_moist = bool(wv_ir_diff_c >= WV_IR_DEEP_MOIST_C and (tb_min - 273.15) <= -15.0)

        rapid_cool = bool(
            math.isfinite(tb_min)
            and (
                ((tb_min - 273.15) <= -20.0 and delta_30m is not None and delta_30m <= -4.0)
                or ((tb_min - 273.15) <= -18.0 and delta_10m is not None and delta_10m <= -1.8)
            )
        )
        up_tb_30m = _advected_upstream_tb(cmi, py, px, motion, horizon_min=30.0)
        adv_incoming = bool(up_tb_30m is not None and up_tb_30m <= -25.0 and (math.isnan(tb_min) or (tb_min - 273.15) > -20.0))

        units_out.append(
            {
                "id": u["id"],
                "name": u["name"],
                "basin": u.get("basin"),
                "lat": round(float(u["lat"]), 4),
                "lon": round(float(u["lon"]), 4),
                "tb_min_k": round(tb_min, 2) if math.isfinite(tb_min) else None,
                "tb_min_c": round(tb_min - 273.15, 1) if math.isfinite(tb_min) else None,
                "tb_mean_c": round(tb_mean - 273.15, 1) if math.isfinite(tb_mean) else None,
                "tb_prev10_c": tb_prev10_c,
                "delta_tb_10m": delta_10m,
                "tb_prev_c": tb_prev_c,
                "delta_tb_30m": delta_30m,
                "wv_tb_min_c": wv_tb_min_c,
                "wv_ir_diff_c": wv_ir_diff_c,
                "deep_moist_column": deep_moist,
                "upstream_tb_30m_c": up_tb_30m,
                "advected_conv_incoming": adv_incoming,
                "rapid_cooling": rapid_cool,
                "status": _convective_status(tb_min) if math.isfinite(tb_min) else "SIN_DATO",
            }
        )

    units_out.sort(key=lambda r: r["tb_min_k"] if r["tb_min_k"] is not None else 999.0)

    tb_reg_min = float(np.nanmin(cmi))
    tb_reg_mean = float(np.nanmean(cmi))
    reg_delta = round(tb_reg_min - float(np.nanmin(cmi_prev)), 1) if cmi_prev is not None else None
    reg_delta_10m = round(tb_reg_min - float(np.nanmin(cmi_prev10)), 1) if cmi_prev10 is not None else None

    wv_stats: dict[str, Any] = {"available": False}
    if cmi_wv is not None:
        wv_min = float(np.nanmin(cmi_wv))
        wv_mean = float(np.nanmean(cmi_wv))
        diff = cmi_wv - cmi
        valid_mask = np.isfinite(diff)
        deep_moist_pct = (
            float(np.mean((diff[valid_mask] >= WV_IR_DEEP_MOIST_C) & ((cmi[valid_mask] - 273.15) <= -15.0))) * 100.0
            if np.any(valid_mask)
            else 0.0
        )
        wv_stats = {
            "available": True,
            "s3_key": wv_key_used,
            "scan_start_utc": wv_time_start,
            "wv_tb_min_c": round(wv_min - 273.15, 1),
            "wv_tb_mean_c": round(wv_mean - 273.15, 1),
            "wv_ir_diff_max_c": round(float(np.nanmax(diff)), 1) if np.any(valid_mask) else None,
            "pct_deep_moist_column": round(deep_moist_pct, 2),
        }

    result = {
        "region": "piura",
        "source": "NOAA GOES-19 (GOES-East) ABI-L2-CMIPF Multibanda C13 (10.3 µm) + C09 (6.9 µm, ~2 km, 10 min)",
        "cadence_min": 10,
        "s3_key": latest_key,
        "s3_key_prev10": prev10_key,
        "s3_key_prev": prev30_key,
        "scan_start_utc": info["time_start"],
        "scan_prev10_utc": prev10_time_start,
        "scan_prev_utc": prev_time_start,
        "scan_history_10m": [s for s in (prev_time_start, prev10_time_start, info["time_start"]) if s],
        "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bbox": PIURA_BBOX,
        "grid_shape": [int(cmi.shape[0]), int(cmi.shape[1])],
        "file_size_mb": round(size_mb, 2),
        "multiband": wv_stats,
        "motion": motion,
        "region_stats": {
            "tb_min_k": round(tb_reg_min, 2),
            "tb_min_c": round(tb_reg_min - 273.15, 1),
            "tb_mean_c": round(tb_reg_mean - 273.15, 1),
            "delta_tb_10m": reg_delta_10m,
            "delta_tb_30m": reg_delta,
            "pct_cloud_high_lt_265K": round(float(np.mean(cmi <= TB_CLOUD_K)) * 100.0, 2),
            "pct_convective_mod_lt_245K": round(float(np.mean(cmi <= TB_CONV_MOD_K)) * 100.0, 2),
            "pct_convective_deep_lt_225K": round(float(np.mean(cmi <= TB_CONV_DEEP_K)) * 100.0, 2),
            "n_rapid_cooling_quebradas": sum(1 for q in units_out if q["rapid_cooling"]),
            "n_deep_moist_quebradas": sum(1 for q in units_out if q["deep_moist_column"]),
            "n_advected_incoming_quebradas": sum(1 for q in units_out if q["advected_conv_incoming"]),
            "overall_status": _convective_status(tb_reg_min),
        },
        "quebradas": units_out,
    }
    OUT_LIVE.parent.mkdir(parents=True, exist_ok=True)
    OUT_LIVE.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    lat_g, lon_g = _abi_xy_to_latlon(x_sub, y_sub, info["H"], info["r_eq"], info["r_pol"], info["lon0"])
    pts = []
    for iy_i in range(cmi.shape[0]):
        for ix_i in range(cmi.shape[1]):
            val = float(cmi[iy_i, ix_i])
            if math.isfinite(val):
                pts.append([round(float(lon_g[iy_i, ix_i]), 3), round(float(lat_g[iy_i, ix_i]), 3), round(val - 273.15, 1)])
    OUT_GRID.write_text(
        json.dumps(
            {
                "region": "piura",
                "scan_start_utc": info["time_start"],
                "grid_shape": [int(cmi.shape[0]), int(cmi.shape[1])],
                "bbox": PIURA_BBOX,
                "multiband": wv_stats,
                "motion": motion,
                "points_count": len(pts),
                "points": pts,
            },
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )
    return result


if __name__ == "__main__":
    res = fetch_goes19_live_piura()
    st = res["region_stats"]
    print(
        f"OK: GOES-19 Piura {res['scan_start_utc']} | {st['overall_status']} | "
        f"Tb_min={st['tb_min_c']} °C (Δ10m={st['delta_tb_10m']} °C, Δ30m={st['delta_tb_30m']} °C) | "
        f"WV_min={res['multiband'].get('wv_tb_min_c')} °C | deep_moist={st['n_deep_moist_quebradas']} | "
        f"motion={res['motion'].get('speed_kmh')} km/h | grid={res['grid_shape']}"
    )
    for q in res["quebradas"][:5]:
        print(
            f"  {q['id']} | {q['name'][:34]:34s} | Tb={q['tb_min_c']} °C | "
            f"Δ30m={q['delta_tb_30m']} °C | WV-IR={q['wv_ir_diff_c']} | cool={q['rapid_cooling']}"
        )
