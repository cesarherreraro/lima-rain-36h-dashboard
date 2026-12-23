"""Conector en vivo para GOES-19 (GOES-East) ABI-L2-CMIPF Banda 13 (IR limpia, ~2 km).

Descarga los dos escaneos necesarios de AWS S3 ``noaa-goes19`` (último y ~30 min antes)
para calcular temperatura de brillo mínima/media (``Tb``) Y la tendencia de enfriamiento
``delta_tb_30m = Tb_ahora - Tb_hace_30m`` (señal física de convección en crecimiento rápido
para *nowcasting* 0–6 h sobre las 18 quebradas de Lima).

Salidas:
- ``outputs/goes19_live_lima.json``
- ``outputs/goes19_grid_lima.json``
"""

from __future__ import annotations

import json
import math
import tempfile
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import netCDF4 as nc
import numpy as np
import requests

ROOT = Path(__file__).resolve().parent.parent
S3_BASE = "https://noaa-goes19.s3.amazonaws.com"
PRODUCT = "ABI-L2-CMIPF"
CHANNEL_TOKEN = "M6C13"

BBOX = {"min_lat": -12.60, "max_lat": -11.20, "min_lon": -77.35, "max_lon": -76.00}

TB_CLOUD_K = 265.0
TB_CONV_MOD_K = 245.0
TB_CONV_DEEP_K = 225.0


def _find_recent_c13_keys(lookback_hours: int = 4) -> tuple[str, str | None]:
    now = datetime.now(timezone.utc)
    all_keys: list[str] = []
    for dh in range(lookback_hours + 1):
        t = now - timedelta(hours=dh)
        prefix = f"{PRODUCT}/{t.year}/{t.timetuple().tm_yday:03d}/{t.hour:02d}/OR_{PRODUCT}-{CHANNEL_TOKEN}"
        url = f"{S3_BASE}/?list-type=2&prefix={prefix}&max-keys=50"
        r = requests.get(url, timeout=20)
        r.raise_for_status()
        root = ET.fromstring(r.text)
        ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
        all_keys.extend(el.text for el in root.findall(".//s3:Contents/s3:Key", ns) if el.text)
        if len(set(all_keys)) >= 6:
            break
    uniq = sorted(set(all_keys))
    if not uniq:
        raise RuntimeError(f"No se encontraron escaneos {PRODUCT}-{CHANNEL_TOKEN} en las últimas {lookback_hours} h.")
    latest = uniq[-1]
    # ~3 scans back ≈ 30 min earlier (each ABI full-disk scan is 10 min)
    prev = uniq[-4] if len(uniq) >= 4 else (uniq[0] if len(uniq) >= 2 else None)
    return latest, prev


def _latlon_to_abi_xy(
    lat_deg: np.ndarray | float,
    lon_deg: np.ndarray | float,
    H: float,
    r_eq: float,
    r_pol: float,
    lon0_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    lat = np.deg2rad(lat_deg)
    lon = np.deg2rad(lon_deg)
    lon0 = np.deg2rad(lon0_deg)
    e2 = (r_eq**2 - r_pol**2) / (r_eq**2)
    phi_c = np.arctan((r_pol**2 / r_eq**2) * np.tan(lat))
    r_c = r_pol / np.sqrt(1.0 - e2 * (np.cos(phi_c) ** 2))
    s_x = (H + r_eq) - r_c * np.cos(phi_c) * np.cos(lon - lon0)
    s_y = -r_c * np.cos(phi_c) * np.sin(lon - lon0)
    s_z = r_c * np.sin(phi_c)
    y = np.arctan(s_z / s_x)
    x = np.arcsin(-s_y / np.sqrt(s_x**2 + s_y**2 + s_z**2))
    return x, y


def _abi_xy_to_latlon(
    x: np.ndarray,
    y: np.ndarray,
    H: float,
    r_eq: float,
    r_pol: float,
    lon0_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    xx, yy = np.meshgrid(x, y)
    sin_x, cos_x = np.sin(xx), np.cos(xx)
    sin_y, cos_y = np.sin(yy), np.cos(yy)
    r_ratio2 = (r_eq / r_pol) ** 2
    h_tot = H + r_eq
    a = sin_x**2 + (cos_x**2) * (cos_y**2 + r_ratio2 * (sin_y**2))
    b = -2.0 * h_tot * cos_x * cos_y
    c = h_tot**2 - r_eq**2
    disc = np.maximum(b**2 - 4.0 * a * c, 0.0)
    r_s = (-b - np.sqrt(disc)) / (2.0 * a)
    s_x = r_s * cos_x * cos_y
    s_y = -r_s * sin_x
    s_z = r_s * cos_x * sin_y
    lat = np.rad2deg(np.arctan(r_ratio2 * (s_z / np.sqrt((h_tot - s_x) ** 2 + s_y**2))))
    lon = lon0_deg - np.rad2deg(np.arctan(s_y / (h_tot - s_x)))
    return lat, lon


def _convective_status(tb_min_k: float) -> str:
    if tb_min_k <= TB_CONV_DEEP_K:
        return "CONVECCION_PROFUNDA"
    if tb_min_k <= TB_CONV_MOD_K:
        return "CONVECCION_MODERADA"
    if tb_min_k <= TB_CLOUD_K:
        return "NUBOSIDAD_ALTA"
    return "DESPEJADO_O_BAJA"


def _download_and_slice(key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any], float]:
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
                np.array([BBOX["min_lat"], BBOX["min_lat"], BBOX["max_lat"], BBOX["max_lat"]]),
                np.array([BBOX["min_lon"], BBOX["max_lon"], BBOX["min_lon"], BBOX["max_lon"]]),
                info["H"], info["r_eq"], info["r_pol"], info["lon0"],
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


def fetch_goes19_live_lima() -> dict[str, Any]:
    latest_key, prev_key = _find_recent_c13_keys()
    print(f"[GOES-19] Descargando actual {latest_key} ...")
    cmi, x_sub, y_sub, info, size_mb = _download_and_slice(latest_key)

    cmi_prev = None
    prev_time_start = None
    if prev_key and prev_key != latest_key:
        try:
            print(f"[GOES-19] Descargando previo (~30m) {prev_key} ...")
            cmi_prev, _, _, pinfo, _ = _download_and_slice(prev_key)
            prev_time_start = pinfo["time_start"]
            if cmi_prev.shape != cmi.shape:
                cmi_prev = None
        except Exception as exc:
            print(f"[GOES-19] [WARN] No se pudo obtener scan previo: {exc}")

    meta = json.loads((ROOT / "data" / "geo" / "units_68_metadata.json").read_text(encoding="utf-8"))
    units_out: list[dict[str, Any]] = []
    for u in meta["quebradas"]:
        ux, uy = _latlon_to_abi_xy(float(u["lat"]), float(u["lon"]), info["H"], info["r_eq"], info["r_pol"], info["lon0"])
        px = int(np.argmin(np.abs(x_sub - ux)))
        py = int(np.argmin(np.abs(y_sub - uy)))
        patch = cmi[max(0, py - 1) : py + 2, max(0, px - 1) : px + 2]
        tb_min = float(np.nanmin(patch)) if np.isfinite(patch).any() else float("nan")
        tb_mean = float(np.nanmean(patch)) if np.isfinite(patch).any() else float("nan")

        tb_prev_c = None
        delta_30m = None
        rapid_cool = False
        if cmi_prev is not None and math.isfinite(tb_min):
            pp = cmi_prev[max(0, py - 1) : py + 2, max(0, px - 1) : px + 2]
            if np.isfinite(pp).any():
                tb_prev_k = float(np.nanmin(pp))
                tb_prev_c = round(tb_prev_k - 273.15, 1)
                delta_30m = round((tb_min - tb_prev_k), 1)
                rapid_cool = bool((tb_min - 273.15) <= -20.0 and delta_30m <= -4.0)

        units_out.append(
            {
                "id": u["id"],
                "name": u["name"],
                "lat": round(float(u["lat"]), 4),
                "lon": round(float(u["lon"]), 4),
                "tb_min_k": round(tb_min, 2) if math.isfinite(tb_min) else None,
                "tb_min_c": round(tb_min - 273.15, 1) if math.isfinite(tb_min) else None,
                "tb_mean_c": round(tb_mean - 273.15, 1) if math.isfinite(tb_mean) else None,
                "tb_prev_c": tb_prev_c,
                "delta_tb_30m": delta_30m,
                "rapid_cooling": rapid_cool,
                "status": _convective_status(tb_min) if math.isfinite(tb_min) else "SIN_DATO",
            }
        )

    units_out.sort(key=lambda r: r["tb_min_k"] if r["tb_min_k"] is not None else 999.0)

    tb_reg_min = float(np.nanmin(cmi))
    tb_reg_mean = float(np.nanmean(cmi))
    reg_delta = None
    if cmi_prev is not None:
        reg_delta = round(tb_reg_min - float(np.nanmin(cmi_prev)), 1)

    result = {
        "source": "NOAA GOES-19 (GOES-East) ABI-L2-CMIPF Banda 13 (10.3 um, ~2 km)",
        "s3_key": latest_key,
        "s3_key_prev": prev_key,
        "scan_start_utc": info["time_start"],
        "scan_prev_utc": prev_time_start,
        "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bbox": BBOX,
        "grid_shape": [int(cmi.shape[0]), int(cmi.shape[1])],
        "file_size_mb": round(size_mb, 2),
        "region_stats": {
            "tb_min_k": round(tb_reg_min, 2),
            "tb_min_c": round(tb_reg_min - 273.15, 1),
            "tb_mean_c": round(tb_reg_mean - 273.15, 1),
            "delta_tb_30m": reg_delta,
            "pct_cloud_high_lt_265K": round(float(np.mean(cmi <= TB_CLOUD_K)) * 100.0, 2),
            "pct_convective_mod_lt_245K": round(float(np.mean(cmi <= TB_CONV_MOD_K)) * 100.0, 2),
            "pct_convective_deep_lt_225K": round(float(np.mean(cmi <= TB_CONV_DEEP_K)) * 100.0, 2),
            "n_rapid_cooling_quebradas": sum(1 for q in units_out if q["rapid_cooling"]),
            "overall_status": _convective_status(tb_reg_min),
        },
        "quebradas_18": units_out,
    }
    (ROOT / "outputs" / "goes19_live_lima.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    lat_g, lon_g = _abi_xy_to_latlon(x_sub, y_sub, info["H"], info["r_eq"], info["r_pol"], info["lon0"])
    pts = []
    for iy_i in range(cmi.shape[0]):
        for ix_i in range(cmi.shape[1]):
            val = float(cmi[iy_i, ix_i])
            if math.isfinite(val):
                pts.append([round(float(lon_g[iy_i, ix_i]), 3), round(float(lat_g[iy_i, ix_i]), 3), round(val - 273.15, 1)])
    (ROOT / "outputs" / "goes19_grid_lima.json").write_text(
        json.dumps({"scan_start_utc": info["time_start"], "grid_shape": [int(cmi.shape[0]), int(cmi.shape[1])], "bbox": BBOX, "points_count": len(pts), "points": pts}),
        encoding="utf-8",
    )
    return result


if __name__ == "__main__":
    res = fetch_goes19_live_lima()
    st = res["region_stats"]
    print(f"OK: GOES-19 {res['scan_start_utc']} | {st['overall_status']} | Tb_min={st['tb_min_c']} °C (Δ30m={st['delta_tb_30m']} °C) | enfriamiento_rapido={st['n_rapid_cooling_quebradas']} quebradas")
    for q in res["quebradas_18"][:5]:
        print(f"  {q['id']} | {q['name'][:34]:34s} | Tb={q['tb_min_c']} °C | Δ30m={q['delta_tb_30m']} °C | cool={q['rapid_cooling']}")
