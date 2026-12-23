"""Conector en vivo para GOES-19 (GOES-East) ABI-L2-CMIPF Banda 13 (IR limpia, ~2 km).

Usa el bucket público de AWS S3 ``noaa-goes19`` (gratuito, sin credenciales).
Descarga únicamente el escaneo más reciente de la Banda 13 (C13, 10.3 µm),
recorta la ventana de Lima Metropolitana, Callao y cuencas Chillón/Rímac/Lurín
mediante la proyección fija geostacionaria ABI (PUG Vol. 5), calcula la
temperatura de brillo mínima/media (Tb, en K y °C) alrededor de cada una de las
18 quebradas y distritos clave, y borra el .nc temporal si se solicita para
mantener el disco ligero.

Salida: ``outputs/goes19_live_lima.json``.
"""

from __future__ import annotations

import json
import math
import os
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

# Bounding box covering Lima Metropolitana, Callao & upper Chillón/Rímac/Lurín basins
BBOX = {"min_lat": -12.60, "max_lat": -11.20, "min_lon": -77.35, "max_lon": -76.00}

# Convective cloud-top thresholds (GOES Band 13, 10.3 um)
TB_CLOUD_K = 265.0        # Nubosidad media/alta (-8 °C)
TB_CONV_MOD_K = 245.0     # Convección moderada (-28 °C)
TB_CONV_DEEP_K = 225.0    # Convección profunda / posible tormenta (-48 °C)


def _find_latest_c13_key(lookback_hours: int = 4) -> str:
    now = datetime.now(timezone.utc)
    candidates: list[str] = []
    for dh in range(lookback_hours + 1):
        t = now - timedelta(hours=dh)
        prefix = f"{PRODUCT}/{t.year}/{t.timetuple().tm_yday:03d}/{t.hour:02d}/OR_{PRODUCT}-{CHANNEL_TOKEN}"
        url = f"{S3_BASE}/?list-type=2&prefix={prefix}&max-keys=50"
        r = requests.get(url, timeout=20)
        r.raise_for_status()
        root = ET.fromstring(r.text)
        ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
        keys = [el.text for el in root.findall(".//s3:Contents/s3:Key", ns) if el.text]
        candidates.extend(keys)
        if candidates:
            # Since we walk backwards from current hour, first non-empty hour has latest scan
            break
    if not candidates:
        raise RuntimeError(f"No se encontraron escaneos {PRODUCT}-{CHANNEL_TOKEN} en las últimas {lookback_hours} h.")
    return sorted(candidates)[-1]


def _latlon_to_abi_xy(
    lat_deg: np.ndarray | float,
    lon_deg: np.ndarray | float,
    H: float,
    r_eq: float,
    r_pol: float,
    lon0_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Proyección ABI fija (GOES-R PUG Vol. 5, ec. 5.1.2.8.1)."""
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
    """Proyección inversa ABI fija (GOES-R PUG Vol. 5): (x, y) rad -> (lat, lon) deg."""
    xx, yy = np.meshgrid(x, y)
    sin_x = np.sin(xx)
    cos_x = np.cos(xx)
    sin_y = np.sin(yy)
    cos_y = np.cos(yy)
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


def fetch_goes19_live_lima(keep_nc: bool = False) -> dict[str, Any]:
    key = _find_latest_c13_key()
    url = f"{S3_BASE}/{key}"
    print(f"[GOES-19] Descargando {key} ...")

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
        print(f"[GOES-19] Descargado {size_mb:.1f} MB")

        with nc.Dataset(tmp_path, "r") as ds:
            proj_var = ds.variables["goes_imager_projection"]
            H = float(proj_var.perspective_point_height)
            r_eq = float(proj_var.semi_major_axis)
            r_pol = float(proj_var.semi_minor_axis)
            lon0 = float(proj_var.longitude_of_projection_origin)

            x_all = np.asarray(ds.variables["x"][:], dtype=np.float64)
            y_all = np.asarray(ds.variables["y"][:], dtype=np.float64)

            # Slice bounding box in ABI scan radians
            corners_lat = np.array([BBOX["min_lat"], BBOX["min_lat"], BBOX["max_lat"], BBOX["max_lat"]])
            corners_lon = np.array([BBOX["min_lon"], BBOX["max_lon"], BBOX["min_lon"], BBOX["max_lon"]])
            cx, cy = _latlon_to_abi_xy(corners_lat, corners_lon, H, r_eq, r_pol, lon0)

            ix = np.where((x_all >= cx.min()) & (x_all <= cx.max()))[0]
            iy = np.where((y_all >= cy.min()) & (y_all <= cy.max()))[0]
            if len(ix) == 0 or len(iy) == 0:
                raise RuntimeError("La ventana de Lima quedó fuera del dominio del escaneo GOES-19.")
            ix0, ix1 = int(ix[0]), int(ix[-1]) + 1
            iy0, iy1 = int(iy[0]), int(iy[-1]) + 1

            cmi = np.asarray(ds.variables["CMI"][iy0:iy1, ix0:ix1], dtype=np.float32)
            # Replace masked/fill values with NaN
            cmi = np.where((cmi < 150.0) | (cmi > 350.0), np.nan, cmi)
            x_sub = x_all[ix0:ix1]
            y_sub = y_all[iy0:iy1]
            time_start = str(getattr(ds, "time_coverage_start", ""))
            time_end = str(getattr(ds, "time_coverage_end", ""))

        # Load 18 quebradas + key Lima points from units_68_metadata.json
        meta = json.loads((ROOT / "data" / "geo" / "units_68_metadata.json").read_text(encoding="utf-8"))
        units_out: list[dict[str, Any]] = []
        for u in meta["quebradas"]:
            ux, uy = _latlon_to_abi_xy(float(u["lat"]), float(u["lon"]), H, r_eq, r_pol, lon0)
            px = int(np.argmin(np.abs(x_sub - ux)))
            py = int(np.argmin(np.abs(y_sub - uy)))
            # 3x3 pixel window (~6x6 km) around each quebrada headwater
            patch = cmi[max(0, py - 1) : py + 2, max(0, px - 1) : px + 2]
            tb_min = float(np.nanmin(patch)) if np.isfinite(patch).any() else float("nan")
            tb_mean = float(np.nanmean(patch)) if np.isfinite(patch).any() else float("nan")
            units_out.append(
                {
                    "id": u["id"],
                    "name": u["name"],
                    "lat": round(float(u["lat"]), 4),
                    "lon": round(float(u["lon"]), 4),
                    "tb_min_k": round(tb_min, 2) if math.isfinite(tb_min) else None,
                    "tb_min_c": round(tb_min - 273.15, 1) if math.isfinite(tb_min) else None,
                    "tb_mean_c": round(tb_mean - 273.15, 1) if math.isfinite(tb_mean) else None,
                    "status": _convective_status(tb_min) if math.isfinite(tb_min) else "SIN_DATO",
                }
            )

        units_out.sort(key=lambda r: r["tb_min_k"] if r["tb_min_k"] is not None else 999.0)

        # Region summary across full Lima + basins bbox
        tb_reg_min = float(np.nanmin(cmi))
        tb_reg_mean = float(np.nanmean(cmi))
        frac_cloud = float(np.mean(cmi <= TB_CLOUD_K))
        frac_conv = float(np.mean(cmi <= TB_CONV_MOD_K))
        frac_deep = float(np.mean(cmi <= TB_CONV_DEEP_K))

        result = {
            "source": "NOAA GOES-19 (GOES-East) ABI-L2-CMIPF Banda 13 (10.3 um, ~2 km)",
            "s3_key": key,
            "scan_start_utc": time_start,
            "scan_end_utc": time_end,
            "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "bbox": BBOX,
            "grid_shape": [int(cmi.shape[0]), int(cmi.shape[1])],
            "file_size_mb": round(size_mb, 2),
            "region_stats": {
                "tb_min_k": round(tb_reg_min, 2),
                "tb_min_c": round(tb_reg_min - 273.15, 1),
                "tb_mean_c": round(tb_reg_mean - 273.15, 1),
                "pct_cloud_high_lt_265K": round(frac_cloud * 100.0, 2),
                "pct_convective_mod_lt_245K": round(frac_conv * 100.0, 2),
                "pct_convective_deep_lt_225K": round(frac_deep * 100.0, 2),
                "overall_status": _convective_status(tb_reg_min),
            },
            "quebradas_18": units_out,
        }
        out_path = ROOT / "outputs" / "goes19_live_lima.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

        # Export compact ~2km grid [lon, lat, tb_c] for H3 aggregation & map overlay
        lat_g, lon_g = _abi_xy_to_latlon(x_sub, y_sub, H, r_eq, r_pol, lon0)
        pts = []
        for iy_i in range(cmi.shape[0]):
            for ix_i in range(cmi.shape[1]):
                val = float(cmi[iy_i, ix_i])
                if math.isfinite(val):
                    pts.append([round(float(lon_g[iy_i, ix_i]), 3), round(float(lat_g[iy_i, ix_i]), 3), round(val - 273.15, 1)])
        grid_out = {
            "scan_start_utc": time_start,
            "grid_shape": [int(cmi.shape[0]), int(cmi.shape[1])],
            "bbox": BBOX,
            "points_count": len(pts),
            "points": pts,  # [lon, lat, tb_c]
        }
        (ROOT / "outputs" / "goes19_grid_lima.json").write_text(json.dumps(grid_out), encoding="utf-8")
        return result
    finally:
        if tmp_path is not None and not keep_nc and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    res = fetch_goes19_live_lima()
    st = res["region_stats"]
    print(f"OK: GOES-19 {res['scan_start_utc']} | grilla={res['grid_shape']} | {res['overall_status'] if 'overall_status' in res else st['overall_status']}")
    print(f"  Lima+cuencas: Tb_min={st['tb_min_c']} °C ({st['tb_min_k']} K) | Tb_media={st['tb_mean_c']} °C | >265K nub.alta={st['pct_cloud_high_lt_265K']}% | <245K conv={st['pct_convective_mod_lt_245K']}% | <225K prof={st['pct_convective_deep_lt_225K']}%")
    print("  Top 6 quebradas con topes más fríos:")
    for q in res["quebradas_18"][:6]:
        print(f"    {q['id']} | {q['name'][:36]:36s} | Tb_min={q['tb_min_c']:6.1f} °C | {q['status']}")
