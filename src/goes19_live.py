"""Conector en vivo multibanda para GOES-19 (GOES-East) ABI-L2-CMIPF (~2 km, cada 10 min).

Descarga de AWS S3 ``noaa-goes19`` (sin API key ni cuota):
- **Banda 13 (`M6C13`, 10.3 µm, IR limpia):** secuencia de 10 min (`t`, `t-10m`, `t-30m`)
  para calcular `Tb13`, `ΔTb/10m`, `ΔTb/30m` y el **vector de movimiento nuboso**
  por correlación cruzada de fase (FFT en NumPy).
- **Banda 09 (`M6C09`, 6.9 µm, vapor de agua troposfera media):** humedad/transporte en
  niveles medios (`Tb09`) y diagnóstico físico **`WV - IR = Tb09 - Tb13`** (columna
  húmeda profunda / overshoot convectivo).

Salidas retrocompatibles:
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
CHANNEL_IR = "M6C13"
CHANNEL_WV = "M6C09"

BBOX = {"min_lat": -12.60, "max_lat": -11.20, "min_lon": -77.35, "max_lon": -76.00}

TB_CLOUD_K = 265.0
TB_CONV_MOD_K = 245.0
TB_CONV_DEEP_K = 225.0
WV_IR_DEEP_MOIST_C = -10.0  # Tb09 - Tb13 >= -10 °C indica columna muy húmeda/profunda
KM_PER_PX_LAT = 2.0  # Resolución nominal ABI ~2 km cerca del ecuador/Lima


def _find_recent_channel_keys(channel_token: str = CHANNEL_IR, lookback_hours: int = 4, min_keys: int = 6) -> list[str]:
    now = datetime.now(timezone.utc)
    all_keys: list[str] = []
    for dh in range(lookback_hours + 1):
        t = now - timedelta(hours=dh)
        prefix = f"{PRODUCT}/{t.year}/{t.timetuple().tm_yday:03d}/{t.hour:02d}/OR_{PRODUCT}-{channel_token}"
        url = f"{S3_BASE}/?list-type=2&prefix={prefix}&max-keys=50"
        r = requests.get(url, timeout=20)
        r.raise_for_status()
        root = ET.fromstring(r.text)
        ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
        all_keys.extend(el.text for el in root.findall(".//s3:Contents/s3:Key", ns) if el.text)
        if len(set(all_keys)) >= min_keys:
            break
    uniq = sorted(set(all_keys))
    if not uniq:
        raise RuntimeError(f"No se encontraron escaneos {PRODUCT}-{channel_token} en las últimas {lookback_hours} h.")
    return uniq


def _scan_stamp_from_key(key: str) -> str:
    """Extrae el token ``sYYYYJJJHHMM`` de la clave S3 para emparejar bandas C13/C09."""
    idx = key.find("_s")
    if idx == -1:
        return ""
    return key[idx + 2 : idx + 13]


def _find_recent_c13_keys(lookback_hours: int = 4) -> tuple[str, str | None]:
    uniq = _find_recent_channel_keys(CHANNEL_IR, lookback_hours=lookback_hours)
    latest = uniq[-1]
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


def estimate_cloud_motion_fft(
    prev_field: np.ndarray,
    curr_field: np.ndarray,
    dt_minutes: float = 30.0,
    km_per_px: float = KM_PER_PX_LAT,
    max_shift_px: int = 18,
) -> dict[str, Any]:
    """Estima desplazamiento medio nuboso por correlación cruzada de fase (FFT).

    Usa el campo de frialdad de tope nuboso (``290 - Tb`` acotado a ``>=0``) para
    seguir nubes medias/altas sin dependencias pesadas (OpenCV).
    """
    if prev_field.shape != curr_field.shape or dt_minutes <= 0:
        return {"dx_km": 0.0, "dy_km": 0.0, "speed_kmh": 0.0, "bearing_deg": None, "window_min": dt_minutes, "valid": False}

    # Invertir Tb para que las nubes frías tengan valores altos positivos
    p = np.nan_to_num(290.0 - prev_field, nan=0.0)
    c = np.nan_to_num(290.0 - curr_field, nan=0.0)
    p = np.clip(p, 0.0, None)
    c = np.clip(c, 0.0, None)
    if float(np.std(p)) < 0.5 or float(np.std(c)) < 0.5:
        return {"dx_km": 0.0, "dy_km": 0.0, "speed_kmh": 0.0, "bearing_deg": None, "window_min": dt_minutes, "valid": False}

    p = p - float(np.mean(p))
    c = c - float(np.mean(c))
    fp = np.fft.fft2(p)
    fc = np.fft.fft2(c)
    cross = fc * np.conj(fp)
    denom = np.abs(cross) + 1e-6
    corr = np.fft.ifft2(cross / denom).real

    h, w = corr.shape
    corr_s = np.fft.fftshift(corr)
    cy, cx = h // 2, w // 2
    r = min(max_shift_px, cy - 1, cx - 1)
    win = corr_s[cy - r : cy + r + 1, cx - r : cx + r + 1]
    py, px = np.unravel_index(int(np.argmax(win)), win.shape)
    dy_px = int(py - r)  # positivo = hacia abajo (sur) en matriz ABI
    dx_px = int(px - r)  # positivo = hacia derecha (este)

    dx_km = dx_px * km_per_px
    dy_km = dy_px * km_per_px  # en latitud sur->norte invertimos al calcular rumbo
    dist_km = math.hypot(dx_km, dy_km)
    speed_kmh = dist_km * (60.0 / dt_minutes)
    # Rumbo meteorológico hacia donde se mueve (0°=N, 90°=E, 180°=S, 270°=W)
    bearing = (math.degrees(math.atan2(dx_km, -dy_km)) + 360.0) % 360.0 if dist_km > 0.1 else None
    peak_strength = float(np.max(win))
    valid = bool(peak_strength > 0.04 and speed_kmh <= 120.0)
    return {
        "dx_px": dx_px,
        "dy_px": dy_px,
        "dx_km": round(dx_km, 1),
        "dy_km": round(dy_km, 1),
        "speed_kmh": round(speed_kmh, 1),
        "bearing_deg": round(bearing, 0) if bearing is not None else None,
        "corr_peak": round(peak_strength, 3),
        "window_min": round(dt_minutes, 1),
        "valid": valid,
    }


def _advected_upstream_tb(
    cmi_ir: np.ndarray,
    py: int,
    px: int,
    motion: dict[str, Any],
    horizon_min: float = 30.0,
) -> float | None:
    """Consulta la ``Tb13`` aguas arriba según el vector de movimiento para anticipar células."""
    if not motion.get("valid") or not motion.get("window_min"):
        return None
    scale = horizon_min / float(motion["window_min"])
    up_x = int(round(px - float(motion.get("dx_px", 0)) * scale))
    up_y = int(round(py - float(motion.get("dy_px", 0)) * scale))
    h, w = cmi_ir.shape
    if up_x < 0 or up_x >= w or up_y < 0 or up_y >= h:
        return None
    patch = cmi_ir[max(0, up_y - 1) : min(h, up_y + 2), max(0, up_x - 1) : min(w, up_x + 2)]
    if not np.isfinite(patch).any():
        return None
    return round(float(np.nanmin(patch)) - 273.15, 1)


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


def _extract_unit_record(
    u: dict[str, Any],
    cmi_ir: np.ndarray,
    cmi_prev10: np.ndarray | None,
    cmi_prev30: np.ndarray | None,
    cmi_wv: np.ndarray | None,
    motion: dict[str, Any],
    x_sub: np.ndarray,
    y_sub: np.ndarray,
    info: dict[str, Any],
) -> dict[str, Any]:
    ux, uy = _latlon_to_abi_xy(float(u["lat"]), float(u["lon"]), info["H"], info["r_eq"], info["r_pol"], info["lon0"])
    px = int(np.argmin(np.abs(x_sub - ux)))
    py = int(np.argmin(np.abs(y_sub - uy)))
    patch = cmi_ir[max(0, py - 1) : py + 2, max(0, px - 1) : px + 2]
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
    if cmi_prev30 is not None and math.isfinite(tb_min):
        pp = cmi_prev30[max(0, py - 1) : py + 2, max(0, px - 1) : px + 2]
        if np.isfinite(pp).any():
            tb_prev_k = float(np.nanmin(pp))
            tb_prev_c = round(tb_prev_k - 273.15, 1)
            delta_30m = round(tb_min - tb_prev_k, 1)

    wv_tb_min_c = None
    wv_ir_diff_c = None
    deep_moist = False
    if cmi_wv is not None and cmi_wv.shape == cmi_ir.shape and math.isfinite(tb_min):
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
    up_tb_30m = _advected_upstream_tb(cmi_ir, py, px, motion, horizon_min=30.0)
    adv_incoming = bool(up_tb_30m is not None and up_tb_30m <= -25.0 and (math.isnan(tb_min) or (tb_min - 273.15) > -20.0))

    return {
        "id": u["id"],
        "name": u["name"],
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


def _parse_iso_dt(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.strptime(ts[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def fetch_goes19_live_lima() -> dict[str, Any]:
    ir_keys = _find_recent_channel_keys(CHANNEL_IR, lookback_hours=4, min_keys=6)
    latest_key = ir_keys[-1]
    prev10_key = ir_keys[-2] if len(ir_keys) >= 2 else None
    prev30_key = ir_keys[-4] if len(ir_keys) >= 4 else (ir_keys[0] if len(ir_keys) >= 3 else None)

    print(f"[GOES-19] Descargando IR C13 actual {latest_key} ...")
    cmi, x_sub, y_sub, info, size_mb = _download_and_slice(latest_key)
    dt_curr = _parse_iso_dt(info["time_start"])

    cmi_prev10 = None
    prev10_time_start = None
    if prev10_key and prev10_key != latest_key:
        try:
            print(f"[GOES-19] Descargando IR C13 -10m {prev10_key} ...")
            cmi_prev10, _, _, p10_info, _ = _download_and_slice(prev10_key)
            prev10_time_start = p10_info["time_start"]
            if cmi_prev10.shape != cmi.shape:
                cmi_prev10 = None
        except Exception as exc:
            print(f"[GOES-19] [WARN] Sin scan -10m: {exc}")

    cmi_prev30 = None
    prev30_time_start = None
    if prev30_key and prev30_key not in (latest_key, prev10_key):
        try:
            print(f"[GOES-19] Descargando IR C13 -30m {prev30_key} ...")
            cmi_prev30, _, _, p30_info, _ = _download_and_slice(prev30_key)
            prev30_time_start = p30_info["time_start"]
            if cmi_prev30.shape != cmi.shape:
                cmi_prev30 = None
        except Exception as exc:
            print(f"[GOES-19] [WARN] Sin scan -30m: {exc}")

    # Banda 09 (Vapor de agua 6.9 um) emparejada por timestamp
    cmi_wv = None
    wv_key_used = None
    wv_time_start = None
    try:
        wv_keys = _find_recent_channel_keys(CHANNEL_WV, lookback_hours=4, min_keys=6)
        stamp_ir = _scan_stamp_from_key(latest_key)
        matched = [k for k in wv_keys if _scan_stamp_from_key(k) == stamp_ir] if stamp_ir else []
        wv_key = matched[-1] if matched else wv_keys[-1]
        print(f"[GOES-19] Descargando WV C09 {wv_key} ...")
        cmi_wv, _, _, wv_info, _ = _download_and_slice(wv_key)
        wv_key_used = wv_key
        wv_time_start = wv_info["time_start"]
        if cmi_wv.shape != cmi.shape:
            print(f"[GOES-19] [WARN] Shape mismatch WV {cmi_wv.shape} vs IR {cmi.shape}")
            cmi_wv = None
    except Exception as exc:
        print(f"[GOES-19] [WARN] Sin banda WV C09: {exc}")

    # Vector de movimiento nuboso por FFT (prefiere ventana de ~30 min; fallback a ~10 min)
    motion = {"dx_km": 0.0, "dy_km": 0.0, "speed_kmh": 0.0, "bearing_deg": None, "window_min": 0.0, "valid": False}
    if cmi_prev30 is not None and dt_curr and _parse_iso_dt(prev30_time_start):
        dt_m = max(5.0, (dt_curr - _parse_iso_dt(prev30_time_start)).total_seconds() / 60.0)
        motion = estimate_cloud_motion_fft(cmi_prev30, cmi, dt_minutes=dt_m)
    elif cmi_prev10 is not None and dt_curr and _parse_iso_dt(prev10_time_start):
        dt_m = max(5.0, (dt_curr - _parse_iso_dt(prev10_time_start)).total_seconds() / 60.0)
        motion = estimate_cloud_motion_fft(cmi_prev10, cmi, dt_minutes=dt_m)

    meta = json.loads((ROOT / "data" / "geo" / "units_68_metadata.json").read_text(encoding="utf-8"))
    units_out = [
        _extract_unit_record(u, cmi, cmi_prev10, cmi_prev30, cmi_wv, motion, x_sub, y_sub, info)
        for u in meta["quebradas"]
    ]
    units_out.sort(key=lambda r: r["tb_min_k"] if r["tb_min_k"] is not None else 999.0)

    # Distritos urbanos clave para seguimiento de células costeras/aniégos (Lima Centro/Sur/Este/Norte)
    key_dist_ids = {"150131", "150115", "150113", "150143", "150114", "150137", "150118", "150107", "150110", "150125", "150106"}
    districts_key = [
        _extract_unit_record(u, cmi, cmi_prev10, cmi_prev30, cmi_wv, motion, x_sub, y_sub, info)
        for u in meta.get("districts", [])
        if str(u.get("id")) in key_dist_ids
    ]
    districts_key.sort(key=lambda r: r["tb_min_k"] if r["tb_min_k"] is not None else 999.0)

    tb_reg_min = float(np.nanmin(cmi))
    tb_reg_mean = float(np.nanmean(cmi))
    reg_delta = round(tb_reg_min - float(np.nanmin(cmi_prev30)), 1) if cmi_prev30 is not None else None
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
        "source": "NOAA GOES-19 (GOES-East) ABI-L2-CMIPF Multibanda C13 (10.3 µm) + C09 (6.9 µm, ~2 km, 10 min)",
        "cadence_min": 10,
        "s3_key": latest_key,
        "s3_key_prev10": prev10_key,
        "s3_key_prev": prev30_key,
        "scan_start_utc": info["time_start"],
        "scan_prev10_utc": prev10_time_start,
        "scan_prev_utc": prev30_time_start,
        "scan_history_10m": [s for s in (prev30_time_start, prev10_time_start, info["time_start"]) if s],
        "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bbox": BBOX,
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
        "quebradas_18": units_out,
        "districts_key": districts_key,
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
        json.dumps(
            {
                "scan_start_utc": info["time_start"],
                "grid_shape": [int(cmi.shape[0]), int(cmi.shape[1])],
                "bbox": BBOX,
                "multiband": wv_stats,
                "motion": motion,
                "points_count": len(pts),
                "points": pts,
            },
        ),
        encoding="utf-8",
    )
    return result


if __name__ == "__main__":
    res = fetch_goes19_live_lima()
    st = res["region_stats"]
    print(f"OK: GOES-19 {res['scan_start_utc']} | {st['overall_status']} | Tb_min={st['tb_min_c']} °C (Δ30m={st['delta_tb_30m']} °C) | enfriamiento_rapido={st['n_rapid_cooling_quebradas']} quebradas")
    for q in res["quebradas_18"][:5]:
        print(f"  {q['id']} | {q['name'][:34]:34s} | Tb={q['tb_min_c']} °C | Δ30m={q['delta_tb_30m']} °C | cool={q['rapid_cooling']}")
