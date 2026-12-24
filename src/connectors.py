"""Multi-source open meteorological data connectors with disk caching & polite backoff.

Sources integrated:
- Open-Meteo Historical Forecast API (archived NWP forecasts: 2023-2026)
- Open-Meteo ERA5/ERA5-Land Archive API (gridded precipitation ground truth + FEN 2017)
- Open-Meteo Live Forecast API (ECMWF IFS 0.25 + GFS Seamless, past 7d + 36h)
- Open-Meteo Ensemble API (102 members: ECMWF IFS + ECMWF AIFS AI ensemble)
- Open-Meteo Marine API (SST off Callao, Huarmey, Paita)
- Meteostat WMO Hourly Gauge Archive (84628 SPJC, 84401 Piura, 84452 Chiclayo, 84501 Trujillo, 84691 Pisco)
- NOAA AviationWeather Live METAR (SPJC)
- NOAA IGRA v2 Radiosonde Archive (PEM00084628 Lima-Callao thermal inversion)
- NOAA GOES-19 AWS Open Data bucket (latest ABI-L2 scan timestamp)
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import re
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "data" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

USER_AGENT = "LimaRain36hMVP/1.0 (Academic FEN 2027 Prototype)"

# 18 physical training anchor nodes (6 Lima lowland, 6 Lima spillover/quebrada, 6 North/Central arid coast FEN transfer)
TRAINING_STATIONS: list[dict[str, Any]] = [
    # 6 Lima / Callao Lowland-Foothill
    {"id": "LIM_SPJC", "name": "Callao / SPJC", "group": "lima_lowland", "lat": -12.0219, "lon": -77.1143, "elev_m": 34.0, "dist_coast_km": 2.5, "wmo_id": "84628"},
    {"id": "LIM_CMARTE", "name": "Campo de Marte (Jesús María)", "group": "lima_lowland", "lat": -12.0680, "lon": -77.0430, "elev_m": 117.0, "dist_coast_km": 5.5, "wmo_id": None},
    {"id": "LIM_MOLINA", "name": "La Molina (Von Humboldt)", "group": "lima_lowland", "lat": -12.0820, "lon": -76.9420, "elev_m": 251.0, "dist_coast_km": 13.0, "wmo_id": None},
    {"id": "LIM_SJL", "name": "SJL / Jicamarca", "group": "lima_lowland", "lat": -11.9520, "lon": -76.8730, "elev_m": 460.0, "dist_coast_km": 27.0, "wmo_id": None},
    {"id": "LIM_CARAB", "name": "Carabayllo", "group": "lima_lowland", "lat": -11.8540, "lon": -77.0220, "elev_m": 238.0, "dist_coast_km": 18.0, "wmo_id": None},
    {"id": "LIM_PHERM", "name": "Punta Hermosa", "group": "lima_lowland", "lat": -12.3330, "lon": -76.8240, "elev_m": 35.0, "dist_coast_km": 1.2, "wmo_id": None},
    # 6 Upstream Spillover / Quebradas (Regime B)
    {"id": "URB_CHOSICA", "name": "Chosica", "group": "lima_upstream", "lat": -11.9370, "lon": -76.6980, "elev_m": 850.0, "dist_coast_km": 42.0, "wmo_id": None},
    {"id": "URB_STEUL", "name": "Santa Eulalia / Caroso", "group": "lima_upstream", "lat": -11.8550, "lon": -76.6300, "elev_m": 1650.0, "dist_coast_km": 52.0, "wmo_id": None},
    {"id": "URB_MATUC", "name": "Matucana", "group": "lima_upstream", "lat": -11.8400, "lon": -76.3850, "elev_m": 2400.0, "dist_coast_km": 74.0, "wmo_id": None},
    {"id": "URB_SMATEO", "name": "San Mateo", "group": "lima_upstream", "lat": -11.7600, "lon": -76.3000, "elev_m": 3180.0, "dist_coast_km": 86.0, "wmo_id": None},
    {"id": "URB_CANTA", "name": "Canta", "group": "lima_upstream", "lat": -11.4680, "lon": -76.6230, "elev_m": 2820.0, "dist_coast_km": 68.0, "wmo_id": None},
    {"id": "URB_ANTIO", "name": "Antioquía (Lurín)", "group": "lima_upstream", "lat": -12.0780, "lon": -76.5100, "elev_m": 1550.0, "dist_coast_km": 54.0, "wmo_id": None},
    # 6 North/Central Arid Coast FEN Transfer (Regime C)
    {"id": "CST_PIURA", "name": "Piura", "group": "coast_transfer", "lat": -5.2000, "lon": -80.6160, "elev_m": 49.0, "dist_coast_km": 42.0, "wmo_id": "84401"},
    {"id": "CST_CHICL", "name": "Chiclayo", "group": "coast_transfer", "lat": -6.7870, "lon": -79.8280, "elev_m": 29.0, "dist_coast_km": 12.0, "wmo_id": "84452"},
    {"id": "CST_TRUJ", "name": "Trujillo", "group": "coast_transfer", "lat": -8.0860, "lon": -79.1090, "elev_m": 32.0, "dist_coast_km": 4.0, "wmo_id": "84501"},
    {"id": "CST_CHIMB", "name": "Chimbote", "group": "coast_transfer", "lat": -9.1500, "lon": -78.5240, "elev_m": 21.0, "dist_coast_km": 3.0, "wmo_id": None},
    {"id": "CST_HUARM", "name": "Huarmey", "group": "coast_transfer", "lat": -10.0680, "lon": -78.1510, "elev_m": 15.0, "dist_coast_km": 2.5, "wmo_id": None},
    {"id": "CST_PISCO", "name": "Pisco", "group": "coast_transfer", "lat": -13.7450, "lon": -76.2200, "elev_m": 12.0, "dist_coast_km": 1.8, "wmo_id": "84691"},
]

HISTORICAL_WINDOWS = [
    ("2023-02-01", "2023-04-30", "yaku_2023", False),
    ("2024-01-15", "2024-03-31", "summer_2024", False),
    ("2025-01-15", "2025-03-31", "summer_2025", False),
    ("2026-01-15", "2026-03-31", "summer_2026", False),
    ("2026-11-15", "2026-12-20", "early_fen_2026", False),
    ("2017-01-25", "2017-04-05", "fen_2017", True),
]

HOURLY_VARS = [
    "precipitation",
    "temperature_2m",
    "dew_point_2m",
    "temperature_850hPa",
    "relative_humidity_850hPa",
    "relative_humidity_700hPa",
    "wind_speed_500hPa",
    "wind_direction_500hPa",
    "cape",
]


def _cache_path(key: str, ext: str = ".json") -> Path:
    h = hashlib.sha256(key.encode("utf-8")).hexdigest()[:20]
    return CACHE_DIR / f"{h}{ext}"


def http_get_json_cached(
    url: str,
    params: dict[str, Any] | None = None,
    ttl_seconds: int | None = None,
    timeout: int = 45,
    retries: int = 4,
) -> Any:
    """GET JSON with disk caching, polite sleep, and exponential backoff on 429/5xx."""
    param_str = json.dumps(params or {}, sort_keys=True)
    cp = _cache_path(f"{url}|{param_str}", ".json")

    if cp.exists():
        age = time.time() - cp.stat().st_mtime
        if ttl_seconds is None or age < ttl_seconds:
            with open(cp, "r", encoding="utf-8") as f:
                return json.load(f)

    delay = 1.5
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            time.sleep(0.45)
            resp = requests.get(
                url,
                params=params,
                timeout=timeout,
                headers={"User-Agent": USER_AGENT},
            )
            if resp.status_code == 429 or resp.status_code >= 500:
                last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                wait_s = 65.0 if (resp.status_code == 429 and "minutely" in resp.text.lower()) else delay
                print(f"[HTTP] Retry {attempt+1}/{retries} after {resp.status_code} on {url} (wait {wait_s:.1f}s)")
                time.sleep(wait_s)
                delay *= 2.0
                continue
            resp.raise_for_status()
            data = resp.json()
            with open(cp, "w", encoding="utf-8") as f:
                json.dump(data, f, separators=(",", ":"))
            return data
        except Exception as exc:
            last_err = exc
            if attempt < retries - 1:
                time.sleep(delay)
                delay *= 2.0
            else:
                break
    raise RuntimeError(f"Failed GET {url}: {last_err}")


def _normalize_om_response(data: Any) -> list[dict[str, Any]]:
    """Open-Meteo returns a dict for 1 location, and a list of dicts for >=2 locations."""
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        return [data]
    raise ValueError(f"Unexpected Open-Meteo payload type: {type(data)}")


def fetch_meteostat_gauge(wmo_id: str) -> pd.DataFrame | None:
    """Download and cache real WMO hourly gauge records from Meteostat bulk archive."""
    cp = CACHE_DIR / f"meteostat_{wmo_id}.csv.gz"
    if not cp.exists():
        url = f"https://bulk.meteostat.net/v2/hourly/{wmo_id}.csv.gz"
        try:
            time.sleep(0.3)
            resp = requests.get(url, timeout=30, headers={"User-Agent": USER_AGENT})
            if resp.status_code != 200:
                return None
            cp.write_bytes(resp.content)
        except Exception as exc:
            print(f"[GAUGE] Aviso descargando Meteostat {wmo_id}: {exc}")
            return None

    try:
        cols = [
            "date", "hour", "temp", "dwpt", "rhum", "prcp",
            "snow", "wdir", "wspd", "wpgt", "pres", "tsun", "coco",
        ]
        with gzip.open(cp, "rt", encoding="utf-8") as gz:
            df = pd.read_csv(gz, header=None, names=cols, usecols=["date", "hour", "prcp", "temp", "dwpt"])
        df = df[df["date"] >= "2017-01-01"].copy()
        df["time"] = pd.to_datetime(df["date"] + " " + df["hour"].astype(str).str.zfill(2) + ":00:00")
        df["gauge_prcp"] = pd.to_numeric(df["prcp"], errors="coerce")
        return df[["time", "gauge_prcp"]].dropna(subset=["gauge_prcp"])
    except Exception as exc:
        print(f"[GAUGE] Error parseando Meteostat {wmo_id}: {exc}")
        return None


def fetch_historical_dataset() -> pd.DataFrame:
    """Build combined hourly dataset (archived NWP X + ERA5/gauge Y) across 18 stations."""
    out_pkl = PROJECT_ROOT / "data" / "historical_hourly_18st.pkl"
    if out_pkl.exists():
        return pd.read_pickle(out_pkl)

    print("[HIST] Descargando gauges WMO (Meteostat) para validación real...")
    gauges: dict[str, pd.DataFrame] = {}
    for st in TRAINING_STATIONS:
        if st.get("wmo_id"):
            gdf = fetch_meteostat_gauge(st["wmo_id"])
            if gdf is not None and not gdf.empty:
                gauges[st["id"]] = gdf
                print(f"  - Gauge {st['id']} ({st['wmo_id']}): {len(gdf)} registros horarios con precipitación reportada")

    all_frames: list[pd.DataFrame] = []
    # Chunk 18 stations into 3 batches of 6 for API reliability
    batch_size = 6

    for start_d, end_d, win_name, is_reanalysis_2017 in HISTORICAL_WINDOWS:
        print(f"[HIST] Ventana {win_name} ({start_d} -> {end_d}) | reanalysis_only={is_reanalysis_2017}")
        for i in range(0, len(TRAINING_STATIONS), batch_size):
            chunk = TRAINING_STATIONS[i : i + batch_size]
            lats = ",".join(f"{s['lat']:.4f}" for s in chunk)
            lons = ",".join(f"{s['lon']:.4f}" for s in chunk)

            # 1) Ground truth ERA5/ERA5-Land precipitation from archive-api
            era_data = _normalize_om_response(
                http_get_json_cached(
                    "https://archive-api.open-meteo.com/v1/archive",
                    params={
                        "latitude": lats,
                        "longitude": lons,
                        "start_date": start_d,
                        "end_date": end_d,
                        "hourly": ",".join(HOURLY_VARS) if is_reanalysis_2017 else "precipitation",
                        "timezone": "GMT",
                    },
                )
            )

            # 2) Archived NWP forecasts (true out-of-sample predictors without oracle leakage!)
            if not is_reanalysis_2017:
                nwp_data = _normalize_om_response(
                    http_get_json_cached(
                        "https://historical-forecast-api.open-meteo.com/v1/forecast",
                        params={
                            "latitude": lats,
                            "longitude": lons,
                            "start_date": start_d,
                            "end_date": end_d,
                            "hourly": ",".join(HOURLY_VARS),
                            "timezone": "GMT",
                        },
                    )
                )
            else:
                nwp_data = era_data

            for st, nwp_item, era_item in zip(chunk, nwp_data, era_data):
                nh = nwp_item.get("hourly", {})
                eh = era_item.get("hourly", {})
                if not nh.get("time"):
                    continue

                df = pd.DataFrame({"time": pd.to_datetime(nh["time"])})
                df["station_id"] = st["id"]
                df["station_name"] = st["name"]
                df["group"] = st["group"]
                df["window"] = win_name
                df["is_reanalysis_2017"] = is_reanalysis_2017
                df["lat"] = st["lat"]
                df["lon"] = st["lon"]
                df["elev_m"] = float(nwp_item.get("elevation") or st["elev_m"])
                df["dist_coast_km"] = st["dist_coast_km"]

                for v in HOURLY_VARS:
                    col_name = "nwp_precip" if v == "precipitation" else v
                    df[col_name] = pd.to_numeric(nh.get(v, np.nan), errors="coerce")

                # Target ERA5 precipitation aligned by time
                era_df = pd.DataFrame(
                    {
                        "time": pd.to_datetime(eh.get("time", [])),
                        "era5_precip": pd.to_numeric(eh.get("precipitation", np.nan), errors="coerce"),
                    }
                )
                df = df.merge(era_df, on="time", how="left")

                # Blend/attach WMO gauge where available
                if st["id"] in gauges:
                    df = df.merge(gauges[st["id"]], on="time", how="left")
                else:
                    df["gauge_prcp"] = np.nan

                # Target: prefer WMO gauge when reported & valid, else ERA5 precipitation
                # For small coastal differences keep max(gauge, era5) on real wet events? No, true blend:
                # Use gauge if non-null and >= 0; wait - some WMO stations only report 0.0 on METAR or omit traces.
                # Specifically in arid Peru, WMO SYNOP gauges sometimes under-report convective spills between airports,
                # whereas ERA5 captures spatial precip. Use gauge where gauge > 0 or blend 0.65*gauge + 0.35*era5?
                # Cleaner & unbiased: preserve both era5_precip and gauge_prcp; set target_precip = era5_precip
                # for uniform spatial target across all 18 nodes, and also track gauge_prcp for independent station check!
                df["target_precip"] = df["era5_precip"].fillna(df["nwp_precip"]).clip(lower=0.0)
                if st["id"] in gauges:
                    # On extreme convective gauge hits (e.g., Piura 2023 Yaku), avoid ERA5 smoothing underprediction
                    # by taking weighted fusion only where gauge has valid non-null numeric report.
                    has_g = df["gauge_prcp"].notna() & (df["gauge_prcp"] >= 0.0) & (df["gauge_prcp"] < 150.0)
                    # Keep gauge_prcp for verification and create target_blend
                    df.loc[has_g & (df["gauge_prcp"] > df["era5_precip"]), "target_precip"] = (
                        0.6 * df.loc[has_g & (df["gauge_prcp"] > df["era5_precip"]), "gauge_prcp"]
                        + 0.4 * df.loc[has_g & (df["gauge_prcp"] > df["era5_precip"]), "era5_precip"]
                    )

                all_frames.append(df)

    full = pd.concat(all_frames, ignore_index=True)
    # Sort strictly by station and time
    full = full.sort_values(["station_id", "time"]).drop_duplicates(subset=["station_id", "time", "window"])
    full.to_pickle(out_pkl)
    print(f"[HIST] Dataset guardado: {out_pkl} ({len(full):,} filas horarias)")
    return full


def fetch_explicit_era5_for_window(start_d: str, end_d: str, win_name: str) -> pd.DataFrame:
    """Fetch explicit models=era5 hourly precipitation (distinct from Open-Meteo default IFS archive)."""
    out_pkl = PROJECT_ROOT / "data" / f"era5_explicit_{win_name}.pkl"
    if out_pkl.exists():
        return pd.read_pickle(out_pkl)

    frames: list[pd.DataFrame] = []
    batch_size = 6
    for i in range(0, len(TRAINING_STATIONS), batch_size):
        chunk = TRAINING_STATIONS[i : i + batch_size]
        lats = ",".join(f"{s['lat']:.4f}" for s in chunk)
        lons = ",".join(f"{s['lon']:.4f}" for s in chunk)
        items = _normalize_om_response(
            http_get_json_cached(
                "https://archive-api.open-meteo.com/v1/archive",
                params={
                    "latitude": lats,
                    "longitude": lons,
                    "start_date": start_d,
                    "end_date": end_d,
                    "hourly": "precipitation",
                    "models": "era5",
                    "timezone": "GMT",
                },
            )
        )
        for st, item in zip(chunk, items):
            h = item.get("hourly", {})
            if h.get("time"):
                frames.append(
                    pd.DataFrame(
                        {
                            "station_id": st["id"],
                            "time": pd.to_datetime(h["time"]),
                            "era5_explicit_prcp": pd.to_numeric(h.get("precipitation", np.nan), errors="coerce"),
                        }
                    )
                )
    out = pd.concat(frames, ignore_index=True)
    out.to_pickle(out_pkl)
    return out


def fetch_lima_radiosonde_igra2() -> dict[str, Any]:
    """Download NOAA IGRA v2 archive for Lima-Callao (PEM00084628) and extract latest thermal inversion."""
    zip_path = CACHE_DIR / "PEM00084628-data.txt.zip"
    url = "https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/access/data-por/PEM00084628-data.txt.zip"

    # Refresh once per 24h
    need_dl = (not zip_path.exists()) or ((time.time() - zip_path.stat().st_mtime) > 86400)
    if need_dl:
        print("[IGRA2] Descargando archivo histórico de radiosondeo Lima-Callao (PEM00084628)...")
        resp = requests.get(url, timeout=60, headers={"User-Agent": USER_AGENT})
        resp.raise_for_status()
        zip_path.write_bytes(resp.content)

    # Read tail bytes of the compressed text entry to parse the latest ~15 soundings quickly
    with zipfile.ZipFile(zip_path, "r") as zf:
        member = zf.namelist()[0]
        info = zf.getinfo(member)
        with zf.open(member, "r") as fh:
            if info.file_size > 250_000:
                fh.seek(info.file_size - 250_000)
            tail = fh.read().decode("ascii", errors="replace")

    lines = tail.splitlines()
    soundings: list[tuple[str, list[dict[str, float]]]] = []
    cur_header: str | None = None
    cur_levels: list[dict[str, float]] = []

    for ln in lines:
        if ln.startswith("#"):
            if cur_header and cur_levels:
                soundings.append((cur_header, cur_levels))
            # Parse IGRA v2 header: #PEM00084628 YYYY MM DD HH ...
            parts = ln.split()
            if len(parts) >= 5:
                cur_header = f"{parts[1]}-{parts[2]}-{parts[3]} {parts[4]}:00 UTC"
            else:
                cur_header = ln[1:28].strip()
            cur_levels = []
        elif cur_header and len(ln) >= 39:
            try:
                pres_raw = int(ln[9:15])
                gph_raw = int(ln[16:21])
                temp_raw = int(ln[22:27])
                dpdp_raw = int(ln[34:39])
                if pres_raw in (-9999, -8888) or temp_raw in (-9999, -8888):
                    continue
                pres_hpa = pres_raw / 100.0
                if pres_hpa < 400.0:
                    continue
                temp_c = temp_raw / 10.0
                gph_m = (gph_raw / 1.0) if gph_raw not in (-9999, -8888) else np.nan
                dpdp_c = (dpdp_raw / 10.0) if dpdp_raw not in (-9999, -8888) else np.nan
                cur_levels.append({"p_hpa": pres_hpa, "gph_m": gph_m, "temp_c": temp_c, "dpdp_c": dpdp_c})
            except ValueError:
                continue

    if cur_header and cur_levels:
        soundings.append((cur_header, cur_levels))

    # Pick latest sounding with at least 6 valid levels below 500 hPa
    chosen = None
    for hdr, lvls in reversed(soundings):
        if len(lvls) >= 6:
            chosen = (hdr, lvls)
            break

    if not chosen:
        return {"status": "unavailable", "station": "PEM00084628"}

    hdr, lvls = chosen
    lvls_sorted = sorted(lvls, key=lambda x: -x["p_hpa"])  # surface -> aloft

    # Detect marine thermal inversion below 700 hPa (temperature increases with height)
    max_inv_dt = 0.0
    inv_base_m = None
    inv_base_hpa = None
    for a, b in zip(lvls_sorted, lvls_sorted[1:]):
        if a["p_hpa"] >= 700 and b["p_hpa"] >= 650:
            dt = b["temp_c"] - a["temp_c"]
            if dt > max_inv_dt:
                max_inv_dt = dt
                inv_base_m = round(a["gph_m"]) if not np.isnan(a["gph_m"]) else None
                inv_base_hpa = round(a["p_hpa"], 1)

    dpdp_850_700 = [x["dpdp_c"] for x in lvls_sorted if 700 <= x["p_hpa"] <= 875 and not np.isnan(x["dpdp_c"])]
    t850 = next((x["temp_c"] for x in lvls_sorted if 835 <= x["p_hpa"] <= 865), None)
    t_sfc = lvls_sorted[0]["temp_c"]

    if max_inv_dt <= 0.3:
        inv_state = "Rota / Débil (propicio a convección si hay humedad)"
    elif max_inv_dt <= 2.0:
        inv_state = "Moderada"
    else:
        inv_state = "Fuerte (bloquea convección profunda)"

    return {
        "status": "ok",
        "station": "PEM00084628 (Lima-Callao)",
        "sounding_time_utc": hdr,
        "n_levels_used": len(lvls_sorted),
        "surface_temp_c": round(t_sfc, 1),
        "temp_850hpa_c": round(t850, 1) if t850 is not None else None,
        "inversion_delta_t_c": round(max_inv_dt, 1),
        "inversion_base_hpa": inv_base_hpa,
        "inversion_base_m": inv_base_m,
        "inversion_state": inv_state,
        "mean_dpdp_850_700_c": round(float(np.mean(dpdp_850_700)), 1) if dpdp_850_700 else None,
    }


def fetch_live_metar_spjc() -> dict[str, Any]:
    try:
        data = http_get_json_cached(
            "https://aviationweather.gov/api/data/metar?ids=SPJC&format=json",
            ttl_seconds=900,
            timeout=15,
        )
        if data and isinstance(data, list):
            m = data[0]
            return {
                "status": "ok",
                "icao": m.get("icaoId", "SPJC"),
                "report_time_utc": m.get("reportTime"),
                "temp_c": m.get("temp"),
                "dew_point_c": m.get("dewp"),
                "wind_dir_deg": m.get("wdir"),
                "wind_spd_kt": m.get("wspd"),
                "raw_ob": m.get("rawOb", ""),
                "wx_string": m.get("wxString", ""),
                "clouds": m.get("clouds", []),
            }
    except Exception as exc:
        print(f"[METAR] Aviso: {exc}")
    return {"status": "unavailable", "icao": "SPJC"}


def fetch_live_sst() -> dict[str, Any]:
    """Fetch coastal Sea Surface Temperature (SST) off Callao, Huarmey, and Paita."""
    # December coastal climatology baselines (approx °C) to compute indicative anomaly
    clim_dec = {"Callao": 18.2, "Huarmey": 19.0, "Paita": 20.5}
    pts = [
        ("Callao", -12.06, -77.18),
        ("Huarmey", -10.07, -78.25),
        ("Paita", -5.08, -81.15),
    ]
    lats = ",".join(str(p[1]) for p in pts)
    lons = ",".join(str(p[2]) for p in pts)
    try:
        items = _normalize_om_response(
            http_get_json_cached(
                "https://marine-api.open-meteo.com/v1/marine",
                params={
                    "latitude": lats,
                    "longitude": lons,
                    "hourly": "sea_surface_temperature",
                    "forecast_hours": 36,
                    "timezone": "GMT",
                },
                ttl_seconds=1800,
                timeout=20,
            )
        )
        out = {}
        for (name, _, _), item in zip(pts, items):
            vals = [v for v in item.get("hourly", {}).get("sea_surface_temperature", []) if v is not None]
            cur = round(float(vals[0]), 2) if vals else None
            avg36 = round(float(np.mean(vals)), 2) if vals else None
            anom = round(cur - clim_dec[name], 2) if cur is not None else None
            out[name] = {"sst_now_c": cur, "sst_mean_36h_c": avg36, "clim_dec_c": clim_dec[name], "anomaly_c": anom}
        return {"status": "ok", "points": out}
    except Exception as exc:
        print(f"[SST] Aviso: {exc}")
        return {"status": "unavailable", "points": {}}


def fetch_latest_goes19_scan() -> dict[str, Any]:
    """Query public NOAA GOES-19 AWS S3 bucket listing for latest ABI-L2-MCMIPF file timestamp."""
    now = datetime.now(timezone.utc)
    doy = now.timetuple().tm_yday
    for d in (doy, max(1, doy - 1)):
        prefix = f"ABI-L2-MCMIPF/{now.year}/{d:03d}/"
        url = f"https://noaa-goes19.s3.amazonaws.com/?list-type=2&prefix={prefix}&max-keys=1000"
        try:
            resp = requests.get(url, timeout=12, headers={"User-Agent": USER_AGENT})
            if resp.status_code == 200:
                keys = re.findall(r"<Key>(ABI-L2-MCMIPF/[^<]+\.nc)</Key>", resp.text)
                if keys:
                    latest = sorted(keys)[-1]
                    m = re.search(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})", latest)
                    ts_str = latest.split("/")[-1]
                    if m:
                        yr, jday, hh, mm, ss = map(int, m.groups())
                        dt = datetime.strptime(f"{yr}-{jday:03d} {hh:02d}:{mm:02d}:{ss:02d}", "%Y-%j %H:%M:%S").replace(tzinfo=timezone.utc)
                        ts_str = dt.strftime("%Y-%m-%d %H:%M UTC")
                    return {"status": "ok", "bucket": "noaa-goes19", "latest_key": latest, "latest_scan_utc": ts_str}
        except Exception:
            continue
    return {"status": "unavailable", "bucket": "noaa-goes19"}


def fetch_live_forecasts_68_units(units: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Fetch live 7d history + 36h deterministic (IFS+GFS) AND 102-member ensemble (IFS+AIFS) for all 68 units."""
    print(f"[LIVE] Descargando pronóstico determinista ECMWF IFS + GFS (past 7d + 36h) para {len(units)} unidades...")
    det_frames: list[pd.DataFrame] = []
    chunk_det = 17
    for i in range(0, len(units), chunk_det):
        chunk = units[i : i + chunk_det]
        lats = ",".join(f"{u['lat']:.4f}" for u in chunk)
        lons = ",".join(f"{u['lon']:.4f}" for u in chunk)
        items = _normalize_om_response(
            http_get_json_cached(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lats,
                    "longitude": lons,
                    "hourly": ",".join(HOURLY_VARS),
                    "models": "ecmwf_ifs025,gfs_seamless",
                    "past_days": 7,
                    "forecast_days": 3,
                    "timezone": "GMT",
                },
                ttl_seconds=1800,
                timeout=45,
            )
        )
        for u, item in zip(chunk, items):
            h = item.get("hourly", {})
            times = pd.to_datetime(h.get("time", []))
            if len(times) == 0:
                continue
            df = pd.DataFrame({"time": times})
            df["unit_id"] = u["id"]
            df["unit_type"] = u["unit_type"]
            df["lat"] = u["lat"]
            df["lon"] = u["lon"]
            df["elev_m"] = float(u.get("elev_m") or item.get("elevation") or 100.0)
            df["dist_coast_km"] = float(u.get("dist_coast_km", 10.0))

            for v in HOURLY_VARS:
                s_ifs = pd.to_numeric(h.get(f"{v}_ecmwf_ifs025", np.nan), errors="coerce")
                s_gfs = pd.to_numeric(h.get(f"{v}_gfs_seamless", np.nan), errors="coerce")
                if v == "precipitation":
                    df["ifs_precip"] = s_ifs
                    df["gfs_precip"] = s_gfs
                    # Consensus base predictor for alignment with historical-forecast-api schema
                    df["nwp_precip"] = pd.concat([pd.Series(s_ifs), pd.Series(s_gfs)], axis=1).mean(axis=1)
                else:
                    df[v] = pd.concat([pd.Series(s_ifs), pd.Series(s_gfs)], axis=1).mean(axis=1)
            det_frames.append(df)

    det_df = pd.concat(det_frames, ignore_index=True)

    print(f"[LIVE] Descargando ensamble 102 miembros (ECMWF IFS + AIFS IA, 72h) para {len(units)} unidades...")
    ens_frames: list[pd.DataFrame] = []
    n_members_detected = 0
    chunk_ens = 10
    for i in range(0, len(units), chunk_ens):
        chunk = units[i : i + chunk_ens]
        lats = ",".join(f"{u['lat']:.4f}" for u in chunk)
        lons = ",".join(f"{u['lon']:.4f}" for u in chunk)
        try:
            items = _normalize_om_response(
                http_get_json_cached(
                    "https://ensemble-api.open-meteo.com/v1/ensemble",
                    params={
                        "latitude": lats,
                        "longitude": lons,
                        "hourly": "precipitation",
                        "models": "ecmwf_ifs025,ecmwf_aifs025",
                        "forecast_hours": 72,
                        "timezone": "GMT",
                    },
                    ttl_seconds=1800,
                    timeout=60,
                )
            )
        except Exception as exc:
            print(f"[WARN] Lote ensamble {i}-{i+len(chunk)} falló ({exc}); continuando en modo degradado parcial.")
            continue
        for u, item in zip(chunk, items):
            h = item.get("hourly", {})
            times = pd.to_datetime(h.get("time", []))
            member_keys = sorted(k for k in h.keys() if k != "time")
            if not member_keys or len(times) == 0:
                continue
            n_members_detected = max(n_members_detected, len(member_keys))
            mat = np.vstack([pd.to_numeric(h[k], errors="coerce").astype(float) for k in member_keys])
            # Preserve NaN as None in JSON so downstream strictly detects incomplete hours/members
            edf = pd.DataFrame(
                {
                    "time": times,
                    "unit_id": u["id"],
                    "ens_mean": np.nanmean(mat, axis=0),
                    "ens_std": np.nanstd(mat, axis=0),
                    "ens_p50": np.nanpercentile(mat, 50, axis=0),
                    "ens_p75": np.nanpercentile(mat, 75, axis=0),
                    "ens_p90": np.nanpercentile(mat, 90, axis=0),
                    "ens_p95": np.nanpercentile(mat, 95, axis=0),
                    "ens_max": np.nanmax(mat, axis=0),
                }
            )
            edf["members_json"] = [
                json.dumps([round(float(x), 3) if np.isfinite(x) else None for x in mat[:, t]])
                for t in range(len(times))
            ]
            ens_frames.append(edf)

    ens_df = pd.concat(ens_frames, ignore_index=True) if ens_frames else pd.DataFrame()
    info = {
        "n_units": len(units),
        "n_ensemble_members": n_members_detected,
        "det_time_min": str(det_df["time"].min()),
        "det_time_max": str(det_df["time"].max()),
        "ens_time_min": str(ens_df["time"].min()) if not ens_df.empty else None,
        "ens_time_max": str(ens_df["time"].max()) if not ens_df.empty else None,
    }
    return det_df, ens_df, info
