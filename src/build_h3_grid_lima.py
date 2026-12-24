"""Construye una malla hexagonal Uber H3 resolución 7 (~5.2 km², lado ~1.2 km)
para Lima Metropolitana, Callao y las cabeceras de Chillón, Rímac y Lurín.

Cada hexágono cruza datos reales de múltiples fuentes para validar el pronóstico:
- Pronóstico v1.2-FCST interpolado (IDW desde las 68 unidades oficiales: distritos + quebradas)
- Satélite GOES-19 Banda 13 (~2 km): temperatura de brillo Tb mínima y media (°C)
- Exposición ERIS/CENEPRED: conteo exacto de manzanas en riesgo Muy Alto (3,719)
- Infraestructura crítica: conteo de pasos a desnivel (34) y puentes (80)
- Estación automática oficial SENAMHI más cercana (en vivo: °C, RH%, mm/h, distancia km)

Salidas:
- ``data/geo/h3/lima_h3_res7.geojson`` (lista para QGIS)
- ``outputs/lima_h3_res7_bundle.json`` (compacta para el mapa interactivo HTML)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import geopandas as gpd
import h3
import numpy as np
from shapely.geometry import Point, Polygon

ROOT = Path(__file__).resolve().parent.parent
OUT_GEO = ROOT / "data" / "geo" / "h3"
OUT_GEO.mkdir(parents=True, exist_ok=True)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(math.sqrt(a))


def idw_interp(
    lat: float,
    lon: float,
    pts: list[dict[str, Any]],
    key: str,
    power: float = 2.0,
    k: int = 4,
) -> float:
    dists = []
    for p in pts:
        d = haversine_km(lat, lon, p["lat"], p["lon"])
        if d < 0.05:
            return float(p[key])
        dists.append((d, float(p[key])))
    dists.sort(key=lambda x: x[0])
    top = dists[:k]
    w_sum = 0.0
    v_sum = 0.0
    for d, v in top:
        w = 1.0 / (d**power)
        w_sum += w
        v_sum += w * v
    return v_sum / w_sum if w_sum > 0 else 0.0


def main(res: int = 7) -> None:
    # 1. Load 50 official districts (GeoJSON)
    d50 = gpd.read_file(ROOT / "data" / "geo" / "sigrid" / "lima_callao_riesgo_50d.geojson").to_crs("EPSG:4326")
    d50_union = d50.geometry.union_all()

    # 2. Load 68 forecast units metadata + v1.2 live summary
    meta = json.loads((ROOT / "data" / "geo" / "units_68_metadata.json").read_text(encoding="utf-8"))
    fc = json.loads((ROOT / "outputs" / "live_forecast_36h_v12.json").read_text(encoding="utf-8"))
    fc_map = {r["id"]: r for r in fc["summary"]}
    series_map = {r["id"]: r.get("blocks", []) for r in fc.get("series", [])}
    sample_blocks = next((b for b in series_map.values() if b), [])
    from datetime import datetime, timedelta
    labels_pet = []
    for blk in sample_blocks:
        dt_utc = datetime.strptime(blk["time_utc"], "%Y-%m-%dT%H:%M:%SZ")
        dt_pet = dt_utc - timedelta(hours=5)
        labels_pet.append(dt_pet.strftime("%d/%m %Hh"))
    n_blocks = len(sample_blocks)

    fc_pts: list[dict[str, Any]] = []
    q_geoms = []
    for u in meta["districts"] + meta["quebradas"]:
        r = fc_map.get(u["id"])
        if not r:
            continue
        fc_pts.append(
            {
                "id": u["id"],
                "name": u["name"],
                "lat": float(u["lat"]),
                "lon": float(u["lon"]),
                "elev_m": float(u.get("elev_m", 0.0)),
                "p90": float(r["cum_p90_48h_mm"]) if r.get("cum_p90_48h_mm") is not None else None,
                "p05": float(r["max_p_rain_05_pct"]),
                "p20": float(r["max_p_heavy_20_pct"]),
                "nwp": float(r["cum_nwp_48h_mm"]) if r.get("cum_nwp_48h_mm") is not None else 0.0,
                "blocks": series_map.get(u["id"], []),
            }
        )
        if str(u["id"]).startswith("Q"):
            # Include a ~10 km radius buffer around each quebrada headwater so upper basins get hexagons too
            q_geoms.append(Point(float(u["lon"]), float(u["lat"])).buffer(0.09))

    # Build target region polygon = 50 districts + buffered upper quebradas
    from shapely.ops import unary_union
    target_area = unary_union([d50_union] + q_geoms)

    # 3. Generate H3 cells intersecting target_area (handle MultiPolygon/Polygon cleanly in h3 v4)
    hex_ids: set[str] = set()
    polys = list(target_area.geoms) if hasattr(target_area, "geoms") else [target_area]
    for poly in polys:
        outer = [(lat, lon) for lon, lat in poly.exterior.coords]
        h3_poly = h3.LatLngPoly(outer)
        hex_ids.update(h3.polygon_to_cells(h3_poly, res))
    print(f"H3 res={res}: {len(hex_ids)} hexágonos cubriendo Lima/Callao + 18 quebradas")

    # 4. Aggregate ERIS Muy Alto centroids, bypasses, and bridges into H3 cells
    eris_pts = json.loads((ROOT / "data" / "geo" / "sigrid" / "lima_eris_muyalto_pts.json").read_text(encoding="utf-8"))
    eris_cnt: dict[str, int] = {}
    for lon, lat in eris_pts:
        cid = h3.latlng_to_cell(lat, lon, res)
        eris_cnt[cid] = eris_cnt.get(cid, 0) + 1

    pasos_g = gpd.read_file(ROOT / "data" / "geo" / "sigrid" / "lima_pasos_desnivel.geojson").to_crs("EPSG:4326")
    pasos_cnt: dict[str, int] = {}
    for g in pasos_g.geometry:
        pt = g.centroid
        cid = h3.latlng_to_cell(pt.y, pt.x, res)
        pasos_cnt[cid] = pasos_cnt.get(cid, 0) + 1

    puentes_g = gpd.read_file(ROOT / "data" / "geo" / "sigrid" / "lima_puentes_criticos.geojson").to_crs("EPSG:4326")
    puentes_cnt: dict[str, int] = {}
    for g in puentes_g.geometry:
        pt = g.centroid
        cid = h3.latlng_to_cell(pt.y, pt.x, res)
        puentes_cnt[cid] = puentes_cnt.get(cid, 0) + 1

    # 5. Aggregate GOES-19 ~2km grid into H3 cells (and keep nearest pixel fallback)
    g19_grid = json.loads((ROOT / "outputs" / "goes19_grid_lima.json").read_text(encoding="utf-8"))
    g19_pts = g19_grid["points"]  # [lon, lat, tb_c]
    g19_arr = np.array(g19_pts, dtype=float)
    g19_cell_vals: dict[str, list[float]] = {}
    for lon, lat, tb_c in g19_pts:
        cid = h3.latlng_to_cell(lat, lon, res)
        g19_cell_vals.setdefault(cid, []).append(tb_c)

    # 6. Live SENAMHI EMAs
    snap = json.loads((ROOT / "outputs" / "senamhi_live_snapshot.json").read_text(encoding="utf-8"))
    EXCLUDED_STUCK = {"111286", "472A0766"}
    def _valid_ema(s: dict[str, Any]) -> bool:
        if str(s.get("stationId")) in EXCLUDED_STUCK:
            return False
        if s.get("latitude") is None or s.get("longitude") is None or s.get("rain_mmh") is None:
            return False
        try:
            v = float(s["rain_mmh"])
            return math.isfinite(v) and v >= 0.0
        except Exception:
            return False
    emas = [s for s in snap["stations"] if _valid_ema(s)]

    # Pre-index district polygons for fast labeling
    d50_records = [(str(r.NOMBDIST), r.geometry) for r in d50.itertuples(index=False)]

    features = []
    compact_hexes = []
    for cid in sorted(hex_ids):
        clat, clon = h3.cell_to_latlng(cid)
        boundary = h3.cell_to_boundary(cid)  # list of (lat, lon)
        ring_lonlat = [[round(lon, 4), round(lat, 4)] for lat, lon in boundary]
        ring_lonlat.append(ring_lonlat[0])

        # District or cuenca label
        pt = Point(clon, clat)
        label = "Cuenca alta"
        for dname, dgeom in d50_records:
            if dgeom.contains(pt):
                label = dname
                break
        if label == "Cuenca alta":
            # Nearest quebrada
            nearest_q = min(
                (u for u in meta["quebradas"]),
                key=lambda u: haversine_km(clat, clon, float(u["lat"]), float(u["lon"])),
            )
            label = nearest_q["id"] + " · " + nearest_q["name"].split(" - ")[-1][:22]

        # IDW interpolated v1.2-FCST + 12-block (3h) hyetogram (explicitly tagged as interpolated from 68 units)
        dists = sorted(
            ((haversine_km(clat, clon, p["lat"], p["lon"]), p) for p in fc_pts),
            key=lambda x: x[0],
        )[:4]
        if dists[0][0] < 0.05:
            wts = [(1.0, dists[0][1])]
        else:
            raw_w = [1.0 / (d**2.0) for d, _ in dists]
            sw = sum(raw_w)
            wts = [(w / sw, p) for w, (_, p) in zip(raw_w, dists)]

        valid_p90 = [(w, p["p90"]) for w, p in wts if p["p90"] is not None]
        if len(valid_p90) == len(wts):
            p90 = round(sum(w * v for w, v in valid_p90), 2)
        else:
            p90 = None
        series_3h = []
        raw_p05_list = []
        raw_p20_list = []
        raw_nwp_sum = 0.0
        for bi in range(n_blocks):
            bp90 = bp50 = bnwp = bp05 = bp20 = 0.0
            for w, p in wts:
                blks = p["blocks"]
                if bi < len(blks):
                    b = blks[bi]
                    bp90 += w * float(b.get("p90", 0.0))
                    bp50 += w * float(b.get("p50", 0.0))
                    bnwp += w * float(b.get("nwp", 0.0))
                    bp05 += w * float(b.get("p05", 0.0)) * 100.0
                    bp20 += w * float(b.get("p20", 0.0)) * 100.0
            rp05 = round(bp05, 1)
            rp20 = round(bp20, 1)
            raw_p05_list.append(rp05)
            raw_p20_list.append(rp20)
            raw_nwp_sum += bnwp
            series_3h.append([round(bp90, 2), round(bp50, 2), round(bnwp, 2), rp05, rp20])

        # Derive card maxima directly from common series_3h (fixes 649/873 Audit #5 mismatch!)
        p05 = max(raw_p05_list) if raw_p05_list else 0.0
        p20 = max(raw_p20_list) if raw_p20_list else 0.0
        nwp = round(raw_nwp_sum, 2)

        # GOES-19 real ~2km Tb_min (°C)
        if cid in g19_cell_vals:
            tb_min = round(float(min(g19_cell_vals[cid])), 1)
        else:
            dists_g = (g19_arr[:, 0] - clon) ** 2 + (g19_arr[:, 1] - clat) ** 2
            tb_min = round(float(g19_arr[int(np.argmin(dists_g)), 2]), 1)

        # Nearest live QC-verified SENAMHI EMA
        er_n = int(eris_cnt.get(cid, 0))
        pa_n = int(pasos_cnt.get(cid, 0))
        pu_n = int(puentes_cnt.get(cid, 0))
        ens_degraded = bool(fc.get("ens_degraded", not fc.get("ens_fused", True)))

        hex_degraded = p90 is None
        if emas:
            em_d = [(haversine_km(clat, clon, float(e["latitude"]), float(e["longitude"])), e) for e in emas]
            em_d.sort(key=lambda x: x[0])
            near_d, near_e = em_d[0]
            ema_lbl = f"{near_e.get('name', near_e['stationId'])} ({near_d:.1f} km)"
            ema_pp = near_e.get("rain_mmh")
            ema_t = near_e.get("temp_c")
            ema_elev = float(near_e.get("altitude")) if near_e.get("altitude") is not None else None
            ref_elev = float(dists[0][1].get("elev_m", 0.0)) if dists and "elev_m" in dists[0][1] else None
            elev_gap = abs(ref_elev - ema_elev) if (ref_elev is not None and ema_elev is not None) else None
            reasons = [f"EMA válida a {near_d:.1f} km"]
            if elev_gap is not None:
                reasons.append(f"Δalt {elev_gap:.0f} m")
            if hex_degraded:
                reasons.append("sin P90 48h en vecinos")
            if near_d > 25.0:
                conf_lvl = "BAJA"
            elif near_d <= 8.0 and (elev_gap is None or elev_gap <= 300.0) and not hex_degraded:
                conf_lvl = "ALTA"
            elif near_d <= 15.0 and (elev_gap is None or elev_gap <= 600.0) and not hex_degraded:
                conf_lvl = "MEDIA"
            else:
                conf_lvl = "BAJA"
            if conf_lvl == "ALTA" and str(label).startswith("Q"):
                conf_lvl = "MEDIA"
                reasons.append("cuenca alta (IDW)")
        else:
            ema_lbl, ema_pp, ema_t = "Sin EMA válida", None, None
            conf_lvl = "SIN_DATOS"
            reasons = ["sin EMA con lluvia válida"]

        props = {
            "h3": cid,
            "lbl": label,
            "p90": None if ens_degraded else p90,
            "p05": p05,
            "p20": p20,
            "nwp": nwp,
            "tb": tb_min,
            "er": er_n,
            "pa": pa_n,
            "pu": pu_n,
            "ema": ema_lbl,
            "ema_pp": ema_pp,
            "ema_t": ema_t,
            "conf": conf_lvl,
            "conf_r": ", ".join(reasons),
        }
        features.append({"type": "Feature", "properties": props, "geometry": {"type": "Polygon", "coordinates": [ring_lonlat]}})
        compact_hexes.append({**props, "b": [[round(lon, 4), round(lat, 4)] for lat, lon in boundary], "s": series_3h})

    gj_path = OUT_GEO / "lima_h3_res7.geojson"
    gj_path.write_text(json.dumps({"type": "FeatureCollection", "features": features}, ensure_ascii=False), encoding="utf-8")

    bundle_path = ROOT / "outputs" / "lima_h3_res7_bundle.json"
    bundle_path.write_text(
        json.dumps(
            {
                "resolution": res,
                "count": len(compact_hexes),
                "goes19_scan_utc": g19_grid["scan_start_utc"],
                "labels_pet": labels_pet,
                "ens_degraded": bool(fc.get("ens_degraded", not fc.get("ens_fused", True))),
                "conf_counts": {
                    lvl: sum(1 for h in compact_hexes if h.get("conf") == lvl)
                    for lvl in ("ALTA", "MEDIA", "BAJA", "SIN_DATOS")
                },
                "hexes": compact_hexes,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"OK: {len(compact_hexes)} hexágonos H3 res.{res} -> {gj_path} ({gj_path.stat().st_size/1024:.1f} KB) | bundle ({bundle_path.stat().st_size/1024:.1f} KB)")
    # Summary stats
    tbs = [h["tb"] for h in compact_hexes]
    p90s = [h["p90"] for h in compact_hexes if h["p90"] is not None]
    print(f"  Tb GOES-19 en hexágonos: min={min(tbs):.1f} °C, max={max(tbs):.1f} °C")
    if p90s:
        print(f"  P90 v1.4 en hexágonos:   min={min(p90s):.2f} mm, max={max(p90s):.2f} mm")
    else:
        print("  P90 v1.4 en hexágonos:   N/D (modo degradado — ensamble no disponible)")
    print(f"  Hexágonos con manzanas ERIS Muy Alto: {sum(1 for h in compact_hexes if h['er'] > 0)}")


if __name__ == "__main__":
    main(res=7)
