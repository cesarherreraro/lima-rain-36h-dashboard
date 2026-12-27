"""Construye una malla hexagonal Uber H3 resolución 6 (~36.1 km², lado ~3.7 km)
para todo el departamento de Piura (65 distritos, 8 provincias) y sus cuencas/quebradas críticas.

Es tolerante a entradas en vivo ausentes:
- Si ``outputs/piura_live_forecast_48h.json`` no existe aún, inicializa pronósticos en 0.0 / [].
- Si ``outputs/goes19_grid_piura.json`` no existe aún, inicializa ``tb=None`` y ``goes19_scan_utc=None``.
- Si ``outputs/piura_senamhi_live_snapshot.json`` no existe aún, inicializa ``conf='SIN_DATOS'``.

Cuando M3 genere los archivos en vivo, puede volver a ejecutar este script sin cambios de código
para poblar automáticamente el bundle H3.

Salidas:
- ``data/geo/h3/piura_h3_res6.geojson`` (lista para QGIS / inspección)
- ``outputs/piura_h3_res6_bundle.json`` (compacta para ``piura.html`` / Leaflet)

Nota de seguridad: no lee ni imprime ``.env`` ni credenciales.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import geopandas as gpd
import h3
import numpy as np
from shapely.geometry import Point
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parent.parent
OUT_GEO = ROOT / "data" / "geo" / "h3"
OUT_GEO.mkdir(parents=True, exist_ok=True)
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DISTRICTS_GEOJSON = ROOT / "data" / "geo" / "piura_65_distritos.geojson"
METADATA_JSON = ROOT / "data" / "geo" / "piura_units_metadata.json"

OPTIONAL_FC_JSON = OUT_DIR / "piura_live_forecast_48h.json"
OPTIONAL_GOES_GRID_JSON = OUT_DIR / "goes19_grid_piura.json"
OPTIONAL_SENAMHI_SNAP_JSON = OUT_DIR / "piura_senamhi_live_snapshot.json"
OPTIONAL_QC_REPORT_JSON = OUT_DIR / "piura_ema_qc_report.json"

OUT_H3_GEOJSON = OUT_GEO / "piura_h3_res6.geojson"
OUT_H3_BUNDLE = OUT_DIR / "piura_h3_res6_bundle.json"


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(math.sqrt(a))


def _load_json_optional(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception as exc:
        print(f"Aviso: no se pudo leer {path.name} ({exc}); se omite.")
        return None


def _load_excluded_stations() -> set[str]:
    qc = _load_json_optional(OPTIONAL_QC_REPORT_JSON)
    if not qc:
        return set()
    excluded: set[str] = set()
    for key in ("excluded_stations", "qc_excluded_stations"):
        vals = qc.get(key)
        if isinstance(vals, list):
            for item in vals:
                if isinstance(item, dict) and item.get("station_id") is not None:
                    excluded.add(str(item["station_id"]))
                elif isinstance(item, str):
                    excluded.add(item)
    stations = qc.get("stations")
    if isinstance(stations, list):
        for s in stations:
            if isinstance(s, dict) and str(s.get("decision", "")).upper() in ("EXCLUDE", "EXCLUIR", "REJECT"):
                sid = s.get("station_id") or s.get("stationId")
                if sid is not None:
                    excluded.add(str(sid))
    return excluded


def _extract_polygons(geom: Any) -> list[Any]:
    if geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom]
    if hasattr(geom, "geoms"):
        polys: list[Any] = []
        for g in geom.geoms:
            polys.extend(_extract_polygons(g))
        return polys
    return []


def main(res: int = 6) -> None:
    # 1. Cargar 65 distritos oficiales de Piura + metadata de unidades
    if not DISTRICTS_GEOJSON.exists() or not METADATA_JSON.exists():
        raise FileNotFoundError("Ejecuta primero src/build_piura_geo.py")

    d65 = gpd.read_file(DISTRICTS_GEOJSON).to_crs("EPSG:4326")
    if len(d65) != 65:
        raise ValueError(f"Esperados 65 distritos en {DISTRICTS_GEOJSON}, encontrados {len(d65)}")
    d65_union = d65.geometry.union_all()
    meta = json.loads(METADATA_JSON.read_text(encoding="utf-8"))

    # 2. Cargar entradas en vivo opcionales
    fc = _load_json_optional(OPTIONAL_FC_JSON)
    g19_grid = _load_json_optional(OPTIONAL_GOES_GRID_JSON)
    snap = _load_json_optional(OPTIONAL_SENAMHI_SNAP_JSON)
    excluded_stuck = _load_excluded_stations()

    fc_map: dict[str, dict[str, Any]] = {}
    series_map: dict[str, list[dict[str, Any]]] = {}
    labels_pet: list[str] = []
    n_blocks = 0
    ens_degraded = False
    fc_pts: list[dict[str, Any]] = []

    if fc is not None:
        fc_map = {str(r["id"]): r for r in fc.get("summary", []) if "id" in r}
        series_map = {str(r["id"]): r.get("blocks", []) for r in fc.get("series", []) if "id" in r}
        sample_blocks = next((b for b in series_map.values() if b), [])
        for blk in sample_blocks:
            t_str = str(blk.get("time_utc", ""))
            try:
                dt_utc = datetime.strptime(t_str, "%Y-%m-%dT%H:%M:%SZ")
                dt_pet = dt_utc - timedelta(hours=5)
                labels_pet.append(dt_pet.strftime("%d/%m %Hh"))
            except ValueError:
                labels_pet.append(t_str)
        n_blocks = len(sample_blocks)
        ens_degraded = bool(fc.get("ens_degraded", not fc.get("ens_fused", True)))

        for u in meta["districts"] + meta["quebradas"]:
            uid = str(u["id"])
            r = fc_map.get(uid)
            if not r:
                continue
            fc_pts.append(
                {
                    "id": uid,
                    "name": u["name"],
                    "lat": float(u["lat"]),
                    "lon": float(u["lon"]),
                    "elev_m": float(u.get("elev_m", 0.0)),
                    "p90": float(r["cum_p90_48h_mm"]) if r.get("cum_p90_48h_mm") is not None else None,
                    "p05": float(r.get("max_p_rain_05_pct", 0.0)),
                    "p20": float(r.get("max_p_heavy_20_pct", 0.0)),
                    "nwp": float(r["cum_nwp_48h_mm"]) if r.get("cum_nwp_48h_mm") is not None else 0.0,
                    "blocks": series_map.get(uid, []),
                }
            )

    # 3. Generar celdas H3 res. 6 cubriendo todo Piura + buffer leve de quebradas
    q_geoms = [Point(float(u["lon"]), float(u["lat"])).buffer(0.05) for u in meta["quebradas"]]
    target_area = unary_union([d65_union] + q_geoms)

    hex_ids: set[str] = set()
    for poly in _extract_polygons(target_area):
        outer = [(lat, lon) for lon, lat in poly.exterior.coords]
        holes = [[(lat, lon) for lon, lat in ring.coords] for ring in poly.interiors]
        h3_poly = h3.LatLngPoly(outer, *holes) if holes else h3.LatLngPoly(outer)
        hex_ids.update(h3.polygon_to_cells(h3_poly, res))

    # Asegurar cobertura de los 65 distritos (por si algún distrito minúsculo como Bellavista 2.2 km² no tiene centroide H3 dentro)
    for row in d65.itertuples(index=False):
        rp = row.geometry.representative_point()
        hex_ids.add(h3.latlng_to_cell(float(rp.y), float(rp.x), res))

    print(f"H3 res={res}: {len(hex_ids)} hexágonos cubriendo 65 distritos de Piura + {len(q_geoms)} cuencas/quebradas")

    # 4. Pre-indexar GOES-19 grid si está disponible
    g19_arr: np.ndarray | None = None
    g19_cell_vals: dict[str, list[float]] = {}
    g19_scan_utc: str | None = None
    if g19_grid is not None and g19_grid.get("points"):
        g19_pts = g19_grid["points"]  # [lon, lat, tb_c]
        g19_arr = np.array(g19_pts, dtype=float)
        g19_scan_utc = g19_grid.get("scan_start_utc")
        for lon, lat, tb_c in g19_pts:
            cid = h3.latlng_to_cell(float(lat), float(lon), res)
            g19_cell_vals.setdefault(cid, []).append(float(tb_c))

    # 5. Pre-indexar EMAs SENAMHI en vivo si están disponibles
    emas: list[dict[str, Any]] = []
    if snap is not None and isinstance(snap.get("stations"), list):
        for s in snap["stations"]:
            if str(s.get("stationId")) in excluded_stuck:
                continue
            if s.get("latitude") is None or s.get("longitude") is None or s.get("rain_mmh") is None:
                continue
            try:
                v = float(s["rain_mmh"])
                if math.isfinite(v) and v >= 0.0:
                    emas.append(s)
            except Exception:
                continue

    # 6. Pre-indexar distritos para asignación espacial de riesgo CENEPRED
    d65_records: list[dict[str, Any]] = []
    meta_by_id = {str(d["id"]): d for d in meta["districts"]}
    for row in d65.itertuples(index=False):
        rp = row.geometry.representative_point()
        ub = str(row.UBIGEO).zfill(6)
        v_inu = float(row.vriesg_inu)
        v_mm = float(row.vriesg_mm)
        er_norm = round(max(v_inu, v_mm) / 5.0, 2)
        d65_records.append(
            {
                "ubigeo": ub,
                "name": str(row.NOMBDIST),
                "province": str(row.NOMBPROV),
                "geom": row.geometry,
                "rep_lat": float(rp.y),
                "rep_lon": float(rp.x),
                "elev_m": float(meta_by_id.get(ub, {}).get("elev_m", 0.0)),
                "nriesg_inu": str(row.nriesg_inu),
                "vriesg_inu": round(v_inu, 2),
                "pc_inu": int(row.pc_inu),
                "nriesg_mm": str(row.nriesg_mm),
                "vriesg_mm": round(v_mm, 2),
                "pc_mm": int(row.pc_mm),
                "er": er_norm,
            }
        )

    features: list[dict[str, Any]] = []
    compact_hexes: list[dict[str, Any]] = []
    covered_ubigeos: set[str] = set()

    for cid in sorted(hex_ids):
        clat, clon = h3.cell_to_latlng(cid)
        boundary = h3.cell_to_boundary(cid)  # list of (lat, lon)
        ring_lonlat = [[round(lon, 4), round(lat, 4)] for lat, lon in boundary]
        ring_lonlat.append(ring_lonlat[0])

        pt = Point(clon, clat)
        matched = None
        for rec in d65_records:
            if rec["geom"].contains(pt):
                matched = rec
                break
        if matched is None:
            matched = min(
                d65_records,
                key=lambda rec: haversine_km(clat, clon, rec["rep_lat"], rec["rep_lon"]),
            )
        covered_ubigeos.add(matched["ubigeo"])

        label = matched["name"]
        ref_elev = matched["elev_m"]

        # Interpolación IDW de pronóstico (si está disponible)
        p90: float | None = 0.0
        p05 = 0.0
        p20 = 0.0
        nwp = 0.0
        series_3h: list[list[float]] = []

        if fc_pts:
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

            raw_p05_list: list[float] = []
            raw_p20_list: list[float] = []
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

            p05 = max(raw_p05_list) if raw_p05_list else 0.0
            p20 = max(raw_p20_list) if raw_p20_list else 0.0
            nwp = round(raw_nwp_sum, 2)
            if ens_degraded:
                p90 = None
            ref_elev = float(dists[0][1].get("elev_m", ref_elev))

        # GOES-19 Tb_min (°C) si está disponible
        tb_min: float | None = None
        if cid in g19_cell_vals:
            tb_min = round(float(min(g19_cell_vals[cid])), 1)
        elif g19_arr is not None and len(g19_arr) > 0:
            dists_g = (g19_arr[:, 0] - clon) ** 2 + (g19_arr[:, 1] - clat) ** 2
            tb_min = round(float(g19_arr[int(np.argmin(dists_g)), 2]), 1)

        # EMA SENAMHI más cercana (si hay snapshot en vivo)
        hex_degraded = fc_pts != [] and p90 is None
        if emas:
            em_d = [(haversine_km(clat, clon, float(e["latitude"]), float(e["longitude"])), e) for e in emas]
            em_d.sort(key=lambda x: x[0])
            near_d, near_e = em_d[0]
            ema_lbl = f"{near_e.get('name', near_e['stationId'])} ({near_d:.1f} km)"
            ema_pp = near_e.get("rain_mmh")
            ema_t = near_e.get("temp_c")
            ema_elev = float(near_e.get("altitude")) if near_e.get("altitude") is not None else None
            elev_gap = abs(ref_elev - ema_elev) if ema_elev is not None else None
            reasons = [f"EMA válida a {near_d:.1f} km"]
            if elev_gap is not None:
                reasons.append(f"Δalt {elev_gap:.0f} m")
            if hex_degraded:
                reasons.append("sin P90 48h en vecinos")
            if near_d > 35.0:
                conf_lvl = "BAJA"
            elif near_d <= 15.0 and (elev_gap is None or elev_gap <= 350.0) and not hex_degraded:
                conf_lvl = "ALTA"
            elif near_d <= 25.0 and (elev_gap is None or elev_gap <= 700.0) and not hex_degraded:
                conf_lvl = "MEDIA"
            else:
                conf_lvl = "BAJA"
            conf_r = ", ".join(reasons)
        else:
            ema_lbl, ema_pp, ema_t = "Sin EMA aún", None, None
            conf_lvl = "SIN_DATOS"
            conf_r = "baseline geométrico (sin snapshot SENAMHI en vivo)"

        base_props = {
            "h3": cid,
            "lbl": label,
            "p90": p90,
            "p05": p05,
            "p20": p20,
            "nwp": nwp,
            "tb": tb_min,
            "er": matched["er"],
            "pa": 0,
            "pu": 0,
            "ema": ema_lbl,
            "ema_pp": ema_pp,
            "ema_t": ema_t,
            "conf": conf_lvl,
            "conf_r": conf_r,
        }
        gj_props = {
            **base_props,
            "ubigeo": matched["ubigeo"],
            "province": matched["province"],
            "nriesg_inu": matched["nriesg_inu"],
            "vriesg_inu": matched["vriesg_inu"],
            "pc_inu": matched["pc_inu"],
            "nriesg_mm": matched["nriesg_mm"],
            "vriesg_mm": matched["vriesg_mm"],
            "pc_mm": matched["pc_mm"],
        }
        features.append(
            {
                "type": "Feature",
                "properties": gj_props,
                "geometry": {"type": "Polygon", "coordinates": [ring_lonlat]},
            }
        )
        compact_hexes.append(
            {
                **base_props,
                "b": [[round(lon, 4), round(lat, 4)] for lat, lon in boundary],
                "s": series_3h,
            }
        )

    OUT_H3_GEOJSON.write_text(
        json.dumps({"type": "FeatureCollection", "features": features}, ensure_ascii=False),
        encoding="utf-8",
    )

    bundle = {
        "resolution": res,
        "count": len(compact_hexes),
        "goes19_scan_utc": g19_scan_utc,
        "labels_pet": labels_pet,
        "ens_degraded": ens_degraded,
        "live_forecast_loaded": fc is not None,
        "goes19_loaded": g19_grid is not None,
        "senamhi_live_loaded": snap is not None,
        "conf_counts": {
            lvl: sum(1 for h in compact_hexes if h.get("conf") == lvl)
            for lvl in ("ALTA", "MEDIA", "BAJA", "SIN_DATOS")
        },
        "hexes": compact_hexes,
    }
    OUT_H3_BUNDLE.write_text(
        json.dumps(bundle, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )

    gj_kb = OUT_H3_GEOJSON.stat().st_size / 1024.0
    bundle_kb = OUT_H3_BUNDLE.stat().st_size / 1024.0
    print(f"OK: {len(compact_hexes)} hexágonos H3 res.{res} -> {OUT_H3_GEOJSON} ({gj_kb:.1f} KB) | bundle ({bundle_kb:.1f} KB)")
    print(f"  Distritos cubiertos: {len(covered_ubigeos)}/65")
    print(f"  Entradas en vivo: forecast={'SI' if fc else 'NO'}, goes19={'SI' if g19_grid else 'NO'}, senamhi={'SI' if snap else 'NO'}")
    print(f"  Riesgo er (normalizado 0.2..1.0): min={min(h['er'] for h in compact_hexes):.2f}, max={max(h['er'] for h in compact_hexes):.2f}")


if __name__ == "__main__":
    main(res=6)
