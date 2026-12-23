"""Geospatial backbone for Lima Metropolitana (43 districts) + Callao (7 districts)
and 18 critical upstream ravine/watershed catchments (quebradas aportantes).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import requests
from shapely.geometry import LineString, Point, shape
from shapely.ops import transform

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GEO_DIR = PROJECT_ROOT / "data" / "geo"
FULL_GEOJSON_PATH = GEO_DIR / "lima_callao_50_distritos_full.geojson"
SIMP_GEOJSON_PATH = GEO_DIR / "lima_callao_50_distritos.geojson"
UNITS_META_PATH = GEO_DIR / "units_68_metadata.json"

SENAMHI_WFS_DISTRICTS_URL = (
    "https://idesep.senamhi.gob.pe/geoserver/g_00_02/ows"
    "?service=WFS&version=1.0.0&request=GetFeature"
    "&typeName=g_00_02:00_02_004_03_000_000_0000_00_00"
    "&outputFormat=application/json"
    "&CQL_FILTER=idprov%20IN%20('1501','0701')"
)

# Simplified coastline polyline (lon, lat) running along Callao/Lima from Ancon to Pucusana
COASTLINE_COORDS = [
    (-77.22, -11.68),
    (-77.18, -11.77),
    (-77.16, -11.86),
    (-77.15, -11.95),
    (-77.16, -12.02),
    (-77.17, -12.07),
    (-77.11, -12.08),
    (-77.07, -12.10),
    (-77.04, -12.13),
    (-77.03, -12.17),
    (-77.01, -12.21),
    (-76.96, -12.25),
    (-76.90, -12.28),
    (-76.84, -12.34),
    (-76.81, -12.39),
    (-76.78, -12.46),
]

# 18 critical upstream catchments & quebradas (Regime B spillover & huaico initiation zones)
QUEBRADAS_APORTANTES: list[dict[str, Any]] = [
    # Rimac / Santa Eulalia / Huaycoloro system
    {
        "id": "Q01",
        "name": "Quebrada Huaycoloro Cabecera",
        "basin": "Rímac / Huaycoloro",
        "lat": -11.875,
        "lon": -76.815,
        "fallback_elev_m": 1850,
        "tau_dry_3h_mm": 8.0,
        "alpha_api": 0.14,
        "receptor_districts": ["SAN JUAN DE LURIGANCHO", "LURIGANCHO", "EL AGUSTINO", "RIMAC"],
    },
    {
        "id": "Q02",
        "name": "Quebradas Quirio y Pedregal",
        "basin": "Rímac",
        "lat": -11.922,
        "lon": -76.705,
        "fallback_elev_m": 1250,
        "tau_dry_3h_mm": 7.5,
        "alpha_api": 0.15,
        "receptor_districts": ["LURIGANCHO"],
    },
    {
        "id": "Q03",
        "name": "Quebradas Carossio, Libertad y California",
        "basin": "Rímac",
        "lat": -11.952,
        "lon": -76.685,
        "fallback_elev_m": 1300,
        "tau_dry_3h_mm": 7.5,
        "alpha_api": 0.15,
        "receptor_districts": ["LURIGANCHO", "CHACLACAYO"],
    },
    {
        "id": "Q04",
        "name": "Quebradas Los Cóndores y Huascarán",
        "basin": "Rímac",
        "lat": -11.985,
        "lon": -76.762,
        "fallback_elev_m": 1100,
        "tau_dry_3h_mm": 8.0,
        "alpha_api": 0.14,
        "receptor_districts": ["CHACLACAYO"],
    },
    {
        "id": "Q05",
        "name": "Subcuenca Santa Eulalia - Caroso",
        "basin": "Santa Eulalia / Rímac",
        "lat": -11.855,
        "lon": -76.630,
        "fallback_elev_m": 1650,
        "tau_dry_3h_mm": 9.0,
        "alpha_api": 0.14,
        "receptor_districts": ["LURIGANCHO", "CHACLACAYO"],
    },
    {
        "id": "Q06",
        "name": "Cuenca Rímac Medio - Matucana",
        "basin": "Rímac",
        "lat": -11.840,
        "lon": -76.385,
        "fallback_elev_m": 2400,
        "tau_dry_3h_mm": 11.0,
        "alpha_api": 0.16,
        "receptor_districts": ["LURIGANCHO", "CHACLACAYO", "ATE", "SANTA ANITA", "EL AGUSTINO", "LIMA"],
    },
    {
        "id": "Q07",
        "name": "Cuenca Rímac Alto - San Mateo",
        "basin": "Rímac",
        "lat": -11.760,
        "lon": -76.300,
        "fallback_elev_m": 3180,
        "tau_dry_3h_mm": 13.0,
        "alpha_api": 0.16,
        "receptor_districts": ["LURIGANCHO", "ATE", "LIMA", "SAN MARTIN DE PORRES", "CALLAO"],
    },
    {
        "id": "Q08",
        "name": "Quebrada Canto Grande Alta",
        "basin": "Rímac / Huaycoloro",
        "lat": -11.915,
        "lon": -76.955,
        "fallback_elev_m": 750,
        "tau_dry_3h_mm": 7.0,
        "alpha_api": 0.13,
        "receptor_districts": ["SAN JUAN DE LURIGANCHO"],
    },
    {
        "id": "Q09",
        "name": "Quebrada Huaycán / Pariachi",
        "basin": "Rímac",
        "lat": -12.022,
        "lon": -76.805,
        "fallback_elev_m": 780,
        "tau_dry_3h_mm": 7.5,
        "alpha_api": 0.14,
        "receptor_districts": ["ATE"],
    },
    # Chillon / Norte system
    {
        "id": "Q10",
        "name": "Quebrada Río Seco - Carabayllo/Huarangal",
        "basin": "Chillón",
        "lat": -11.775,
        "lon": -77.005,
        "fallback_elev_m": 680,
        "tau_dry_3h_mm": 7.5,
        "alpha_api": 0.14,
        "receptor_districts": ["CARABAYLLO", "PUENTE PIEDRA"],
    },
    {
        "id": "Q11",
        "name": "Cuenca Chillón Medio - Yangas/Quives",
        "basin": "Chillón",
        "lat": -11.665,
        "lon": -76.845,
        "fallback_elev_m": 1150,
        "tau_dry_3h_mm": 9.5,
        "alpha_api": 0.15,
        "receptor_districts": ["CARABAYLLO", "COMAS", "PUENTE PIEDRA", "LOS OLIVOS", "SAN MARTIN DE PORRES", "VENTANILLA"],
    },
    {
        "id": "Q12",
        "name": "Cuenca Chillón Alto - Canta",
        "basin": "Chillón",
        "lat": -11.468,
        "lon": -76.623,
        "fallback_elev_m": 2820,
        "tau_dry_3h_mm": 12.0,
        "alpha_api": 0.16,
        "receptor_districts": ["CARABAYLLO", "COMAS", "PUENTE PIEDRA"],
    },
    {
        "id": "Q13",
        "name": "Laderas Collique / Tahuantinsuyo",
        "basin": "Chillón / Intercuenca",
        "lat": -11.915,
        "lon": -77.015,
        "fallback_elev_m": 550,
        "tau_dry_3h_mm": 6.5,
        "alpha_api": 0.13,
        "receptor_districts": ["COMAS", "INDEPENDENCIA"],
    },
    # Lurin / Sur inter-basin quebradas
    {
        "id": "Q14",
        "name": "Cuenca Lurín Medio - Antioquía",
        "basin": "Lurín",
        "lat": -12.078,
        "lon": -76.510,
        "fallback_elev_m": 1550,
        "tau_dry_3h_mm": 10.0,
        "alpha_api": 0.15,
        "receptor_districts": ["CIENEGUILLA", "PACHACAMAC", "LURIN"],
    },
    {
        "id": "Q15",
        "name": "Quebrada Tinajas / Cieneguilla",
        "basin": "Lurín",
        "lat": -12.135,
        "lon": -76.745,
        "fallback_elev_m": 900,
        "tau_dry_3h_mm": 7.5,
        "alpha_api": 0.14,
        "receptor_districts": ["CIENEGUILLA", "PACHACAMAC"],
    },
    {
        "id": "Q16",
        "name": "Quebrada Manchay / La Molina",
        "basin": "Lurín / Intercuenca",
        "lat": -12.115,
        "lon": -76.865,
        "fallback_elev_m": 620,
        "tau_dry_3h_mm": 7.0,
        "alpha_api": 0.13,
        "receptor_districts": ["PACHACAMAC", "LA MOLINA", "VILLA MARIA DEL TRIUNFO"],
    },
    {
        "id": "Q17",
        "name": "Quebrada Malanche / Río Seco Punta Hermosa",
        "basin": "Intercuenca Sur",
        "lat": -12.215,
        "lon": -76.665,
        "fallback_elev_m": 1350,
        "tau_dry_3h_mm": 7.5,
        "alpha_api": 0.15,
        "receptor_districts": ["PUNTA HERMOSA", "PUNTA NEGRA"],
    },
    {
        "id": "Q18",
        "name": "Quebrada Cruz de Hueso / Chilca Norte",
        "basin": "Intercuenca Sur",
        "lat": -12.375,
        "lon": -76.705,
        "fallback_elev_m": 850,
        "tau_dry_3h_mm": 7.5,
        "alpha_api": 0.15,
        "receptor_districts": ["SAN BARTOLO", "SANTA MARIA DEL MAR", "PUCUSANA"],
    },
]


def normalize_name(s: str) -> str:
    """Uppercase accent-free normalization for reliable district matching."""
    repl = str.maketrans("ÁÉÍÓÚÜÑáéíóúüñ", "AEIOUUNAEIOUUN")
    return " ".join(s.strip().translate(repl).upper().split())


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def distance_to_coast_km(lat: float, lon: float) -> float:
    """Approximate distance in km to the simplified Lima-Callao coastline polyline."""
    line = LineString(COASTLINE_COORDS)
    pt = Point(lon, lat)
    # Closest point on coastline in lon/lat degrees -> haversine distance
    closest = line.interpolate(line.project(pt))
    return round(haversine_km(lat, lon, closest.y, closest.x), 2)


def round_coords(obj: Any, digits: int = 4) -> Any:
    if isinstance(obj, list):
        if obj and isinstance(obj[0], (int, float)):
            return [round(v, digits) for v in obj]
        return [round_coords(x, digits) for x in obj]
    return obj


def fetch_elevations(coords: list[tuple[float, float]]) -> list[float]:
    """Query Open-Meteo Elevation API (Copernicus DEM) in batches."""
    elevs: list[float] = []
    batch_size = 40
    for i in range(0, len(coords), batch_size):
        chunk = coords[i : i + batch_size]
        lats = ",".join(f"{c[0]:.4f}" for c in chunk)
        lons = ",".join(f"{c[1]:.4f}" for c in chunk)
        url = f"https://api.open-meteo.com/v1/elevation?latitude={lats}&longitude={lons}"
        resp = requests.get(url, timeout=20, headers={"User-Agent": "LimaRainMVP/1.0"})
        resp.raise_for_status()
        data = resp.json()
        elevs.extend([float(x) if x is not None else 0.0 for x in data.get("elevation", [])])
    return elevs


def build_geospatial_assets(force: bool = False) -> dict[str, Any]:
    GEO_DIR.mkdir(parents=True, exist_ok=True)
    if UNITS_META_PATH.exists() and SIMP_GEOJSON_PATH.exists() and not force:
        with open(UNITS_META_PATH, "r", encoding="utf-8") as f:
            return json.load(f)

    if not FULL_GEOJSON_PATH.exists() or force:
        print("[GEO] Descargando 50 polígonos oficiales de Lima Metropolitana y Callao desde SENAMHI IDESEP WFS...")
        resp = requests.get(
            SENAMHI_WFS_DISTRICTS_URL,
            timeout=45,
            headers={"User-Agent": "LimaRainMVP/1.0"},
        )
        resp.raise_for_status()
        raw_gj = resp.json()
        with open(FULL_GEOJSON_PATH, "w", encoding="utf-8") as f:
            json.dump(raw_gj, f, ensure_ascii=False)
    else:
        with open(FULL_GEOJSON_PATH, "r", encoding="utf-8") as f:
            raw_gj = json.load(f)

    features = raw_gj.get("features", [])
    print(f"[GEO] Polígonos cargados: {len(features)}")

    districts: list[dict[str, Any]] = []
    simp_features: list[dict[str, Any]] = []

    # Map normalized district name -> linked quebrada ids
    dist_to_quebradas: dict[str, list[str]] = {}
    for q in QUEBRADAS_APORTANTES:
        for dname in q["receptor_districts"]:
            nd = normalize_name(dname)
            dist_to_quebradas.setdefault(nd, []).append(q["id"])

    for feat in features:
        props = feat.get("properties", {})
        geom = shape(feat["geometry"])
        rep_pt = geom.representative_point()
        centroid = geom.centroid
        # Use centroid if inside polygon, else representative_point
        use_pt = centroid if geom.contains(centroid) else rep_pt

        iddist = str(props.get("iddist", ""))
        nombdist = str(props.get("nombdist", "")).strip()
        nombprov = str(props.get("nombprov", "")).strip()
        area_km = float(props.get("area_km") or 0.0)
        norm_name = normalize_name(nombdist)

        linked_qs = dist_to_quebradas.get(norm_name, [])
        dist_entry = {
            "id": iddist,
            "unit_type": "district",
            "name": nombdist.title(),
            "name_norm": norm_name,
            "province": "Callao" if props.get("idprov") == "0701" else "Lima",
            "area_km2": round(area_km, 2),
            "lat": round(use_pt.y, 4),
            "lon": round(use_pt.x, 4),
            "dist_coast_km": distance_to_coast_km(use_pt.y, use_pt.x),
            "linked_quebradas": linked_qs,
            "is_high_risk_quebrada_district": len(linked_qs) > 0,
        }
        districts.append(dist_entry)

        # Simplify geometry for compact SVG/HTML visualization (< 40 KB)
        sg = geom.simplify(0.0022, preserve_topology=True)
        # Convert to pure GeoJSON dict with rounded coords
        if sg.is_empty:
            sg = geom
        geom_dict = json.loads(json.dumps(sg.__geo_interface__))
        geom_dict["coordinates"] = round_coords(geom_dict["coordinates"], 4)
        simp_features.append(
            {
                "type": "Feature",
                "properties": {
                    "id": iddist,
                    "name": nombdist.title(),
                    "province": dist_entry["province"],
                },
                "geometry": geom_dict,
            }
        )

    districts.sort(key=lambda d: (d["province"], d["name"]))

    # Prepare quebradas
    quebradas: list[dict[str, Any]] = []
    for q in QUEBRADAS_APORTANTES:
        quebradas.append(
            {
                "id": q["id"],
                "unit_type": "quebrada",
                "name": q["name"],
                "basin": q["basin"],
                "lat": q["lat"],
                "lon": q["lon"],
                "dist_coast_km": distance_to_coast_km(q["lat"], q["lon"]),
                "tau_dry_3h_mm": q["tau_dry_3h_mm"],
                "alpha_api": q["alpha_api"],
                "receptor_districts": [normalize_name(x) for x in q["receptor_districts"]],
                "receptor_names_display": [x.title() for x in q["receptor_districts"]],
                "fallback_elev_m": q["fallback_elev_m"],
            }
        )

    # Fetch DEM elevations for all 68 points
    all_coords = [(d["lat"], d["lon"]) for d in districts] + [(q["lat"], q["lon"]) for q in quebradas]
    print(f"[GEO] Consultando elevaciones DEM (Open-Meteo) para {len(all_coords)} unidades...")
    try:
        elevs = fetch_elevations(all_coords)
        for i, d in enumerate(districts):
            d["elev_m"] = round(max(0.0, elevs[i]), 1)
        offset = len(districts)
        for j, q in enumerate(quebradas):
            ev = elevs[offset + j]
            q["elev_m"] = round(ev if ev > 50 else float(q["fallback_elev_m"]), 1)
    except Exception as exc:
        print(f"[GEO] Aviso: fallo elevación API ({exc}), usando aproximaciones locales.")
        for d in districts:
            d["elev_m"] = round(max(5.0, d["dist_coast_km"] * 15.0), 1)
        for q in quebradas:
            q["elev_m"] = float(q["fallback_elev_m"])

    # Clean fallback_elev_m key
    for q in quebradas:
        q.pop("fallback_elev_m", None)

    simp_gj = {"type": "FeatureCollection", "features": simp_features}
    with open(SIMP_GEOJSON_PATH, "w", encoding="utf-8") as f:
        json.dump(simp_gj, f, ensure_ascii=False, separators=(",", ":"))

    meta = {
        "n_districts": len(districts),
        "n_quebradas": len(quebradas),
        "source_polygons": "SENAMHI IDESEP WFS g_00_02:00_02_004_03_000_000_0000_00_00",
        "districts": districts,
        "quebradas": quebradas,
    }
    with open(UNITS_META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    size_kb = SIMP_GEOJSON_PATH.stat().st_size / 1024
    print(f"[GEO] Guardados {len(districts)} distritos ({size_kb:.1f} KB simplificado) y {len(quebradas)} quebradas.")
    return meta


if __name__ == "__main__":
    build_geospatial_assets(force=True)
