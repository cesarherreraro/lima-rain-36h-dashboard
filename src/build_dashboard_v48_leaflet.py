"""Genera el dashboard minimalista y profesional Lima-Rain 48h con:
- Mapa callejero SIN watermark/API-key (OpenStreetMap por defecto + Esri World Street / Topo / OSM HOT).
- Separación visual clara entre KPIs informativos (planos, tabular-nums) y controles interactivos
  (botones táctiles con estado activo/presionado unmistakable via aria-pressed="true", toggles en pill).
- UN SOLO hietograma dinámico de 48 h (16 bloques de 3 h, hora Perú) con alto contraste y análisis calculado.
- Avisos oficiales vigentes (SENAMHI) sin texto cortado a mitad de palabra.
- Anexo técnico colapsado (sin Ciclón Yaku) con chevron indicador y descargas directas CSV.
- Favicon SVG inline (cero 404 en consola).
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_HTML = Path(
    os.environ.get(
        "DASHBOARD_OUT_HTML",
        "/home/antigravity/.gemini/jetski/brain/v1/default/"
        "jetski_remote_agents_3p_devbox/22f89e2f-fbd6-4b5c-990f-1636f304cc86/"
        "lima_rain_36h_dashboard.html",
    )
)


def _clean_trunc(text: str, max_len: int = 240) -> str:
    s = " ".join((text or "").split())
    if len(s) <= max_len:
        return s
    cut = s[:max_len].rsplit(" ", 1)[0].rstrip(",;:")
    return cut + "…"


def main() -> None:
    snap = json.loads((ROOT / "outputs" / "senamhi_live_snapshot.json").read_text(encoding="utf-8"))
    fusion = json.loads((ROOT / "outputs" / "lima_risk_fusion_v12.json").read_text(encoding="utf-8"))
    g19 = json.loads((ROOT / "outputs" / "goes19_live_lima.json").read_text(encoding="utf-8"))
    g19_grid = json.loads((ROOT / "outputs" / "goes19_grid_lima.json").read_text(encoding="utf-8"))
    h3_bundle = json.loads((ROOT / "outputs" / "lima_h3_res7_bundle.json").read_text(encoding="utf-8"))
    fc = json.loads((ROOT / "outputs" / "live_forecast_36h_v12.json").read_text(encoding="utf-8"))
    meta = json.loads((ROOT / "data" / "geo" / "units_68_metadata.json").read_text(encoding="utf-8"))
    d50_gj = json.loads((ROOT / "data" / "geo" / "sigrid" / "lima_callao_riesgo_50d.geojson").read_text(encoding="utf-8"))
    pasos_gj = json.loads((ROOT / "data" / "geo" / "sigrid" / "lima_pasos_desnivel.geojson").read_text(encoding="utf-8"))
    puentes_gj = json.loads((ROOT / "data" / "geo" / "sigrid" / "lima_puentes_criticos.geojson").read_text(encoding="utf-8"))
    eris_pts = json.loads((ROOT / "data" / "geo" / "sigrid" / "lima_eris_muyalto_pts.json").read_text(encoding="utf-8"))

    with open(ROOT / "outputs" / "live_forecast_summary_v12.csv", encoding="utf-8") as f:
        v12_rows = list(csv.DictReader(f))

    fc_sum = {r["id"]: r for r in fc["summary"]}
    fc_ser = {r["id"]: r.get("blocks", []) for r in fc.get("series", [])}
    sample_blks = next((b for b in fc_ser.values() if b), [])
    horizon_h = len(sample_blks) * 3

    quebradas = []
    for q in meta["quebradas"]:
        r = fc_sum.get(q["id"], {})
        blks = fc_ser.get(q["id"], [])
        g_match = next((x for x in g19["quebradas_18"] if x["id"] == q["id"]), None)
        quebradas.append(
            {
                "id": q["id"],
                "name": q["name"],
                "lat": round(float(q["lat"]), 4),
                "lon": round(float(q["lon"]), 4),
                "elev": round(float(q.get("elev_m", 0)), 0),
                "alert": r.get("alert_v12", "VERDE"),
                "p05": float(r.get("max_p_rain_05_pct", 0)),
                "p20": float(r.get("max_p_heavy_20_pct", 0)),
                "p50_48": float(r["cum_p50_48h_mm"]) if r.get("cum_p50_48h_mm") is not None else None,
                "p90_48": float(r["cum_p90_48h_mm"]) if r.get("cum_p90_48h_mm") is not None else None,
                "p_tot_05_48": float(r["ens_prob_total_ge_05_48h"]) if r.get("ens_prob_total_ge_05_48h") is not None else None,
                "p_any_05_48": float(r["ens_prob_any_block_ge_05_48h"]) if r.get("ens_prob_any_block_ge_05_48h") is not None else None,
                "nwp_48": float(r.get("cum_nwp_48h_mm", r.get("cum_nwp_36h_mm") or 0)),
                "tb": g_match["tb_min_c"] if g_match else None,
                "s": [
                    [
                        round(float(b["p90"]), 2),
                        round(float(b["p50"]), 2),
                        round(float(b["nwp"]), 2),
                        round(float(b["p05"]) * 100, 1),
                        round(float(b["p20"]) * 100, 1),
                    ]
                    for b in blks
                ],
            }
        )

    dist_data = {}
    for u in meta["districts"]:
        r = fc_sum.get(u["id"], {})
        blks = fc_ser.get(u["id"], [])
        dist_data[u["id"]] = {
            "id": u["id"],
            "name": u["name"],
            "elev": round(float(u.get("elev_m", 0)), 0),
            "alert": r.get("alert_v12", "VERDE"),
            "p05": float(r.get("max_p_rain_05_pct", 0)),
            "p20": float(r.get("max_p_heavy_20_pct", 0)),
            "p50_48": float(r["cum_p50_48h_mm"]) if r.get("cum_p50_48h_mm") is not None else None,
            "p90_48": float(r["cum_p90_48h_mm"]) if r.get("cum_p90_48h_mm") is not None else None,
            "p_tot_05_48": float(r["ens_prob_total_ge_05_48h"]) if r.get("ens_prob_total_ge_05_48h") is not None else None,
            "p_any_05_48": float(r["ens_prob_any_block_ge_05_48h"]) if r.get("ens_prob_any_block_ge_05_48h") is not None else None,
            "nwp_48": float(r["cum_nwp_48h_mm"]) if r.get("cum_nwp_48h_mm") is not None else 0.0,
            "s": [
                [
                    round(float(b["p90"]), 2),
                    round(float(b["p50"]), 2),
                    round(float(b["nwp"]), 2),
                    round(float(b["p05"]) * 100, 1),
                    round(float(b["p20"]) * 100, 1),
                ]
                for b in blks
            ],
        }

    pasos = []
    for f in pasos_gj["features"]:
        c = f["geometry"]["coordinates"]
        p = f["properties"]
        pasos.append({"lon": round(c[0], 5), "lat": round(c[1], 5), "n": p.get("Bypass", "Bypass"), "d": p.get("Distrito", "")})

    puentes = []
    for f in puentes_gj["features"]:
        c = f["geometry"]["coordinates"]
        p = f["properties"]
        puentes.append({"lon": round(c[0], 5), "lat": round(c[1], 5), "n": p.get("nombre", "Puente"), "rio": p.get("rio", ""), "v": p.get("NIVEL_VUL", "Media")})

    ver_path = ROOT / "outputs" / "live_verification.json"
    live_ver = json.loads(ver_path.read_text(encoding="utf-8")) if ver_path.exists() else {}

    payload = {
        "model_version": fc.get("model_version", "v1.3-FCST"),
        "ens_fused": bool(fc.get("ens_fused", False)),
        "ens_degraded": bool(fc.get("ens_degraded", not fc.get("ens_fused", False))),
        "ens_members": int(fc.get("ens_members", 0) or 0),
        "units_total": int(fc.get("units_total", 68) or 68),
        "units_complete_48h": int(fc.get("units_complete_48h", 0) or 0),
        "nowcast_boosted": fc.get("nowcast_boosted_quebradas", []),
        "live_verification": live_ver,
        "horizon_h": horizon_h,
        "n_blocks": len(sample_blks),
        "window_start_utc": fc["forecast_window_start_utc"],
        "window_end_utc": fc["forecast_window_end_utc"],
        "window_end_exclusive_utc": fc.get("forecast_window_end_exclusive_utc") or fc["forecast_window_end_utc"],
        "generated_utc": fc["generated_utc"],
        "alert_counts": fc["alert_counts"],
        "labels_pet": h3_bundle.get("labels_pet", []),
        "block_times_utc": [b["time_utc"] for b in sample_blks],
        "d50_gj": d50_gj,
        "dist_data": dist_data,
        "quebradas": quebradas,
        "h3_hexes": h3_bundle["hexes"],
        "g19": {
            "scan_start_utc": g19["scan_start_utc"],
            "region": g19["region_stats"],
            "quebradas": g19["quebradas_18"],
            "pts": g19_grid["points"],
        },
        "emas": sorted(snap["stations"], key=lambda s: s.get("altitude") or 0),
        "pasos": pasos,
        "puentes": puentes,
        "eris_pts": eris_pts,
        "weather_warnings": [
            {
                "id": w.get("id"),
                "level": w.get("level"),
                "title": w.get("title"),
                "description": _clean_trunc(w.get("description") or "", 230),
            }
            for w in (snap["warnings"]["weather_active"] or [])
        ],
        "short_term_warnings": [{"id": w.get("id"), "title": w.get("title")} for w in (snap["warnings"]["short_term_active"] or [])],
        "hydro_warnings": [
            {
                "id": w.get("id"),
                "title": w.get("title"),
                "level": (w.get("level") or {}).get("name") if isinstance(w.get("level"), dict) else w.get("level"),
            }
            for w in (snap["warnings"]["hydro_active"] or [])
        ],
        "sigrid_top_dist": fusion["lima_callao_50_distritos"][:15],
        "sigrid_top_cuencas": fusion["cuencas_altas_top15"][:10],
        "v12_rows": v12_rows,
    }

    safe_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")

    html = f"""<!doctype html>
<html lang="es">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Lima-Rain {horizon_h}h · Pronóstico de Lluvias</title>
  <link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='8' fill='%230f172a'/%3E%3Cpath d='M16 6c4 6 7 9.5 7 13a7 7 0 11-14 0c0-3.5 3-7 7-13z' fill='%2338bdf8'/%3E%3C/svg%3E" />
  <script src="https://cdn.tailwindcss.com"></script>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" crossorigin="" />
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js" crossorigin=""></script>
  <style>
    :root {{
      --bg: #0b1220;
      --surface: #111a2b;
      --surface-soft: #0f1729;
      --line: #233047;
      --text: #eef2f7;
      --muted: #93a4bd;
      --accent: #38bdf8;
      --accent-ink: #071521;
    }}
    body {{
      background: var(--bg);
      color: var(--text);
      font-family: Inter, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}
    .tabular {{ font-variant-numeric: tabular-nums; }}

    /* Flat informational KPI surface — unmistakably NOT clickable */
    .kpi-box {{
      background: var(--surface-soft);
      border: 1px solid rgba(148, 163, 184, 0.14);
      border-radius: 0.625rem;
      cursor: default;
    }}
    .kpi-label {{
      font-size: 10px;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      color: var(--muted);
    }}
    .kpi-value {{
      font-size: 0.95rem;
      font-weight: 600;
      font-variant-numeric: tabular-nums;
      color: var(--text);
    }}

    /* Interactive focus buttons — clear button affordance + pressed state */
    .btn-chip {{
      display: inline-flex;
      align-items: center;
      gap: 0.35rem;
      min-height: 32px;
      padding: 0 0.7rem;
      font-size: 12px;
      font-weight: 500;
      border-radius: 0.5rem;
      border: 1px solid #364766;
      background: #172338;
      color: #dbe6f5;
      cursor: pointer;
      white-space: nowrap;
      transition: background 120ms ease, border-color 120ms ease, color 120ms ease, box-shadow 120ms ease;
    }}
    .btn-chip:hover {{
      background: #21324f;
      border-color: #5b75a1;
      color: #ffffff;
    }}
    .btn-chip:focus-visible {{
      outline: none;
      box-shadow: 0 0 0 2px #38bdf8;
    }}
    .btn-chip[aria-pressed="true"] {{
      background: #38bdf8;
      border-color: #7dd3fc;
      color: #06131f;
      font-weight: 600;
      box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.45), 0 4px 12px rgba(56, 189, 248, 0.25);
    }}

    /* Interactive layer toggles */
    .lyr-pill {{
      display: inline-flex;
      align-items: center;
      gap: 0.38rem;
      min-height: 30px;
      padding: 0 0.62rem;
      font-size: 11.5px;
      font-weight: 500;
      border-radius: 9999px;
      border: 1px solid #33435f;
      background: transparent;
      color: #93a4bd;
      cursor: pointer;
      white-space: nowrap;
      transition: all 120ms ease;
    }}
    .lyr-pill .dot {{
      width: 7px;
      height: 7px;
      border-radius: 9999px;
      background: #475569;
      transition: background 120ms ease;
    }}
    .lyr-pill:hover {{
      border-color: #6078a0;
      color: #e2e8f0;
    }}
    .lyr-pill[aria-pressed="true"] {{
      background: #1b2d47;
      border-color: #38bdf8;
      color: #f1f5f9;
    }}
    .lyr-pill[aria-pressed="true"] .dot {{
      background: var(--dot-color, #38bdf8);
    }}

    /* Primary/secondary action buttons (CSV downloads) */
    .btn-action {{
      display: inline-flex;
      align-items: center;
      gap: 0.4rem;
      min-height: 36px;
      padding: 0 0.85rem;
      font-size: 12px;
      font-weight: 500;
      border-radius: 0.5rem;
      border: 1px solid #3b4f73;
      background: #192840;
      color: #e2e8f0;
      cursor: pointer;
      transition: all 120ms ease;
    }}
    .btn-action:hover {{
      background: #233859;
      border-color: #38bdf8;
      color: #ffffff;
    }}

    /* Accordion chevron rotation */
    details[open] .chev {{ transform: rotate(90deg); }}
    .chev {{ transition: transform 160ms ease; }}
    summary::-webkit-details-marker {{ display: none; }}

    .leaflet-container {{ background: #e2e8f0; font-family: inherit; }}
    #map {{ height: 520px; width: 100%; border-radius: 0.75rem; z-index: 1; }}
    @media (min-width: 1024px) {{ #map {{ height: 560px; }} }}
    @media (max-width: 640px) {{ #map {{ height: 390px; }} }}

    /* Clean subtle scrollbars on mobile; wrap cleanly on desktop */
    .scroll-row {{
      display: flex;
      gap: 0.4rem;
      overflow-x: auto;
      padding-bottom: 2px;
      scrollbar-width: thin;
    }}
    @media (min-width: 640px) {{
      .scroll-row {{
        flex-wrap: wrap;
        overflow-x: visible;
      }}
    }}
    select.ctrl-select {{
      min-height: 34px;
      padding: 0 0.65rem;
      font-size: 12px;
      font-weight: 500;
      border-radius: 0.5rem;
      border: 1px solid #364766;
      background: #172338;
      color: #e6edf7;
      cursor: pointer;
    }}
    select.ctrl-select:focus-visible {{
      outline: none;
      box-shadow: 0 0 0 2px #38bdf8;
    }}
  </style>
</head>
<body class="min-h-screen antialiased">
  <div class="max-w-7xl mx-auto px-3 sm:px-5 py-4 space-y-4">
    <!-- Clean Minimal Header: Title left, flat KPI counters right -->
    <header class="rounded-xl border border-[#233047] bg-[#111a2b] px-4 py-3.5 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
      <div class="min-w-0">
        <div class="flex flex-wrap items-center gap-2">
          <h1 class="text-lg sm:text-xl font-semibold tracking-tight text-white">Lima-Rain {horizon_h}h</h1>
          <nav aria-label="Región" class="inline-flex items-center gap-1 rounded-lg border border-[#33435f] bg-[#0f1729] p-0.5 text-[11px] font-medium">
            <a href="index.html" aria-current="page" class="px-2 py-0.5 rounded-md border border-sky-400/40 bg-sky-400/15 text-sky-300">Lima</a>
            <a href="piura.html" class="px-2 py-0.5 rounded-md border border-transparent text-[#93a4bd] hover:text-white transition-colors">Piura</a>
          </nav>
          <span class="text-[11px] font-medium text-sky-300/90 uppercase tracking-wider">v1.4 · Tweedie regional · Ensamble 102m · Representatividad H3</span>
        </div>
        <p id="hdr-sub" class="text-xs text-[#93a4bd] mt-0.5 leading-snug"></p>
      </div>
      <!-- Read-only alert counts (flat inline KPIs, NOT button-like pills) -->
      <div id="hdr-alerts" class="flex items-center gap-4 text-xs shrink-0 border-t sm:border-t-0 pt-2 sm:pt-0 border-[#233047]"></div>
    </header>

    <!-- Main Workspace: Map (left) + Single Dynamic 48h Hyetogram (right) -->
    <div class="grid grid-cols-1 lg:grid-cols-12 gap-4 items-stretch">
      <section class="lg:col-span-7 rounded-xl border border-[#233047] bg-[#111a2b] p-3 sm:p-4 flex flex-col gap-3 min-w-0">
        <!-- Row 1: Dropdowns -->
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div class="flex flex-wrap items-center gap-2">
            <select id="basemap-sel" class="ctrl-select" aria-label="Mapa base">
              <option value="osm">Mapa: Calles (OpenStreetMap)</option>
              <option value="esri_street">Mapa: Calles (Esri Street)</option>
              <option value="esri_topo">Mapa: Relieve (Esri Topo)</option>
              <option value="osm_hot">Mapa: Urbano (OSM HOT)</option>
            </select>
            <select id="h3-mode" class="ctrl-select" aria-label="Variable en hexágonos H3">
              <option value="p90">H3: Lluvia P90 ({horizon_h}h)</option>
              <option value="tb">H3: GOES-19 Tb mín (°C)</option>
              <option value="eris">H3: Riesgo ERIS Muy Alto</option>
            </select>
          </div>
          <span class="text-[11px] text-[#93a4bd] hidden sm:inline">Clic en mapa → actualiza hietograma</span>
        </div>

        <!-- Row 2: Unmistakable interactive layer toggle pills -->
        <div class="scroll-row" role="group" aria-label="Capas del mapa">
          <button type="button" class="lyr-pill" data-layer="h3" aria-pressed="true" style="--dot-color:#34d399"><span class="dot"></span>H3 (873)</button>
          <button type="button" class="lyr-pill" data-layer="dist" aria-pressed="true" style="--dot-color:#94a3b8"><span class="dot"></span>Distritos</button>
          <button type="button" class="lyr-pill" data-layer="q" aria-pressed="true" style="--dot-color:#facc15"><span class="dot"></span>Quebradas</button>
          <button type="button" class="lyr-pill" data-layer="emas" aria-pressed="true" style="--dot-color:#22d3ee"><span class="dot"></span>EMAs</button>
          <button type="button" class="lyr-pill" data-layer="pasos" aria-pressed="false" style="--dot-color:#f59e0b"><span class="dot"></span>Bypasses</button>
          <button type="button" class="lyr-pill" data-layer="puentes" aria-pressed="false" style="--dot-color:#c084fc"><span class="dot"></span>Puentes</button>
          <button type="button" class="lyr-pill" data-layer="eris_pts" aria-pressed="false" style="--dot-color:#ef4444"><span class="dot"></span>ERIS Muy Alto (3,719)</button>
          <button type="button" class="lyr-pill" data-layer="g19" aria-pressed="false" style="--dot-color:#38bdf8"><span class="dot"></span>GOES-19 IR</button>
        </div>

        <!-- Map Canvas -->
        <div id="map" class="w-full shrink-0 lg:flex-1"></div>

        <!-- Row 3: Quick focus buttons with clear active state (scrolls cleanly on mobile) -->
        <div class="scroll-row items-center" role="group" aria-label="Accesos rápidos de enfoque">
          <span class="text-[11px] text-[#93a4bd] pr-1 shrink-0">Enfocar:</span>
          <button type="button" data-focus="lima" aria-pressed="false" class="btn-chip">Vista general</button>
          <button type="button" data-focus="Q12" aria-pressed="false" class="btn-chip">Canta</button>
          <button type="button" data-focus="Q06" aria-pressed="false" class="btn-chip">Matucana</button>
          <button type="button" data-focus="Q07" aria-pressed="false" class="btn-chip">San Mateo</button>
          <button type="button" data-focus="Q14" aria-pressed="false" class="btn-chip">Antioquía</button>
          <button type="button" data-focus="chosica" aria-pressed="false" class="btn-chip">Chosica</button>
          <button type="button" data-focus="centro" aria-pressed="false" class="btn-chip">Lima Centro</button>
        </div>
      </section>

      <!-- Single Dynamic 48h Hyetogram Inspector -->
      <aside class="lg:col-span-5 rounded-xl border border-[#233047] bg-[#111a2b] p-4 flex flex-col gap-3.5 min-w-0">
        <div id="insp-header" class="pb-3 border-b border-[#233047]"></div>
        <div id="insp-kpis" class="grid grid-cols-2 sm:grid-cols-4 gap-2"></div>

        <!-- A12: Interpretación ciudadana (antes del gráfico, lenguaje claro) -->
        <div id="citizen-card" class="rounded-lg border border-sky-500/30 bg-[#0d1729] p-3 space-y-2">
          <div class="flex flex-wrap items-center justify-between gap-2">
            <span class="text-[10.5px] font-semibold uppercase tracking-wider text-sky-300">Interpretación ciudadana</span>
            <div class="flex items-center gap-1" role="group" aria-label="Periodo de lectura ciudadana">
              <button type="button" class="btn-seg" data-cz-period="48h" aria-pressed="true">48 h</button>
              <button type="button" class="btn-seg" data-cz-period="hoy" aria-pressed="false">Hoy</button>
              <button type="button" class="btn-seg" data-cz-period="manana" aria-pressed="false">Mañana</button>
            </div>
          </div>
          <div id="citizen-body" class="text-xs text-[#dbe6f5] leading-relaxed space-y-1.5"></div>
        </div>

        <div class="space-y-2 flex-1 flex flex-col">
          <div class="flex flex-wrap items-center justify-between gap-2">
            <h3 class="text-[11px] font-semibold uppercase tracking-wider text-[#93a4bd]">
              Hietograma {horizon_h} h ({len(sample_blks)} × 3 h · PET)
            </h3>
            <div class="flex items-center gap-2.5 text-[11px] text-[#b4c2d6]">
              <span class="inline-flex items-center gap-1"><span class="w-2.5 h-2 rounded-sm inline-block border border-amber-400/80 bg-amber-400/30"></span>NWP</span>
              <span class="inline-flex items-center gap-1"><span class="w-2.5 h-2 rounded-sm inline-block bg-sky-400"></span>P90</span>
              <span class="inline-flex items-center gap-1"><span class="w-2.5 h-2 rounded-sm inline-block bg-blue-500"></span>P50</span>
            </div>
          </div>
          <p class="sm:hidden text-[10.5px] text-sky-300/80 text-center">← Desliza el gráfico para ver los 16 tramos →</p>
          <div class="rounded-lg border border-[#233047] bg-[#0a101d] p-2.5 overflow-x-auto">
            <svg id="hyeto-svg" viewBox="0 0 540 235" class="w-full h-auto block min-w-[430px]"></svg>
          </div>
          <details class="rounded-lg border border-[#233047] bg-[#0d1524] overflow-hidden">
            <summary class="cursor-pointer px-3 py-1.5 text-[11px] font-medium text-[#93a4bd] hover:text-white">Ver tabla accesible de los {len(sample_blks)} tramos (PET)</summary>
            <div class="overflow-x-auto max-h-48 overflow-y-auto px-3 pb-2">
              <table class="w-full text-[11px] border-collapse tabular" id="hyeto-table">
                <thead class="sticky top-0 bg-[#0d1524]">
                  <tr class="text-left text-[#93a4bd] border-b border-[#233047]">
                    <th class="py-1 pr-2">Tramo (PET)</th>
                    <th class="py-1 px-1.5 text-right">P(≥0.5)</th>
                    <th class="py-1 px-1.5 text-right">P50</th>
                    <th class="py-1 px-1.5 text-right">P90</th>
                    <th class="py-1 pl-1.5 text-right">NWP</th>
                  </tr>
                </thead>
                <tbody></tbody>
              </table>
            </div>
          </details>
          <p id="hyeto-note" class="text-[11px] text-[#93a4bd] leading-snug"></p>
        </div>

        <div id="hyeto-analysis" class="kpi-box p-3 text-xs leading-relaxed space-y-1"></div>
      </aside>
    </div>

    <!-- Active Official SENAMHI Warnings (immediately after Map + Hyetogram) -->
    <section class="rounded-xl border border-[#233047] bg-[#111a2b] p-4 space-y-3" id="avisos-card">
      <div class="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 pb-2.5 border-b border-[#233047]">
        <div>
          <h2 class="text-sm sm:text-base font-semibold text-white">Avisos oficiales vigentes · SENAMHI</h2>
          <p id="av-meta" class="text-xs text-[#93a4bd] mt-0.5"></p>
        </div>
        <!-- Read-only GOES-19 telemetry strip (flat, clearly informational) -->
        <div id="av-g19-strip" class="flex flex-wrap items-center gap-4 text-xs tabular"></div>
      </div>
      <div id="av-list" class="grid grid-cols-1 md:grid-cols-2 gap-2.5 text-xs"></div>
    </section>

    <!-- Collapsed Technical Appendix -->
    <details class="rounded-xl border border-[#233047] bg-[#111a2b] overflow-hidden" id="anexo-tecnico">
      <summary class="cursor-pointer select-none px-4 py-3.5 flex items-center justify-between gap-3 hover:bg-[#162238] transition-colors">
        <div class="flex items-center gap-2.5 min-w-0">
          <svg class="chev w-4 h-4 text-sky-400 shrink-0" viewBox="0 0 20 20" fill="currentColor"><path d="M7.293 14.707a1 1 0 010-1.414L10.586 10 7.293 6.707a1 1 0 011.414-1.414l4 4a1 1 0 010 1.414l-4 4a1 1 0 01-1.414 0z"/></svg>
          <div class="min-w-0">
            <span class="text-sm font-semibold text-white">Anexo técnico y descargas</span>
            <span class="block text-xs text-[#93a4bd] truncate">Ranking 68 unidades ({horizon_h}h) · EMAs en vivo · CENEPRED/SIGRID · GOES-19 por quebrada · CSV</span>
          </div>
        </div>
        <span id="anx-state" class="text-[11px] font-medium text-sky-300 shrink-0">Ver tablas</span>
      </summary>
      <div class="p-4 pt-3 border-t border-[#233047] space-y-5">
        <div class="flex flex-wrap items-center gap-2">
          <span class="text-xs text-[#93a4bd] mr-1">Exportar datos:</span>
          <button id="dl-v12" type="button" class="btn-action">↓ Pronóstico v1.4 (CSV)</button>
          <button id="dl-h3" type="button" class="btn-action">↓ 873 Hexágonos H3 (CSV)</button>
          <button id="dl-emas" type="button" class="btn-action">↓ EMAs en vivo (CSV)</button>
        </div>

        <div id="anx-ver-strip" class="rounded-lg border border-[#233047] bg-[#0d1524] p-3 text-xs text-[#93a4bd]"></div>

        <div class="rounded-lg border border-[#233047] p-3.5 space-y-2.5">
          <h3 class="kpi-label">Ranking v1.4-FCST (68 unidades · {horizon_h} h)</h3>
          <div class="overflow-x-auto max-h-72 overflow-y-auto">
            <table class="w-full text-xs border-collapse tabular" id="anx-rank-table">
              <thead class="sticky top-0 bg-[#111a2b]">
                <tr class="text-left text-[#93a4bd] border-b border-[#233047]">
                  <th class="py-1.5 pr-2">Territorio</th><th class="py-1.5 px-2">Tipo</th>
                  <th class="py-1.5 px-2 text-center">Alerta</th><th class="py-1.5 px-2 text-right">P(≥0.5)</th>
                  <th class="py-1.5 px-2 text-right">P(≥2.0)</th><th class="py-1.5 px-2 text-right">P90 {horizon_h}h</th><th class="py-1.5 pl-2 text-right">NWP {horizon_h}h</th>
                </tr>
              </thead>
              <tbody></tbody>
            </table>
          </div>
        </div>

        <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <div class="rounded-lg border border-[#233047] p-3.5">
            <h3 class="kpi-label mb-2">EMAs SENAMHI reportando en vivo</h3>
            <div class="overflow-x-auto max-h-64 overflow-y-auto">
              <table class="w-full text-xs border-collapse tabular" id="anx-emas-table">
                <thead class="sticky top-0 bg-[#111a2b]">
                  <tr class="text-left text-[#93a4bd] border-b border-[#233047]">
                    <th class="py-1.5 pr-2">Estación</th><th class="py-1.5 px-1.5 text-right">Alt.</th>
                    <th class="py-1.5 px-1.5 text-right">°C</th><th class="py-1.5 px-1.5 text-right">RH%</th>
                    <th class="py-1.5 px-1.5 text-right">mm/h</th><th class="py-1.5 pl-1.5 text-right">Río</th>
                  </tr>
                </thead>
                <tbody></tbody>
              </table>
            </div>
          </div>
          <div class="rounded-lg border border-[#233047] p-3.5">
            <h3 class="kpi-label mb-2">GOES-19 Banda 13 (~2 km) por quebrada</h3>
            <div class="overflow-x-auto max-h-64 overflow-y-auto">
              <table class="w-full text-xs border-collapse tabular" id="anx-g19-table">
                <thead class="sticky top-0 bg-[#111a2b]">
                  <tr class="text-left text-[#93a4bd] border-b border-[#233047]">
                    <th class="py-1.5 pr-2">Quebrada</th><th class="py-1.5 px-2 text-right">Tb mín °C</th><th class="py-1.5 px-2 text-right">ΔTb 30m</th><th class="py-1.5 pl-2 text-center">Estado</th>
                  </tr>
                </thead>
                <tbody></tbody>
              </table>
            </div>
          </div>
        </div>

        <div class="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <div class="rounded-lg border border-[#233047] p-3.5">
            <h3 class="kpi-label mb-2">CENEPRED / SIGRID · Top 15 Distritos Lima y Callao</h3>
            <div class="overflow-x-auto max-h-64 overflow-y-auto">
              <table class="w-full text-xs border-collapse tabular" id="anx-sig-dist">
                <thead class="sticky top-0 bg-[#111a2b]">
                  <tr class="text-left text-[#93a4bd] border-b border-[#233047]">
                    <th class="py-1.5 pr-2">Distrito</th><th class="py-1.5 px-1.5 text-center">Inund.</th>
                    <th class="py-1.5 px-1.5 text-center">Huaico</th><th class="py-1.5 pl-1.5 text-right">Pob. ERIS MA</th>
                  </tr>
                </thead>
                <tbody></tbody>
              </table>
            </div>
          </div>
          <div class="rounded-lg border border-[#233047] p-3.5">
            <h3 class="kpi-label mb-2">CENEPRED / SIGRID · Top 10 Cuencas Altas</h3>
            <div class="overflow-x-auto max-h-64 overflow-y-auto">
              <table class="w-full text-xs border-collapse tabular" id="anx-sig-cuen">
                <thead class="sticky top-0 bg-[#111a2b]">
                  <tr class="text-left text-[#93a4bd] border-b border-[#233047]">
                    <th class="py-1.5 pr-2">Distrito</th><th class="py-1.5 px-1.5 text-right">Score</th>
                    <th class="py-1.5 px-1.5 text-right">Pob. Exp.</th><th class="py-1.5 pl-1.5 text-right">PC</th>
                  </tr>
                </thead>
                <tbody></tbody>
              </table>
            </div>
          </div>
        </div>
      </div>
    </details>

    <footer class="text-[11px] text-[#7c8da8] pb-4 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-1">
      <span>Lima-Rain {horizon_h}h · Fuentes: SENAMHI (API v1.4.0), NOAA GOES-19, CENEPRED/SIGRID, Open-Meteo (ECMWF IFS/GFS).</span>
      <span>Prototipo técnico-académico; no reemplaza alertas oficiales SENAMHI / COEN-INDECI.</span>
    </footer>
  </div>

  <script>
    const D = {safe_json};
    (function() {{
      const fmt = (v, d = 1) => (v === null || v === undefined || Number.isNaN(Number(v))) ? '—' : Number(v).toFixed(d);
      const alertCol = a => a === 'ROJO' ? '#ef4444' : (a === 'NARANJA' ? '#f97316' : (a === 'AMARILLO' ? '#facc15' : '#10b981'));
      const colorP90 = v => v >= 12 ? '#dc2626' : (v >= 6 ? '#f97316' : (v >= 2.5 ? '#facc15' : (v >= 1 ? '#38bdf8' : (v >= 0.3 ? '#0ea5e9' : '#64748b'))));
      const colorTb = t => t <= -40 ? '#dc2626' : (t <= -28 ? '#f97316' : (t <= -10 ? '#a855f7' : (t <= 0 ? '#38bdf8' : (t <= 10 ? '#0284c7' : 'transparent'))));
      const colorEris = n => n >= 60 ? '#b91c1c' : (n >= 30 ? '#ef4444' : (n >= 10 ? '#f97316' : (n >= 1 ? '#facc15' : 'transparent')));

      const fmtPET = (iso) => {{
        if (!iso) return '—';
        const d = new Date(iso);
        if (Number.isNaN(d.getTime())) return String(iso);
        return new Intl.DateTimeFormat('es-PE', {{
          timeZone: 'America/Lima',
          day: '2-digit',
          month: 'short',
          hour: '2-digit',
          minute: '2-digit',
          hour12: false,
        }}).format(d).replace('.', '') + ' PET';
      }};

      // Header metadata + flat read-only alert KPIs (hora local Perú)
      document.getElementById('hdr-sub').textContent =
        `${{fmtPET(D.window_start_utc)}} → ${{fmtPET(D.window_end_exclusive_utc || D.window_end_utc)}} (${{D.horizon_h}} h) · Actualizado ${{fmtPET(D.generated_utc)}}`;
      const ha = document.getElementById('hdr-alerts');
      ['ROJO', 'NARANJA', 'AMARILLO', 'VERDE'].forEach(k => {{
        const c = (D.alert_counts || {{}})[k] || 0;
        if (k === 'ROJO' && c === 0) return;
        ha.innerHTML += `<div class="text-right sm:text-left"><div class="kpi-label">${{k}}</div><div class="text-sm font-semibold tabular" style="color:${{alertCol(k)}}">${{c}}</div></div>`;
      }});

      // Avisos + flat read-only GOES-19 telemetry strip (hora local Perú)
      document.getElementById('av-meta').textContent =
        `${{D.emas.length}} EMAs en vivo · GOES-19 Banda 13: ${{fmtPET(D.g19.scan_start_utc)}}`;
      document.getElementById('av-g19-strip').innerHTML =
        `<div><div class="kpi-label">Estado GOES-19</div><div class="text-xs font-semibold text-sky-300">${{D.g19.region.overall_status.replaceAll('_',' ')}}</div></div>` +
        `<div><div class="kpi-label">Tb mín</div><div class="text-xs font-semibold text-white">${{D.g19.region.tb_min_c}} °C</div></div>` +
        `<div><div class="kpi-label">Conv. &lt;245 K</div><div class="text-xs font-semibold text-white">${{D.g19.region.pct_convective_mod_lt_245K}}%</div></div>`;

      const avList = document.getElementById('av-list');
      (D.weather_warnings || []).forEach(w => {{
        const lvl = Number(w.level);
        const cls = lvl >= 4 ? 'border-l-red-500 bg-red-500/[0.06] text-red-100' : (lvl === 3 ? 'border-l-orange-500 bg-orange-500/[0.06] text-orange-100' : 'border-l-yellow-400 bg-yellow-400/[0.06] text-yellow-100');
        avList.innerHTML += `<div class="rounded-lg border border-[#233047] border-l-4 p-3 ${{cls}}"><div class="font-semibold">Nivel ${{w.level}} · ${{w.title}}</div><div class="text-[11.5px] opacity-85 mt-1 leading-relaxed">${{w.description}}</div></div>`;
      }});
      (D.short_term_warnings || []).forEach(w => {{
        avList.innerHTML += `<div class="rounded-lg border border-[#233047] border-l-4 border-l-amber-400 bg-amber-400/[0.06] text-amber-100 p-3"><div class="font-semibold">Corto Plazo · ${{w.title}}</div></div>`;
      }});
      (D.hydro_warnings || []).forEach(w => {{
        avList.innerHTML += `<div class="rounded-lg border border-[#233047] border-l-4 border-l-sky-400 bg-sky-400/[0.06] text-sky-100 p-3"><div class="font-semibold">Hidrológico (${{w.level || 'Vigente'}}) · ${{w.title}}</div></div>`;
      }});

      // Accordion state text
      const anx = document.getElementById('anexo-tecnico');
      const anxLbl = document.getElementById('anx-state');
      anx.addEventListener('toggle', () => {{ anxLbl.textContent = anx.open ? 'Ocultar tablas' : 'Ver tablas'; }});

      // Focus button active state helper
      function setActiveFocus(key) {{
        document.querySelectorAll('.btn-chip[data-focus]').forEach(b => {{
          b.setAttribute('aria-pressed', b.dataset.focus === key ? 'true' : 'false');
        }});
      }}

      // Unified 48h Hyetogram + Strictly Calculated Analysis
      function renderUnified(obj) {{
        const dotColor = obj.kind === 'Hexágono H3' ? '#34d399' : (obj.kind === 'Quebrada' ? '#facc15' : '#38bdf8');
        document.getElementById('insp-header').innerHTML =
          `<div class="flex items-start justify-between gap-2">` +
          `<div class="min-w-0"><div class="text-[10.5px] uppercase tracking-wider font-semibold" style="color:${{dotColor}}">● ${{obj.kind}}</div>` +
          `<h2 class="text-base font-semibold text-white truncate mt-0.5">${{obj.title}}</h2>` +
          `<p class="text-xs text-[#93a4bd] mt-0.5">${{obj.subtitle}}</p></div></div>`;

        document.getElementById('insp-kpis').innerHTML =
          obj.kpis.map(([l, v]) => `<div class="kpi-box p-2 text-center"><div class="kpi-label">${{l}}</div><div class="kpi-value mt-0.5">${{v}}</div></div>`).join('');

        const svg = document.getElementById('hyeto-svg');
        const series = obj.s || [];
        const labels = D.labels_pet || [];
        const W = 540, H = 235, padL = 36, padR = 12, padT = 18, padB = 46;
        const iW = W - padL - padR, iH = H - padT - padB;
        let maxV = 1.0;
        series.forEach(([p90, p50, nwp]) => {{ maxV = Math.max(maxV, p90, p50, nwp); }});
        maxV *= 1.18;

        let out = '';
        for (let i = 0; i <= 4; i++) {{
          const val = (maxV * i) / 4;
          const y = padT + iH - (val / maxV) * iH;
          out += `<line x1="${{padL}}" y1="${{y.toFixed(1)}}" x2="${{W - padR}}" y2="${{y.toFixed(1)}}" stroke="#334155" stroke-opacity="0.55" stroke-dasharray="3 3" />`;
          out += `<text x="${{padL - 5}}" y="${{(y + 3.5).toFixed(1)}}" fill="#cbd5e1" font-size="9" text-anchor="end">${{val.toFixed(val >= 5 ? 0 : 1)}}</text>`;
        }}
        const n = Math.max(series.length, 1);
        const slot = iW / n;
        const bw = slot * 0.56;
        series.forEach(([p90, p50, nwp, p05], i) => {{
          const cx = padL + i * slot + slot / 2;
          const hn = (nwp / maxV) * iH, h90 = (p90 / maxV) * iH, h50 = (p50 / maxV) * iH;
          // NWP raw background bar with clearer amber outline
          out += `<rect x="${{(cx - slot * 0.37).toFixed(1)}}" y="${{(padT + iH - hn).toFixed(1)}}" width="${{(slot * 0.74).toFixed(1)}}" height="${{Math.max(0, hn).toFixed(1)}}" rx="1.5" fill="#fbbf24" fill-opacity="0.22" stroke="#fbbf24" stroke-opacity="0.55" stroke-width="0.7" />`;
          // v1.2 P90 bar
          out += `<rect x="${{(cx - bw / 2).toFixed(1)}}" y="${{(padT + iH - h90).toFixed(1)}}" width="${{bw.toFixed(1)}}" height="${{Math.max(0, h90).toFixed(1)}}" rx="1.5" fill="${{colorP90(p90)}}" fill-opacity="0.95" />`;
          // v1.2 P50 bar
          if (h50 > 0.6) out += `<rect x="${{(cx - bw * 0.28).toFixed(1)}}" y="${{(padT + iH - h50).toFixed(1)}}" width="${{(bw * 0.56).toFixed(1)}}" height="${{h50.toFixed(1)}}" rx="1" fill="#3b82f6" />`;

          const tp = (labels[i] || `B${{i+1}}`).split(' ');
          if (i % 2 === 0 || n <= 12) {{
            out += `<text x="${{cx.toFixed(1)}}" y="${{padT + iH + 13}}" fill="#e2e8f0" font-size="8.5" text-anchor="middle">${{tp[1] || tp[0]}}</text>`;
            out += `<text x="${{cx.toFixed(1)}}" y="${{padT + iH + 24}}" fill="#94a3b8" font-size="8" text-anchor="middle">${{tp[0] || ''}}</text>`;
          }}
          out += `<text x="${{cx.toFixed(1)}}" y="${{padT + iH + 37}}" fill="${{p05 >= 30 ? '#fde047' : '#cbd5e1'}}" font-size="8.2" font-weight="${{p05 >= 30 ? '600' : '400'}}" text-anchor="middle">${{Math.round(p05)}}%</text>`;
        }});
        out += `<text x="${{padL - 5}}" y="${{padT + iH + 37}}" fill="#94a3b8" font-size="8" text-anchor="end">P≥.5</text>`;
        svg.innerHTML = out;
        document.getElementById('hyeto-note').textContent = obj.note || '';

        // Strictly calculated analysis (A03: NO sum of marginal P90s; reuse card NWP total!)
        const p90 = series.map(x => x[0]), p50 = series.map(x => x[1]), nwp = series.map(x => x[2]), p05 = series.map(x => x[3]), p20 = series.map(x => x[4]);
        const sumNwp = (obj.nwp_cum != null && !Number.isNaN(Number(obj.nwp_cum))) ? Number(obj.nwp_cum) : nwp.reduce((a, b) => a + b, 0);
        const max90 = Math.max(...p90, 0), pk = p90.indexOf(max90);
        const max05 = Math.max(...p05, 0), max20 = Math.max(...p20, 0);
        const p90Cum = (obj.p90_cum != null && !Number.isNaN(Number(obj.p90_cum))) ? Number(obj.p90_cum) : null;
        const bullets = [];
        if (max90 < 0.2 && max05 < 5.0) {{
          bullets.push(`• <b>Sin señal significativa (${{D.horizon_h}} h):</b> todos los bloques bajo <code>0.2 mm/3h</code> (máx. <code>${{max90.toFixed(2)}} mm/3h</code>) y <code>5%</code> (máx. <code>${{max05.toFixed(1)}}%</code>).`);
        }} else {{
          const srcLbl = obj.is_idw ? 'interpolado IDW desde 68 unidades' : 'ensamble validado 48/48 h';
          const cumTxt = p90Cum != null ? `<code>${{p90Cum.toFixed(2)}} mm</code> (${{srcLbl}})` : `<code>N/D (modo degradado / cobertura incompleta)</code>`;
          bullets.push(`• <b>Pico 3 h:</b> <b>${{labels[pk] || 'B'+(pk+1)}}</b> con <code>${{max90.toFixed(2)}} mm/3h</code> (P90 marginal del bloque). <b>Acumulado P90 ${{D.horizon_h}} h:</b> ${{cumTxt}}.`);
          if (p50.length > pk) bullets.push(`• <b>Dispersión en el pico:</b> P90 − P50 = <code>${{Math.max(0, max90 - p50[pk]).toFixed(2)}} mm/3h</code> (P50 = <code>${{p50[pk].toFixed(2)}} mm/3h</code>).`);
          const n20 = p05.filter(v => v >= 20).length, nH = p20.filter(v => v >= 10).length;
          bullets.push(`• <b>Persistencia:</b> <b>${{n20}}</b>/${{p05.length}} bloques con P(≥0.5) ≥ 20% (máx. <code>${{max05.toFixed(1)}}%</code>)` + (nH > 0 ? `; <b>${{nH}}</b> con P(≥2.0) ≥ 10% (máx. <code>${{max20.toFixed(1)}}%</code>).` : '.'));
        }}
        if (sumNwp > 0.05 && p90Cum != null) {{
          const diff = ((p90Cum - sumNwp) / sumNwp) * 100, ratio = p90Cum / sumNwp;
          bullets.push(`• <b>Vs. NWP crudo (${{D.horizon_h}} h):</b> <code>${{p90Cum.toFixed(2)}}</code> vs <code>${{sumNwp.toFixed(2)}} mm</code> (${{diff >= 0 ? '+' : ''}}${{diff.toFixed(0)}}%, <code>×${{ratio.toFixed(2)}}</code>).`);
        }} else if (sumNwp > 0.05) {{
          bullets.push(`• <b>NWP crudo (${{D.horizon_h}} h):</b> <code>${{sumNwp.toFixed(2)}} mm</code> (P90 acumulado N/D sin ensamble completo).`);
        }}
        if (obj.tb !== null && obj.tb !== undefined && !Number.isNaN(Number(obj.tb))) {{
          const t = Number(obj.tb);
          const cls = t <= -48 ? 'convección profunda' : (t <= -28 ? 'convección moderada' : (t <= -8 ? 'nubosidad alta' : 'despejado / nube baja'));
          bullets.push(`• <b>GOES-19 (~2 km):</b> Tb mín = <code>${{t.toFixed(1)}} °C</code> (${{cls}}).`);
        }}
        document.getElementById('hyeto-analysis').innerHTML =
          `<div class="kpi-label mb-1">Análisis calculado del gráfico</div>` + bullets.join('<br>');

        // Populate accessible 16-row table
        const htBody = document.querySelector('#hyeto-table tbody');
        if (htBody) {{
          htBody.innerHTML = series.map((x, idx) => {{
            const tIso = (D.block_times_utc || [])[idx];
            let winLbl = labels[idx] || `B${{idx+1}}`;
            if (tIso) {{
              const d0 = new Date(tIso);
              const d1 = new Date(d0.getTime() + 3*3600000);
              const crosses = petDateFmt.format(d0) !== petDateFmt.format(d1);
              winLbl = crosses
                ? `${{fmtPET(tIso).replace(' PET', '')}} → ${{fmtPET(d1.toISOString())}}`
                : `${{fmtPET(tIso).replace(' PET', '')}} → ${{petHourFmt.format(d1)}} PET`;
            }}
            return `<tr class="border-b border-[#1c283d]"><td class="py-1 pr-2 whitespace-nowrap">${{winLbl}}</td><td class="py-1 px-1.5 text-right">${{x[3].toFixed(1)}}%</td><td class="py-1 px-1.5 text-right">${{x[1].toFixed(2)}}</td><td class="py-1 px-1.5 text-right">${{x[0].toFixed(2)}}</td><td class="py-1 pl-1.5 text-right">${{x[2].toFixed(2)}}</td></tr>`;
          }}).join('');
        }}
        lastUnifiedObj = obj;
        renderCitizenSummary(obj, czPeriod);
      }}

      let czPeriod = '48h';
      let lastUnifiedObj = null;
      const petDateFmt = new Intl.DateTimeFormat('en-CA', {{ timeZone: 'America/Lima', year: 'numeric', month: '2-digit', day: '2-digit' }});
      const petHourFmt = new Intl.DateTimeFormat('es-PE', {{ timeZone: 'America/Lima', hour: '2-digit', minute: '2-digit', hour12: false }});
      const petDayLabel = new Intl.DateTimeFormat('es-PE', {{ timeZone: 'America/Lima', weekday: 'long', day: 'numeric', month: 'long' }});
      function fmtRangePET(startIso) {{
        const d0 = new Date(startIso);
        const d1 = new Date(d0.getTime() + 3 * 3600000);
        const crosses = petDateFmt.format(d0) !== petDateFmt.format(d1);
        return `${{petHourFmt.format(d0)}} a ${{petHourFmt.format(d1)}}${{crosses ? ' (cruza medianoche)' : ''}}`;
      }}
      function renderCitizenSummary(obj, period) {{
        const el = document.getElementById('citizen-body');
        if (!el || !obj) return;
        const times = D.block_times_utc || [];
        const series = obj.s || [];
        const refNow = new Date(D.generated_utc || Date.now());
        const todayStr = petDateFmt.format(refNow);
        const tomDate = new Date(refNow.getTime() + 24 * 3600000);
        const tomStr = petDateFmt.format(tomDate);
        const rows = series.map((x, idx) => {{
          const tIso = times[idx];
          const dt = tIso ? new Date(tIso) : null;
          const dStr = dt ? petDateFmt.format(dt) : '';
          return {{ idx, tIso, dStr, p90: x[0], p50: x[1], nwp: x[2], p05: x[3], p20: x[4] }};
        }});
        let sel = rows;
        let perLbl = `próximas ${{D.horizon_h}} horas`;
        if (period === 'hoy') {{
          sel = rows.filter(r => r.dStr === todayStr);
          perLbl = `hoy (${{petDayLabel.format(refNow)}})`;
        }} else if (period === 'manana') {{
          sel = rows.filter(r => r.dStr === tomStr);
          perLbl = `mañana (${{petDayLabel.format(tomDate)}})`;
        }}
        if (!sel.length) {{
          el.innerHTML = `<p class="text-[#93a4bd]">Sin tramos completos de 3 h para ${{perLbl}} en esta emisión.</p>`;
          return;
        }}
        const maxP = Math.max(...sel.map(r => r.p05));
        const tied = sel.filter(r => Math.abs(r.p05 - maxP) < 0.05);
        const tiedTxt = tied.slice(0, 3).map(r => r.tIso ? fmtRangePET(r.tIso) : `B${{r.idx+1}}`).join(' y ');
        const lvlWord = maxP >= 50 ? 'probabilidad alta' : (maxP >= 25 ? 'probabilidad moderada' : (maxP >= 10 ? 'probabilidad baja' : 'poca probabilidad'));
        const partNote = (period !== '48h' && sel.length < 8) ? ` <span class="text-[#93a4bd]">(${{sel.length * 3}} h disponibles en este día).</span>` : '';
        const rainLine = `<p><b>${{obj.title}} · ${{perLbl}}:</b> El modelo estima <b>${{lvlWord}}</b> de alcanzar 0,5 mm en cada tramo de 3 h (máximo <b>${{maxP.toFixed(1)}}%</b>${{tied.length > 1 ? ` en ${{tied.length}} tramos:` : ''}} de <b>${{tiedTxt}}</b>).${{partNote}} Puede haber garúa por debajo de ese umbral.</p>`;

        // Amount line: use same-source ensemble P50/P90 for 48h direct units; clearly label interpolated H3 or partial days
        let amtLine = '';
        if (period === '48h') {{
          if (obj.p50_cum != null && obj.p90_cum != null && !obj.is_idw) {{
            amtLine = `<p><b>¿Cuánto podría acumularse en 48 h?</b> Estimación central del ensamble (P50): <b>${{obj.p50_cum.toFixed(2)}} mm</b>; escenario más lluvioso (P90): <b>${{obj.p90_cum.toFixed(2)}} mm</b>. No es un máximo físico ni una garantía.</p>`;
          }} else if (obj.p90_cum != null && obj.is_idw) {{
            amtLine = `<p><b>¿Cuánto podría acumularse en 48 h?</b> Escenario lluvioso estimado (P90 interpolado IDW): <b>${{obj.p90_cum.toFixed(2)}} mm</b>. <span class="text-[#93a4bd]">Valor zonal interpolado; la cantidad es incierta.</span></p>`;
          }} else {{
            amtLine = `<p><b>¿Cuánto podría acumularse en 48 h?</b> <b>N/D</b> (ensamble incompleto o en modo degradado).</p>`;
          }}
        }} else {{
          const maxBlk90 = Math.max(...sel.map(r => r.p90));
          const maxBlkPk = sel.find(r => r.p90 === maxBlk90);
          amtLine = `<p><b>Tramo con mayor lámina estimada:</b> ${{maxBlkPk && maxBlkPk.tIso ? fmtRangePET(maxBlkPk.tIso) : '—'}} (P90 por bloque: <b>${{maxBlk90.toFixed(2)}} mm/3h</b>). <span class="text-[#93a4bd]">Los acumulados diarios exactos requieren las horas originales.</span></p>`;
        }}

        // A13 cumulative probability line (48h)
        let prob48Line = '';
        if (obj.p_tot_05_48 != null && !obj.is_idw) {{
          const pt = (obj.p_tot_05_48 * 100).toFixed(0);
          const pa = obj.p_any_05_48 != null ? (obj.p_any_05_48 * 100).toFixed(0) : null;
          prob48Line = `<p><b>Probabilidad en las 48 h completas:</b> <b>${{pt}}%</b> de acumular ≥ 0,5 mm en total` + (pa != null ? ` · <b>${{pa}}%</b> de que algún tramo de 3 h alcance ≥ 0,5 mm` : '') + ` <span class="text-[#93a4bd]">(frecuencia bruta del ensamble 102m, experimental).</span></p>`;
        }} else {{
          prob48Line = `<p><b>Probabilidad para las 48 h completas:</b> <span class="text-[#93a4bd]">${{obj.is_idw ? 'Aún sin dato zonal propio (consulta el distrito o quebrada directa).' : 'N/D en esta emisión.'}}</span></p>`;
        }}
        const metaLine = `<p class="text-[10.5px] text-[#93a4bd]">Actualizado ${{fmtPET(D.generated_utc)}} (hora de Lima) · ${{obj.is_idw ? 'Valor zonal interpolado' : 'Pronóstico directo'}} · Estimación experimental complementaria a SENAMHI.</p>`;
        el.innerHTML = rainLine + amtLine + prob48Line + metaLine;
      }}
      document.querySelectorAll('[data-cz-period]').forEach(btn => {{
        btn.addEventListener('click', () => {{
          czPeriod = btn.dataset.czPeriod;
          document.querySelectorAll('[data-cz-period]').forEach(b => b.setAttribute('aria-pressed', String(b === btn)));
          if (lastUnifiedObj) renderCitizenSummary(lastUnifiedObj, czPeriod);
        }});
      }});

      const fmtP90 = (v) => (v == null || Number.isNaN(Number(v))) ? 'N/D (degradado)' : `${{Number(v).toFixed(2)}} mm`;
      function selectHex(h) {{
        setActiveFocus('');
        const confTxt = h.conf ? `Representatividad territorial: ${{h.conf}} (${{h.conf_r || ''}})` : 'Representatividad territorial: N/D';
        renderUnified({{
          kind: 'Hexágono H3',
          title: h.lbl,
          subtitle: `H3 ${{h.h3}} (~5.2 km²) · ${{confTxt}}`,
          kpis: [
            [`P90 ${{D.horizon_h}}h`, fmtP90(h.p90)],
            [`NWP ${{D.horizon_h}}h`, `${{h.nwp.toFixed(2)}} mm`],
            ['Máx. P≥0.5', `${{h.p05.toFixed(1)}}%`],
            ['ERIS / Byp', `${{h.er}} / ${{h.pa}}`],
          ],
          note: `Serie interpolada (IDW, k=4) desde las 68 unidades v1.4-FCST. EMA más cercana: ${{h.ema}}. P90 H3 es interpolado (no cuantil local validado).`,
          is_idw: true,
          p50_cum: null,
          p90_cum: h.p90,
          p_tot_05_48: null,
          p_any_05_48: null,
          nwp_cum: h.nwp,
          tb: h.tb,
          s: h.s,
        }});
      }}
      function selectQuebrada(q) {{
        setActiveFocus(q.id);
        renderUnified({{
          kind: 'Quebrada',
          title: `${{q.id}} · ${{q.name}}`,
          subtitle: `Altitud: ${{q.elev}} m s.n.m. · Alerta: ${{q.alert}}`,
          kpis: [
            [`P90 ${{D.horizon_h}}h`, fmtP90(q.p90_48)],
            [`NWP ${{D.horizon_h}}h`, `${{q.nwp_48.toFixed(2)}} mm`],
            ['Máx. P≥0.5', `${{q.p05.toFixed(1)}}%`],
            ['Máx. P≥2.0', `${{q.p20.toFixed(1)}}%`],
          ],
          note: 'Pronóstico directo v1.4-FCST (Tweedie regional + cuantiles de ensamble 102m + GOES-19 ΔTb/Δt).',
          p50_cum: q.p50_48,
          p90_cum: q.p90_48,
          p_tot_05_48: q.p_tot_05_48,
          p_any_05_48: q.p_any_05_48,
          nwp_cum: q.nwp_48,
          tb: q.tb,
          s: q.s,
        }});
      }}
      function selectDistrict(dd) {{
        setActiveFocus('');
        renderUnified({{
          kind: 'Distrito',
          title: dd.name,
          subtitle: `UBIGEO ${{dd.id}} · Altitud: ${{dd.elev}} m s.n.m. · Alerta: ${{dd.alert}}`,
          kpis: [
            [`P90 ${{D.horizon_h}}h`, fmtP90(dd.p90_48)],
            [`NWP ${{D.horizon_h}}h`, `${{dd.nwp_48.toFixed(2)}} mm`],
            ['Máx. P≥0.5', `${{dd.p05.toFixed(1)}}%`],
            ['Máx. P≥2.0', `${{dd.p20.toFixed(1)}}%`],
          ],
          note: 'Pronóstico directo v1.4-FCST para el centroide oficial del distrito.',
          p50_cum: dd.p50_48,
          p90_cum: dd.p90_48,
          p_tot_05_48: dd.p_tot_05_48,
          p_any_05_48: dd.p_any_05_48,
          nwp_cum: dd.nwp_48,
          tb: null,
          s: dd.s,
        }});
      }}

      // Leaflet Road Map — 100% watermark-free, NO API key needed
      const mapEl = document.getElementById('map');
      if (typeof L !== 'undefined') {{
        const tiles = {{
          osm: L.tileLayer('https://tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{ attribution: '© OpenStreetMap contributors', maxZoom: 19 }}),
          esri_street: L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{{z}}/{{y}}/{{x}}', {{ attribution: '© Esri · HERE · Garmin', maxZoom: 19 }}),
          esri_topo: L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{{z}}/{{y}}/{{x}}', {{ attribution: '© Esri · OpenStreetMap', maxZoom: 19 }}),
          osm_hot: L.tileLayer('https://{{s}}.tile.openstreetmap.fr/hot/{{z}}/{{x}}/{{y}}.png', {{ attribution: '© OpenStreetMap · HOT', maxZoom: 19 }}),
        }};
        const map = L.map('map', {{ center: [-11.98, -76.82], zoom: 10, layers: [tiles.osm] }});
        setTimeout(() => map.invalidateSize(), 200);
        window.addEventListener('resize', () => map.invalidateSize());
        let curTile = tiles.osm;
        document.getElementById('basemap-sel').addEventListener('change', e => {{
          map.removeLayer(curTile);
          curTile = tiles[e.target.value] || tiles.osm;
          curTile.addTo(map);
        }});

        const layers = {{
          dist: L.layerGroup().addTo(map),
          h3: L.layerGroup().addTo(map),
          g19: L.layerGroup(),
          q: L.layerGroup().addTo(map),
          emas: L.layerGroup().addTo(map),
          pasos: L.layerGroup(),
          puentes: L.layerGroup(),
          eris_pts: L.layerGroup(),
        }};

        // 50 Districts
        L.geoJSON(D.d50_gj, {{
          style: {{ color: '#1e293b', weight: 1.2, fillColor: '#38bdf8', fillOpacity: 0.03 }},
          onEachFeature: (feat, layer) => {{
            const ub = String(feat.properties.UBIGEO);
            layer.bindTooltip(`<b>${{feat.properties.NOMBDIST}}</b>`, {{ sticky: true }});
            layer.on('click', () => {{ if (D.dist_data[ub]) selectDistrict(D.dist_data[ub]); }});
          }}
        }}).addTo(layers.dist);

        // 873 H3 hexagons
        let selPoly = null;
        function drawH3(mode) {{
          layers.h3.clearLayers();
          D.h3_hexes.forEach(h => {{
            const latlngs = h.b.map(([lon, lat]) => [lat, lon]);
            const isND = mode === 'p90' && (h.p90 == null || Number.isNaN(Number(h.p90)));
            const col = isND ? '#475569' : (mode === 'p90' ? colorP90(h.p90) : (mode === 'tb' ? colorTb(h.tb) : colorEris(h.er)));
            const op = col === 'transparent' ? 0.0 : (isND ? 0.22 : (mode === 'p90' ? (h.p90 >= 0.3 ? 0.40 : 0.08) : 0.44));
            const poly = L.polygon(latlngs, {{
              color: isND ? '#94a3b8' : '#334155',
              weight: isND ? 0.8 : 0.55,
              opacity: isND ? 0.75 : 0.55,
              dashArray: isND ? '3,3' : null,
              fillColor: col === 'transparent' ? '#000' : col,
              fillOpacity: op,
            }});
            poly.bindTooltip(
              `<b>${{h.lbl}}</b> · Conf: <b>${{h.conf ?? 'N/D'}}</b><br>P90 ${{D.horizon_h}}h: <b>${{fmtP90(h.p90)}}</b> · P≥0.5: <b>${{h.p05}}%</b><br>GOES-19: <b>${{h.tb}} °C</b> · ERIS MA: ${{h.er}}`,
              {{ sticky: true }}
            );
            poly.on('click', ev => {{
              L.DomEvent.stopPropagation(ev);
              if (selPoly) selPoly.setStyle({{ color: '#334155', weight: 0.55 }});
              poly.setStyle({{ color: '#10b981', weight: 2.6 }});
              selPoly = poly;
              selectHex(h);
            }});
            poly.addTo(layers.h3);
          }});
        }}
        drawH3('p90');
        document.getElementById('h3-mode').addEventListener('change', e => drawH3(e.target.value));

        // GOES-19 ~2km pixels
        D.g19.pts.forEach(([lon, lat, tb]) => {{
          const col = colorTb(tb);
          if (col === 'transparent') return;
          L.rectangle([[lat - 0.009, lon - 0.009], [lat + 0.009, lon + 0.009]], {{
            stroke: false, fillColor: col, fillOpacity: 0.42, interactive: false,
          }}).addTo(layers.g19);
        }});

        // 18 Quebradas
        D.quebradas.forEach(q => {{
          const m = L.circleMarker([q.lat, q.lon], {{
            radius: 7, color: '#0f172a', weight: 1.6, fillColor: alertCol(q.alert), fillOpacity: 0.96,
          }}).bindTooltip(`<b>▲ ${{q.id}} · ${{q.name}}</b><br>Alerta: <b>${{q.alert}}</b> · P90: ${{fmtP90(q.p90_48)}} · GOES: ${{q.tb ?? '—'}} °C`);
          m.on('click', () => selectQuebrada(q));
          m.addTo(layers.q);
        }});

        // EMAs, Bypasses, Puentes
        D.emas.forEach(s => {{
          if (s.latitude == null || s.longitude == null) return;
          L.circleMarker([s.latitude, s.longitude], {{
            radius: 5, color: '#0f172a', weight: 1, fillColor: '#06b6d4', fillOpacity: 0.96,
          }}).bindTooltip(`<b>EMA ${{s.name}}</b> (${{s.altitude ?? '—'}} m)<br>T: ${{s.temp_c ?? '—'}} °C · RH: ${{s.rh_pct ?? '—'}}%<br>Lluvia: ${{s.rain_mmh ?? '—'}} mm/h · Río: ${{s.water_level_m ?? '—'}} m`).addTo(layers.emas);
        }});
        D.pasos.forEach(p => {{
          L.circleMarker([p.lat, p.lon], {{ radius: 4.5, color: '#0f172a', weight: 1, fillColor: '#f59e0b', fillOpacity: 0.95 }})
            .bindTooltip(`<b>Bypass inundable</b><br>${{p.n}} (${{p.d}})`).addTo(layers.pasos);
        }});
        D.puentes.forEach(p => {{
          const col = p.v === 'Muy Alta' ? '#dc2626' : (p.v === 'Alta' ? '#a855f7' : '#c084fc');
          L.circleMarker([p.lat, p.lon], {{ radius: 4, color: '#0f172a', weight: 1, fillColor: col, fillOpacity: 0.95 }})
            .bindTooltip(`<b>Puente: ${{p.n}}</b><br>Río: ${{p.rio || '—'}} · Vuln.: <b>${{p.v}}</b>`).addTo(layers.puentes);
        }});
        const erisCanvas = L.canvas({{ padding: 0.5 }});
        (D.eris_pts || []).forEach(([lon, lat]) => {{
          L.circleMarker([lat, lon], {{
            renderer: erisCanvas,
            radius: 2.3,
            stroke: false,
            fillColor: '#ef4444',
            fillOpacity: 0.62,
            interactive: false,
          }}).addTo(layers.eris_pts);
        }});

        // Interactive layer pill toggles (sync aria-pressed cleanly)
        document.querySelectorAll('.lyr-pill[data-layer]').forEach(btn => {{
          btn.addEventListener('click', () => {{
            const key = btn.dataset.layer;
            const on = btn.getAttribute('aria-pressed') === 'true';
            btn.setAttribute('aria-pressed', on ? 'false' : 'true');
            if (on) map.removeLayer(layers[key]);
            else layers[key].addTo(map);
          }});
        }});

        // Focus buttons with active pressed highlight
        const focusMap = {{
          lima: [[-11.98, -76.82], 10],
          chosica: [[-11.935, -76.70], 13],
          centro: [[-12.06, -77.04], 12],
        }};
        document.querySelectorAll('.btn-chip[data-focus]').forEach(btn => {{
          btn.addEventListener('click', () => {{
            const k = btn.dataset.focus;
            if (focusMap[k]) {{
              setActiveFocus(k);
              map.setView(focusMap[k][0], focusMap[k][1]);
              return;
            }}
            const q = D.quebradas.find(x => x.id === k);
            if (q) {{ map.setView([q.lat, q.lon], 12); selectQuebrada(q); }}
          }});
        }});
      }} else {{
        mapEl.innerHTML = '<div class="p-6 text-sm text-slate-300 bg-slate-800 rounded-xl h-full flex items-center justify-center text-center">No se pudo cargar Leaflet. Revisa tu conexión a internet para ver el mapa base callejero.</div>';
      }}

      // Initial selection: highest alert rank first, then P90 (never mix % and mm!)
      const aRank = l => ({{ ROJO: 3, NARANJA: 2, AMARILLO: 1, VERDE: 0 }})[l] ?? 0;
      const bestQ = [...D.quebradas].sort((a, b) => (aRank(b.alert) - aRank(a.alert)) || ((b.p90_48 ?? -1) - (a.p90_48 ?? -1)) || (b.p05 - a.p05))[0];
      if (bestQ) selectQuebrada(bestQ);

      // Populate Anexo tables
      const ver = D.live_verification || {{}};
      const vm = ver.metrics || {{}};
      const uTot = D.units_total ?? 68;
      const uOk = D.units_complete_48h ?? 0;
      const ensTxt = uOk === uTot
        ? `Ensamble completo 48/48 h (${{uOk}}/${{uTot}} unidades · ${{D.ens_members}} miembros)`
        : (uOk > 0
          ? `Cobertura parcial 48 h (${{uOk}}/${{uTot}} unidades completas · ${{D.ens_members}} miembros detectados)`
          : `P90 48 h no disponible (0/${{uTot}} unidades completas · ${{D.ens_members}} miembros detectados; bloques de 3 h activos)`);
      const nArch = ver.archive_rows ?? ver.archive_entries ?? 0;
      const nObs = ver.obs_rows ?? ver.obs_entries ?? 0;
      const nPairs = vm.n_verified_pairs ?? 0;
      const incTxt = vm.incomplete_blocks_pct == null ? 'N/D (sin bloques elegibles)' : `${{vm.incomplete_blocks_pct}}%`;
      const verEl = document.getElementById('anx-ver-strip');
      if (verEl) {{
        const cm = vm.unique_cm_05_thr035 || vm.cm_05_thr035 || null;
        const cmTxt = cm && (cm.n_pairs ?? 0) > 0
          ? `<span class="block mt-1 text-sky-200/90">Matriz confusión por unidad (≥0.5 mm/3h, P≥35%, ${{cm.n_pairs}} pares únicos): TP=${{cm.tp}} · FP=${{cm.fp}} · FN=${{cm.fn}} · TN=${{cm.tn}} · POD=${{cm.pod != null ? (cm.pod*100).toFixed(1)+'%' : 'N/D'}} · FAR=${{cm.far != null ? (cm.far*100).toFixed(1)+'%' : 'N/D'}} · CSI=${{cm.csi != null ? cm.csi.toFixed(3) : 'N/D'}} · Cov90 húmedos=${{vm.empirical_p90_coverage_wet_05 != null ? (vm.empirical_p90_coverage_wet_05*100).toFixed(1)+'%' : 'N/D'}}</span>`
          : '';
        const cmSt = vm.unique_station_cm_05_thr035 || null;
        const cmStTxt = cmSt && (cmSt.n_pairs ?? 0) > 0
          ? `<span class="block mt-0.5 text-emerald-200/90">Matriz deduplicada por estación (≥0.5 mm/3h, P≥35%, ${{cmSt.n_pairs}} EMA-bloque): TP=${{cmSt.tp}} · FP=${{cmSt.fp}} · FN=${{cmSt.fn}} · TN=${{cmSt.tn}} · POD=${{cmSt.pod != null ? (cmSt.pod*100).toFixed(1)+'%' : 'N/D'}} · FAR=${{cmSt.far != null ? (cmSt.far*100).toFixed(1)+'%' : 'N/D'}} · CSI=${{cmSt.csi != null ? cmSt.csi.toFixed(3) : 'N/D'}} · Cov90 húmedos=${{vm.unique_station_p90_coverage_wet_05 != null ? (vm.unique_station_p90_coverage_wet_05*100).toFixed(1)+'%' : 'N/D'}}</span>`
          : '';
        const metTxt = nPairs > 0
          ? `MAE: ${{fmt(vm.mae_p50_mm3h,2)}} mm/3h · Brier(≥0.5): ${{fmt(vm.brier_05,3)}} · Cov90: ${{fmt((vm.empirical_p90_coverage ?? 0)*100,1)}}% · Incompletos: ${{incTxt}} · Estaciones únicas: ${{vm.unique_stations_in_pairs ?? 0}}`
          : `Acumulando bloques completos 3/3 h (ingesta horaria activa; incompletos: ${{incTxt}}).`;
        verEl.innerHTML = `<strong class="text-white">Verificación en vivo v1.4 (${{ver.retention_days ?? 365}} d · .jsonl.gz):</strong> ${{ensTxt}} · Nowcast GOES-19 activo en ${{(D.nowcast_boosted || []).length}} quebradas · Archivo: ${{nArch}} bloques / ${{nObs}} obs EMA / ${{nPairs}} pares verificados. <span class="block mt-1 text-[#cbd5e1]">${{metTxt}}</span>${{cmTxt}}${{cmStTxt}}`;
      }}
      const rankTB = document.querySelector('#anx-rank-table tbody');
      D.v12_rows.forEach(r => {{
        const rp90 = (r.cum_p90_48h_mm === '' || r.cum_p90_48h_mm == null) ? 'N/D' : `${{r.cum_p90_48h_mm}} mm`;
        rankTB.innerHTML += `<tr class="border-b border-[#1c283d]"><td class="py-1.5 pr-2 font-medium">${{r.name}}</td><td class="py-1.5 px-2 text-[#93a4bd]">${{r.type}}</td><td class="py-1.5 px-2 text-center font-medium" style="color:${{alertCol(r.alert_v12)}}">${{r.alert_v12}}</td><td class="py-1.5 px-2 text-right">${{r.max_p_rain_05_pct}}%</td><td class="py-1.5 px-2 text-right">${{r.max_p_heavy_20_pct}}%</td><td class="py-1.5 px-2 text-right">${{rp90}}</td><td class="py-1.5 pl-2 text-right">${{r.cum_nwp_48h_mm ?? r.cum_nwp_36h_mm}} mm</td></tr>`;
      }});
      const emTB = document.querySelector('#anx-emas-table tbody');
      D.emas.forEach(s => {{
        emTB.innerHTML += `<tr class="border-b border-[#1c283d]"><td class="py-1.5 pr-2 font-medium">${{s.name}}</td><td class="py-1.5 px-1.5 text-right">${{s.altitude ?? '—'}}</td><td class="py-1.5 px-1.5 text-right">${{fmt(s.temp_c,1)}}</td><td class="py-1.5 px-1.5 text-right">${{fmt(s.rh_pct,0)}}</td><td class="py-1.5 px-1.5 text-right">${{fmt(s.rain_mmh,1)}}</td><td class="py-1.5 pl-1.5 text-right">${{fmt(s.water_level_m,2)}}</td></tr>`;
      }});
      const gTB = document.querySelector('#anx-g19-table tbody');
      (D.g19.quebradas || []).forEach(q => {{
        const dtb = q.delta_tb_30m != null ? `${{q.delta_tb_30m > 0 ? '+' : ''}}${{q.delta_tb_30m}} °C` : '—';
        gTB.innerHTML += `<tr class="border-b border-[#1c283d]"><td class="py-1.5 pr-2 font-medium">${{q.id}} · ${{q.name}}</td><td class="py-1.5 px-2 text-right">${{q.tb_min_c ?? '—'}}</td><td class="py-1.5 px-2 text-right">${{dtb}}</td><td class="py-1.5 pl-2 text-center">${{(q.status||'').replaceAll('_',' ')}}</td></tr>`;
      }});
      const sdTB = document.querySelector('#anx-sig-dist tbody');
      D.sigrid_top_dist.forEach(d => {{
        sdTB.innerHTML += `<tr class="border-b border-[#1c283d]"><td class="py-1.5 pr-2 font-medium">${{d.distrito}}</td><td class="py-1.5 px-1.5 text-center">${{d.inund_riesgo}}</td><td class="py-1.5 px-1.5 text-center">${{d.mm_riesgo}}</td><td class="py-1.5 pl-1.5 text-right">${{(d.pob_eris_muyalto||0).toLocaleString()}}</td></tr>`;
      }});
      const scTB = document.querySelector('#anx-sig-cuen tbody');
      D.sigrid_top_cuencas.forEach(d => {{
        scTB.innerHTML += `<tr class="border-b border-[#1c283d]"><td class="py-1.5 pr-2 font-medium">${{d.distrito}}</td><td class="py-1.5 px-1.5 text-right">${{fmt(d.mm_score,2)}}</td><td class="py-1.5 px-1.5 text-right">${{d.mm_pob_exp.toLocaleString()}}</td><td class="py-1.5 pl-1.5 text-right">${{d.mm_pc}}</td></tr>`;
      }});

      // CSV Downloads
      function dlCSV(name, rows) {{
        if (!rows || !rows.length) return;
        const cols = Object.keys(rows[0]);
        const csv = [cols.join(',')].concat(rows.map(r => cols.map(c => `"${{String(r[c] ?? '').replaceAll('"','""')}}"`).join(','))).join('\\n');
        const a = document.createElement('a');
        a.href = URL.createObjectURL(new Blob([csv], {{ type: 'text/csv;charset=utf-8;' }}));
        a.download = name; a.click();
      }}
      document.getElementById('dl-v12').addEventListener('click', () => dlCSV('lima_v14_48h_68_unidades.csv', D.v12_rows));
      document.getElementById('dl-h3').addEventListener('click', () => dlCSV('lima_h3_res7_873_48h.csv', D.h3_hexes.map(h => ({{ h3: h.h3, zona: h.lbl, confianza: h.conf ?? 'N/D', conf_razon: h.conf_r ?? '', p90_48h_mm: h.p90 ?? 'N/D', p05_max_pct: h.p05, p20_max_pct: h.p20, nwp_48h_mm: h.nwp, goes19_tb_c: h.tb, eris_muy_alto: h.er, bypasses: h.pa, puentes: h.pu, ema: h.ema }}))));
      document.getElementById('dl-emas').addEventListener('click', () => dlCSV('senamhi_emas_vivo.csv', D.emas));
    }})();
  </script>
</body>
</html>
"""

    OUT_HTML.write_text(html, encoding="utf-8")
    js_code = "const D =" + html.split("<script>\n    const D =", 1)[1].rsplit("</script>", 1)[0]
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tf:
        tf.write(js_code)
        tmp = tf.name
    subprocess.check_call(["node", "--check", tmp])
    Path(tmp).unlink(missing_ok=True)
    assert "yaku" not in html.lower(), "Unexpected Yaku reference remained in HTML!"
    print(f"OK: dashboard minimalista 48h sin Yaku ni Carto watermark ({OUT_HTML.stat().st_size/1024:.1f} KB) — JS verificado")


if __name__ == "__main__":
    main()
