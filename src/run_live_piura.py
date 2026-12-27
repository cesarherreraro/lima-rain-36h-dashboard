"""Inferencia operativa en vivo para Piura-Rain v1.0 (81 unidades: 65 distritos + 16 cuencas/quebradas).

Reutiliza:
- ``SenamhiClient`` (``department_id="20"``) de ``src/senamhi_api.py``
- ``fetch_live_forecasts_68_units`` de ``src/connectors.py`` (ECMWF IFS+GFS determinista + ensamble 102 miembros)
- ``build_features_fcst`` de ``src/train_senamhi_v12.py`` (27 features exactas de ``piura_v1_fcst.joblib``)
- ``_aggregate_ensemble_3h_and_cum`` de ``src/run_live_v14.py`` (cuantiles acumulados exactos 36 h / 48 h)

Salidas (estrictamente aisladas de Lima):
- ``outputs/piura_senamhi_live_snapshot.json``
- ``outputs/piura_live_forecast_48h.json``
- ``outputs/piura_live_forecast_summary.csv``
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from connectors import fetch_live_forecasts_68_units
from run_live_v14 import _aggregate_ensemble_3h_and_cum
from senamhi_api import SenamhiClient
from train_senamhi_v12 import build_features_fcst

META_PATH = ROOT / "data" / "geo" / "piura_units_metadata.json"
MODEL_PATH = ROOT / "models" / "piura_v1_fcst.joblib"
GOES_LIVE_PATH = ROOT / "outputs" / "goes19_live_piura.json"
OUT_SNAPSHOT = ROOT / "outputs" / "piura_senamhi_live_snapshot.json"
OUT_FC_JSON = ROOT / "outputs" / "piura_live_forecast_48h.json"
OUT_FC_CSV = ROOT / "outputs" / "piura_live_forecast_summary.csv"

PIURA_DEPT_ID = "20"


def piura_elev_band(elev_m: float, bands: list[tuple[str, float, float]]) -> str:
    val = float(elev_m)
    for label, lo, hi in bands:
        if lo <= val < hi:
            return label
    return bands[-1][0] if bands else ">1500m"


def alert_level_piura(max_p05: float, max_p20: float, max_p90_3h: float, is_quebrada: bool) -> str:
    """Nivel de alerta basado en probabilidades calibradas y cuantil P90 de bloque (3 h)."""
    if is_quebrada:
        if max_p20 >= 0.35 or max_p90_3h >= 8.0:
            return "ROJO"
        if max_p20 >= 0.20 or max_p90_3h >= 4.0:
            return "NARANJA"
        if max_p05 >= 0.35 or max_p90_3h >= 1.5:
            return "AMARILLO"
        return "VERDE"
    if max_p20 >= 0.40 or max_p90_3h >= 6.0:
        return "ROJO"
    if max_p20 >= 0.20 or max_p90_3h >= 3.0:
        return "NARANJA"
    if max_p05 >= 0.30 or max_p90_3h >= 1.0:
        return "AMARILLO"
    return "VERDE"


def fetch_piura_live_snapshot(client: SenamhiClient | None = None) -> dict[str, Any]:
    """Descarga el estado actual de las estaciones de Piura (departmentId='20') y avisos vigentes."""
    cli = client or SenamhiClient()
    reporting = cli.reporting_stations(PIURA_DEPT_ID)
    stations: list[dict[str, Any]] = []
    for item in reporting:
        sid = str(item["stationId"])
        try:
            cw = cli.current_weather(sid)
        except Exception as exc:
            stations.append({"stationId": sid, "ubigeo": item.get("ubigeo"), "error": str(exc)})
            continue
        vars_map = {
            v.get("code"): {"value": v.get("value"), "unit": v.get("unit")}
            for v in (cw.get("variables") or [])
        }
        stations.append(
            {
                "stationId": sid,
                "name": cw.get("name"),
                "ubigeo": cw.get("ubigeo") or item.get("ubigeo"),
                "latitude": float(cw["latitude"]) if cw.get("latitude") is not None else None,
                "longitude": float(cw["longitude"]) if cw.get("longitude") is not None else None,
                "altitude": cw.get("altitude"),
                "date": cw.get("date"),
                "time": cw.get("time"),
                "temp_c": (vars_map.get("TEMPERATURA") or {}).get("value"),
                "rain_mmh": (vars_map.get("LLUVIA") or {}).get("value"),
                "rh_pct": (vars_map.get("HUMEDAD") or {}).get("value"),
                "wind_dir_deg": (vars_map.get("VIENTO_DIRECCION") or {}).get("value"),
                "wind_ms": (vars_map.get("VIENTO_VELOCIDAD") or {}).get("value"),
                "water_level_m": (vars_map.get("NIVEL_DEL_AGUA") or {}).get("value"),
                "uv_index": (vars_map.get("INDICE_UV") or {}).get("value"),
            }
        )

    warnings = {
        "weather_active": cli.active_weather_warnings(),
        "short_term_active": cli.active_short_term_warnings(),
        "hydro_active": cli.active_hydro_warnings(),
    }
    snapshot = {
        "region": "piura",
        "department_id": PIURA_DEPT_ID,
        "source": "SENAMHI API Interoperabilidad v1.4.0",
        "fetched_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "network_calls": cli.network_calls,
        "stations_count": len(stations),
        "stations": stations,
        "warnings": warnings,
    }
    OUT_SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    OUT_SNAPSHOT.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
    return snapshot


def _load_goes19_piura_nowcast() -> tuple[dict[str, dict[str, Any]], str | None]:
    """Carga señales GOES-19 Banda 13 (Tb y ΔTb/30m) por cuenca/quebrada de Piura."""
    if not GOES_LIVE_PATH.exists():
        return {}, None
    try:
        data = json.loads(GOES_LIVE_PATH.read_text(encoding="utf-8"))
        out: dict[str, dict[str, Any]] = {}
        for q in data.get("quebradas", []):
            qid = str(q.get("id", ""))
            if qid:
                out[qid] = {
                    "tb_min_c": q.get("tb_min_c"),
                    "delta_tb_30m": q.get("delta_tb_30m"),
                    "rapid_cooling": bool(q.get("rapid_cooling", False)),
                }
        return out, data.get("scan_start_utc")
    except Exception as exc:
        print(f"[WARN] No se pudo leer {GOES_LIVE_PATH.name} ({exc}); omitiendo ajuste nowcast.")
        return {}, None


def run_live_piura(refresh_senamhi: bool = True) -> dict[str, Any]:
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    districts = meta["districts"]
    quebradas = meta["quebradas"]
    all_units = districts + quebradas
    unit_lookup = {str(u["id"]): u for u in all_units}
    q_ids = {str(u["id"]) for u in quebradas}

    model_bundle = joblib.load(MODEL_PATH)
    fcols = model_bundle["feature_cols"]
    elev_bands_def = model_bundle.get(
        "elev_bands",
        [("0-100m", 0.0, 100.0), ("100-500m", 100.0, 500.0), ("500-1500m", 500.0, 1500.0), (">1500m", 1500.0, 99999.0)],
    )
    reg_scales: dict[str, float] = model_bundle.get("regional_scales", {})
    conf_q90_band: dict[str, float] = model_bundle.get("conformal_q90_by_band", {})
    conf_q95_band: dict[str, float] = model_bundle.get("conformal_q95_by_band", {})
    conf_q90_g = float(model_bundle.get("conformal_q90_offset", 0.0))
    conf_q95_g = float(model_bundle.get("conformal_q95_offset", 0.0))

    det_df_h, ens_df_h, fc_info = fetch_live_forecasts_68_units(all_units)
    ens_members = int(fc_info.get("n_ensemble_members", 0) or 0)

    df_in = det_df_h.copy()
    df_in["station_id"] = df_in["unit_id"].astype(str)
    if "temperature_850hPa" not in df_in.columns and "temp_850hPa" in df_in.columns:
        df_in["temperature_850hPa"] = df_in["temp_850hPa"]
    if "nwp_precip" not in df_in.columns and "precipitation" in df_in.columns:
        df_in["nwp_precip"] = df_in["precipitation"]
    for req_col in ("elev_m", "dist_coast_km"):
        if req_col not in df_in.columns:
            df_in[req_col] = df_in["station_id"].map(
                lambda uid: float(unit_lookup.get(uid, {}).get(req_col, 100.0))
            )

    feats_all, _ = build_features_fcst(df_in)

    # Alinear al próximo bloque completo futuro de 3 h
    now_bt = pd.Timestamp.now(tz="UTC").tz_convert(None).ceil("3h")
    future = feats_all[feats_all["block_time"] >= now_bt].copy()
    future = future.sort_values(["station_id", "block_time"]).groupby("station_id").head(16).reset_index(drop=True)
    future["block_idx"] = future.groupby("station_id").cumcount()
    future["elev_band"] = future["elev_m"].map(lambda e: piura_elev_band(e, elev_bands_def))

    future_blocks_by_unit = {
        str(sid): list(g.sort_values("block_time")["block_time"])
        for sid, g in future.groupby("station_id")
    }
    ens_3h, ens_cum_by_unit = _aggregate_ensemble_3h_and_cum(
        ens_df_h, future_blocks_by_unit, min_members_required=20
    )
    ens_fused = not ens_3h.empty
    if ens_fused:
        print(
            f"[ENS Piura] Ensamble activo ({ens_members} miembros, {len(ens_3h)} bloques 3h, "
            "cuantiles acumulados exactos 36h/48h)."
        )
    else:
        print("[WARN] Ensamble Piura vacío/429 -> MODO DEGRADADO (cum_p90_36h_mm / cum_p90_48h_mm = N/D).")

    X = future[fcols]
    ml_p05 = np.clip(model_bundle["clf_05"].predict_proba(X)[:, 1], 0.0, 1.0)
    ml_p20 = np.minimum(np.clip(model_bundle["clf_20"].predict_proba(X)[:, 1], 0.0, 1.0), ml_p05)
    bands_arr = future["elev_band"].to_numpy()
    mult_arr = np.array([reg_scales.get(b, 1.0) for b in bands_arr], dtype=float)
    exp_tw = np.maximum(model_bundle["reg_tweedie"].predict(X) * mult_arr, 0.0)

    off90 = np.array([conf_q90_band.get(b, conf_q90_g) for b in bands_arr], dtype=float)
    off95 = np.array([conf_q95_band.get(b, conf_q95_g) for b in bands_arr], dtype=float)
    p50 = np.maximum(model_bundle["reg_p50"].predict(X), 0.0)
    p90 = np.maximum(np.maximum(model_bundle["reg_p90"].predict(X), p50) + off90, p50)
    p95 = np.maximum(np.maximum(model_bundle["reg_p95"].predict(X), p90) + off95, p90)

    future["p_rain_05"] = ml_p05
    future["p_heavy_20"] = ml_p20
    future["exp_mm"] = exp_tw
    future["p50_mm"] = p50
    future["p90_mm"] = p90
    future["p95_mm"] = p95

    if ens_fused:
        future = future.merge(ens_3h, on=["station_id", "block_time"], how="left")
        has_e = future["ens_prob_05"].notna()
        if has_e.any():
            w_ml, w_ens = 0.75, 0.25
            future.loc[has_e, "p_rain_05"] = w_ml * future.loc[has_e, "p_rain_05"] + w_ens * future.loc[has_e, "ens_prob_05"]
            future.loc[has_e, "p_heavy_20"] = np.minimum(
                w_ml * future.loc[has_e, "p_heavy_20"] + w_ens * future.loc[has_e, "ens_prob_20"],
                future.loc[has_e, "p_rain_05"],
            )
            future.loc[has_e, "p90_mm"] = np.maximum(
                w_ml * future.loc[has_e, "p90_mm"] + w_ens * future.loc[has_e, "ens_p90_3h"],
                future.loc[has_e, "p50_mm"],
            )
            future.loc[has_e, "p95_mm"] = np.maximum(
                w_ml * future.loc[has_e, "p95_mm"] + w_ens * future.loc[has_e, "ens_p95_3h"],
                future.loc[has_e, "p90_mm"],
            )
    else:
        for col in ("ens_mean_3h", "ens_std_3h", "ens_p50_3h", "ens_p90_3h", "ens_p95_3h", "ens_prob_05", "ens_prob_20"):
            future[col] = np.nan

    # GOES-19 ΔTb/Δt 0–6 h nowcast sobre las 16 cuencas/quebradas
    goes_map, goes_scan_utc = _load_goes19_piura_nowcast()
    future["nowcast_boost"] = False
    boosted_quebradas: list[str] = []
    for qid, ginfo in goes_map.items():
        if ginfo.get("rapid_cooling"):
            mask_q = future["station_id"] == qid
            if mask_q.any():
                boosted_quebradas.append(qid)
                mask_06 = mask_q & (future["block_idx"] <= 1)
                future.loc[mask_06, "p_rain_05"] = np.minimum(0.98, future.loc[mask_06, "p_rain_05"] + 0.12)
                future.loc[mask_06, "p_heavy_20"] = np.minimum(
                    np.minimum(0.95, future.loc[mask_06, "p_heavy_20"] + 0.08),
                    future.loc[mask_06, "p_rain_05"],
                )
                future.loc[mask_06, "exp_mm"] = future.loc[mask_06, "exp_mm"] * 1.15
                future.loc[mask_06, "p90_mm"] = future.loc[mask_06, "p90_mm"] * 1.15
                future.loc[mask_06, "p95_mm"] = np.maximum(
                    future.loc[mask_06, "p95_mm"] * 1.15, future.loc[mask_06, "p90_mm"]
                )
                future.loc[mask_06, "nowcast_boost"] = True

    rows_summary: list[dict[str, Any]] = []
    unit_series: list[dict[str, Any]] = []
    for uid, grp in future.groupby("station_id"):
        u = unit_lookup.get(uid, {})
        is_q = uid in q_ids
        grp = grp.sort_values("block_time")
        grp36 = grp.head(12)
        max_p05 = float(grp["p_rain_05"].max())
        max_p20 = float(grp["p_heavy_20"].max())
        max_p90_3h = float(grp["p90_mm"].max())

        u_cum = ens_cum_by_unit.get(str(uid), {})
        c36 = u_cum.get("36h")
        c48 = u_cum.get("48h")
        hrs_36 = int(u_cum.get("hours_36", 0))
        hrs_48 = int(u_cum.get("hours_48", 0))
        mem_valid = int(u_cum.get("members_valid", 0))
        cum_p50_48 = round(c48["p50"], 2) if (c48 and ens_fused) else None
        cum_p90_36 = round(c36["p90"], 2) if (c36 and ens_fused) else None
        cum_p95_36 = round(c36["p95"], 2) if (c36 and ens_fused) else None
        cum_p90_48 = round(c48["p90"], 2) if (c48 and ens_fused) else None
        cum_p95_48 = round(c48["p95"], 2) if (c48 and ens_fused) else None
        cum_ens_std_48 = round(c48["std"], 2) if (c48 and ens_fused) else None
        p_tot_05_36 = round(c36["prob_05"], 4) if (c36 and ens_fused) else None
        p_tot_05_48 = round(c48["prob_05"], 4) if (c48 and ens_fused) else None
        p_any_05_48 = round(c48["prob_any_block_05"], 4) if (c48 and ens_fused) else None
        if c48 and ens_fused:
            q_mode = "ensemble_complete_48h"
        elif c36 and ens_fused:
            q_mode = "ensemble_complete_36h_only"
        else:
            q_mode = "degraded_insufficient_hours"

        sum_exp_36h = float(grp36["exp_mm"].sum())
        sum_exp_48h = float(grp["exp_mm"].sum())
        sum_nwp_36h = float(grp36["nwp_precip_3h"].sum())
        sum_nwp_48h = float(grp["nwp_precip_3h"].sum())

        lvl = alert_level_piura(max_p05, max_p20, max_p90_3h, is_q)
        peak_idx = grp["p90_mm"].idxmax()
        peak_bt_pet = (grp.loc[peak_idx, "block_time"] - pd.Timedelta(hours=5)).strftime("%Y-%m-%d %H:%M PET")
        ginfo = goes_map.get(uid, {})

        rows_summary.append(
            {
                "id": uid,
                "name": u.get("name", uid),
                "province": u.get("province") or u.get("basin"),
                "type": "quebrada" if is_q else "distrito",
                "elev_m": round(float(u.get("elev_m", 0.0)), 0),
                "elev_band": str(grp["elev_band"].iloc[0]),
                "alert_v12": lvl,
                "alert_level": lvl,
                "max_p_rain_05_pct": round(max_p05 * 100.0, 1),
                "max_p_heavy_20_pct": round(max_p20 * 100.0, 1),
                "max_p90_3h_mm": round(max_p90_3h, 2),
                "cum_p50_48h_mm": cum_p50_48,
                "cum_p90_36h_mm": cum_p90_36,
                "cum_p95_36h_mm": cum_p95_36,
                "cum_p90_48h_mm": cum_p90_48,
                "cum_p95_48h_mm": cum_p95_48,
                "cum_ens_std_48h_mm": cum_ens_std_48,
                "ens_prob_total_ge_05_36h": p_tot_05_36,
                "ens_prob_total_ge_05_48h": p_tot_05_48,
                "ens_prob_any_block_ge_05_48h": p_any_05_48,
                "ens_hours_36": hrs_36,
                "ens_hours_48": hrs_48,
                "ens_members_valid": mem_valid,
                "cum_exp_36h_mm": round(sum_exp_36h, 2),
                "cum_exp_48h_mm": round(sum_exp_48h, 2),
                "cum_nwp_36h_mm": round(sum_nwp_36h, 2),
                "cum_nwp_48h_mm": round(sum_nwp_48h, 2),
                "cum_quantiles_mode": q_mode,
                "nowcast_boost": bool(grp["nowcast_boost"].any()),
                "goes19_delta_tb_30m": ginfo.get("delta_tb_30m"),
                "peak_time_pet": peak_bt_pet,
            }
        )
        blocks_list = []
        for r in grp.itertuples():
            blk: dict[str, Any] = {
                "time_utc": r.block_time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "p05": round(float(r.p_rain_05), 4),
                "p20": round(float(r.p_heavy_20), 4),
                "exp": round(float(r.exp_mm), 2),
                "p50": round(float(r.p50_mm), 2),
                "p90": round(float(r.p90_mm), 2),
                "p95": round(float(r.p95_mm), 2),
                "nwp": round(float(r.nwp_precip_3h), 2),
            }
            if pd.notna(r.ens_mean_3h):
                blk["ens_mean"] = round(float(r.ens_mean_3h), 2)
                blk["ens_std"] = round(float(r.ens_std_3h), 2)
                blk["ens_p90"] = round(float(r.ens_p90_3h), 2)
                blk["ens_prob_05"] = round(float(r.ens_prob_05), 4)
            if bool(r.nowcast_boost):
                blk["nowcast_boost"] = True
            blocks_list.append(blk)
        unit_series.append(
            {
                "id": uid,
                "name": u.get("name", uid),
                "type": "quebrada" if is_q else "distrito",
                "alert_v12": lvl,
                "alert_level": lvl,
                "blocks": blocks_list,
            }
        )

    df_sum = pd.DataFrame(rows_summary).sort_values(
        ["type", "max_p90_3h_mm", "max_p_rain_05_pct"], ascending=[False, False, False]
    )
    OUT_FC_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_sum.to_csv(OUT_FC_CSV, index=False)

    sen_snap = None
    if refresh_senamhi:
        try:
            sen_snap = fetch_piura_live_snapshot()
            print(
                f"[SENAMHI Piura] OK: {sen_snap['stations_count']} estaciones "
                f"(network_calls={sen_snap['network_calls']})"
            )
        except Exception as exc:
            print(f"[WARN] SENAMHI API Piura no respondió ({exc}); usando último snapshot local si existe.")
            if OUT_SNAPSHOT.exists():
                sen_snap = json.loads(OUT_SNAPSHOT.read_text(encoding="utf-8"))
            else:
                raise

    gen_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    w_start_bt = future["block_time"].min()
    w_end_bt = future["block_time"].max()
    w_end_excl_bt = w_end_bt + pd.Timedelta(hours=3)
    units_complete_48h = sum(1 for r in rows_summary if r["cum_quantiles_mode"] == "ensemble_complete_48h")
    ens_degraded = units_complete_48h == 0

    payload = {
        "run_id": f"piura-v1-{gen_utc}",
        "region": "piura",
        "model_version": "piura_v1.0 (15 EMAs 3/3h · Tweedie regional · Ensamble validado 48h · GOES-19 ΔTb/Δt)",
        "model_tag": str(model_bundle.get("tag", "piura_v1.0")),
        "generated_utc": gen_utc,
        "forecast_window_start_utc": w_start_bt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "forecast_window_end_utc": w_end_bt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "forecast_window_end_exclusive_utc": w_end_excl_bt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "units_total": len(rows_summary),
        "units_complete_48h": units_complete_48h,
        "alert_counts": df_sum["alert_level"].value_counts().to_dict(),
        "senamhi_live_stations": sen_snap["stations_count"] if sen_snap else None,
        "senamhi_network_calls": sen_snap.get("network_calls") if sen_snap else None,
        "goes19_scan_utc": goes_scan_utc,
        "ens_fused": ens_fused,
        "ens_degraded": ens_degraded,
        "ens_members": ens_members,
        "regional_scales": reg_scales,
        "nowcast_boosted_quebradas": sorted(boosted_quebradas),
        "summary": df_sum.to_dict(orient="records"),
        "series": unit_series,
    }

    def _sanitize_json(obj: Any) -> Any:
        if isinstance(obj, float):
            return obj if np.isfinite(obj) else None
        if isinstance(obj, dict):
            return {k: _sanitize_json(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_sanitize_json(v) for v in obj]
        return obj

    payload = _sanitize_json(payload)
    OUT_FC_JSON.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    print(
        f"OK: Piura-Rain v1.0 en vivo ({len(rows_summary)} unidades) | "
        f"units_complete_48h={units_complete_48h}/{len(rows_summary)} | ens_degraded={ens_degraded}"
    )
    print("Alertas Piura:", payload["alert_counts"])
    print("\n=== TOP 8 CUENCAS/QUEBRADAS PIURA (piura_v1.0, 48 h exactos) ===")
    print(
        df_sum[df_sum["type"] == "quebrada"]
        .head(8)[["id", "name", "alert_level", "max_p_rain_05_pct", "cum_exp_48h_mm", "cum_p90_48h_mm", "cum_nwp_48h_mm"]]
        .to_string(index=False)
    )
    return payload


if __name__ == "__main__":
    run_live_piura(refresh_senamhi=True)
