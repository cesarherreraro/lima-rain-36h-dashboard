"""Inferencia operativa en vivo de Lima-Rain v1.2-FCST para 50 distritos + 18 quebradas.

Usa:
- Modelo ``models/senamhi_v12_fcst.joblib`` (entrenado directamente sobre
  pluviómetros oficiales horarios de SENAMHI 2022, 2024–2026).
- Pronóstico Open-Meteo 7d previos + próximas 36 h (12 bloques de 3 h) para
  las 68 unidades oficiales de Lima Metropolitana y Callao.
- Snapshot en vivo de la API de interoperabilidad de SENAMHI (22 EMAs + avisos).

Salidas:
- ``outputs/live_forecast_36h_v12.json``
- ``outputs/live_forecast_summary_v12.csv``
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from connectors import fetch_live_forecasts_68_units
from geospatial import build_geospatial_assets
from senamhi_api import fetch_lima_live_snapshot
from train_senamhi_v12 import build_features_fcst


def alert_level_v12(max_p05: float, max_p20: float, max_p90_3h: float, is_quebrada: bool) -> str:
    """Nivel de alerta basado en probabilidades calibradas y cuantil P90 preventivo."""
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


def run_live_v12(refresh_senamhi: bool = True) -> dict[str, Any]:
    meta = build_geospatial_assets(force=False)
    districts = meta["districts"]
    quebradas = meta["quebradas"]
    all_units = districts + quebradas
    unit_lookup = {u["id"]: u for u in all_units}
    q_ids = {u["id"] for u in quebradas}

    model_bundle = joblib.load(ROOT / "models" / "senamhi_v12_fcst.joblib")
    fcols = model_bundle["feature_cols"]

    det_df_h, _ens_df_h, fc_info = fetch_live_forecasts_68_units(all_units)

    # Adapt column names expected by build_features_fcst
    df_in = det_df_h.copy()
    df_in["station_id"] = df_in["unit_id"].astype(str)
    if "temperature_850hPa" not in df_in.columns and "temp_850hPa" in df_in.columns:
        df_in["temperature_850hPa"] = df_in["temp_850hPa"]
    if "nwp_precip" not in df_in.columns and "precipitation" in df_in.columns:
        df_in["nwp_precip"] = df_in["precipitation"]
    for req_col in ("elev_m", "dist_coast_km"):
        if req_col not in df_in.columns:
            df_in[req_col] = df_in["station_id"].map(lambda uid: float(unit_lookup.get(uid, {}).get(req_col, 100.0)))

    feats_all, _ = build_features_fcst(df_in)

    now_bt = pd.Timestamp.now(tz="UTC").tz_convert(None).floor("3h")
    future = feats_all[feats_all["block_time"] >= now_bt].copy()
    future = future.sort_values(["station_id", "block_time"]).groupby("station_id").head(16).reset_index(drop=True)

    X = future[fcols]
    p05 = model_bundle["clf_05"].predict_proba(X)[:, 1]
    p20 = model_bundle["clf_20"].predict_proba(X)[:, 1]
    cond_mu = np.expm1(np.clip(model_bundle["reg_mean"].predict(X), 0.0, 5.0))
    exp_mm = np.maximum(p05 * cond_mu, 0.0)
    p50 = np.maximum(model_bundle["reg_p50"].predict(X), 0.0)
    p90 = np.maximum(np.maximum(model_bundle["reg_p90"].predict(X), p50), 0.0)

    future["p_rain_05"] = p05
    future["p_heavy_20"] = p20
    future["exp_mm"] = exp_mm
    future["p50_mm"] = p50
    future["p90_mm"] = p90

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
        sum_p90_36h = float(grp36["p90_mm"].sum())
        sum_nwp_36h = float(grp36["nwp_precip_3h"].sum())
        sum_exp_36h = float(grp36["exp_mm"].sum())
        sum_p90_48h = float(grp["p90_mm"].sum())
        sum_nwp_48h = float(grp["nwp_precip_3h"].sum())
        sum_exp_48h = float(grp["exp_mm"].sum())
        lvl = alert_level_v12(max_p05, max_p20, max_p90_3h, is_q)
        peak_idx = grp["p90_mm"].idxmax()
        peak_bt_pet = (grp.loc[peak_idx, "block_time"] - pd.Timedelta(hours=5)).strftime("%Y-%m-%d %H:%M PET")

        rows_summary.append(
            {
                "id": uid,
                "name": u.get("name", uid),
                "type": "quebrada" if is_q else "distrito",
                "elev_m": round(float(u.get("elev_m", 0.0)), 0),
                "alert_v12": lvl,
                "max_p_rain_05_pct": round(max_p05 * 100.0, 1),
                "max_p_heavy_20_pct": round(max_p20 * 100.0, 1),
                "max_p90_3h_mm": round(max_p90_3h, 2),
                "cum_p90_36h_mm": round(sum_p90_36h, 2),
                "cum_exp_36h_mm": round(sum_exp_36h, 2),
                "cum_nwp_36h_mm": round(sum_nwp_36h, 2),
                "cum_p90_48h_mm": round(sum_p90_48h, 2),
                "cum_exp_48h_mm": round(sum_exp_48h, 2),
                "cum_nwp_48h_mm": round(sum_nwp_48h, 2),
                "peak_time_pet": peak_bt_pet,
            }
        )
        unit_series.append(
            {
                "id": uid,
                "name": u.get("name", uid),
                "type": "quebrada" if is_q else "distrito",
                "alert_v12": lvl,
                "blocks": [
                    {
                        "time_utc": r.block_time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "p05": round(float(r.p_rain_05), 4),
                        "p20": round(float(r.p_heavy_20), 4),
                        "p50": round(float(r.p50_mm), 2),
                        "p90": round(float(r.p90_mm), 2),
                        "nwp": round(float(r.nwp_precip_3h), 2),
                    }
                    for r in grp.itertuples()
                ],
            }
        )

    df_sum = pd.DataFrame(rows_summary).sort_values(
        ["type", "max_p90_3h_mm", "max_p_rain_05_pct"], ascending=[False, False, False]
    )
    out_csv = ROOT / "outputs" / "live_forecast_summary_v12.csv"
    df_sum.to_csv(out_csv, index=False)

    sen_snap = None
    if refresh_senamhi:
        try:
            sen_snap = fetch_lima_live_snapshot()
        except Exception as exc:
            fallback_path = ROOT / "outputs" / "senamhi_live_snapshot.json"
            print(f"[WARN] SENAMHI API no respondió ({exc}); usando último snapshot local si existe.")
            if fallback_path.exists():
                sen_snap = json.loads(fallback_path.read_text(encoding="utf-8"))
            else:
                raise

    payload = {
        "model_version": "v1.2-FCST (entrenado sobre 6 EMAs oficiales SENAMHI)",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "forecast_window_start_utc": future["block_time"].min().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "forecast_window_end_utc": future["block_time"].max().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "units_total": len(rows_summary),
        "alert_counts": df_sum["alert_v12"].value_counts().to_dict(),
        "senamhi_live_stations": sen_snap["stations_count"] if sen_snap else None,
        "summary": df_sum.to_dict(orient="records"),
        "series": unit_series,
    }
    out_json = ROOT / "outputs" / "live_forecast_36h_v12.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"OK: Lima-Rain v1.2-FCST en vivo ({len(rows_summary)} unidades) -> {out_json}")
    print(f"Ventana: {payload['forecast_window_start_utc']} -> {payload['forecast_window_end_utc']}")
    print("Alertas:", payload["alert_counts"])
    print("\n=== TOP 8 QUEBRADAS (v1.2-FCST, 36 h) ===")
    print(df_sum[df_sum["type"] == "quebrada"].head(8)[["id", "name", "alert_v12", "max_p_rain_05_pct", "max_p_heavy_20_pct", "cum_p90_36h_mm", "cum_nwp_36h_mm"]].to_string(index=False))
    print("\n=== TOP 8 DISTRITOS (v1.2-FCST, 36 h) ===")
    print(df_sum[df_sum["type"] == "distrito"].head(8)[["id", "name", "alert_v12", "max_p_rain_05_pct", "max_p_heavy_20_pct", "cum_p90_36h_mm", "cum_nwp_36h_mm"]].to_string(index=False))
    return payload


if __name__ == "__main__":
    run_live_v12(refresh_senamhi=True)
