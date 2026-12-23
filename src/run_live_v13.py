"""Inferencia operativa en vivo de Lima-Rain v1.3-FCST para 50 distritos + 18 quebradas.

Mejoras sobre v1.2-FCST:
1. Modelo ``models/senamhi_v13_fcst.joblib`` entrenado sobre 8 EMAs oficiales SENAMHI
   con QC verificado (incluye Santiago de Tuna 472CA750 y Pantanos de Villa 112277;
   excluye VMT 472A0766 por pluviómetro atascado en 0.0 mm).
2. Regresor **LightGBM Tweedie** (p=1.35) + **calibración split-conformal** para P90/P95.
3. Fusión del **ensamble de 102 miembros** (ECMWF IFS + AIFS IA) cuando la API responde
   (con fallback automático si hay 429 o vacío).
4. **Nowcasting GOES-19 ``ΔTb/Δt`` (0–6 h)**: ajuste transparente en los primeros 2 bloques
   de 3 h para cualquier quebrada con ``Tb <= -20 °C`` y ``ΔTb <= -4 °C/30 min``.

Salidas (mantiene contrato compatible con H3, verificación, alertas y dashboard):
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


def alert_level_v13(max_p05: float, max_p20: float, max_p90_3h: float, is_quebrada: bool) -> str:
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


def _aggregate_ensemble_3h(ens_df_h: pd.DataFrame) -> pd.DataFrame:
    """Agrega los 102 miembros horarios del ensamble a bloques exactos de 3 h."""
    if ens_df_h is None or ens_df_h.empty or "members_json" not in ens_df_h.columns:
        return pd.DataFrame()

    tmp = ens_df_h.copy()
    tmp["time"] = pd.to_datetime(tmp["time"])
    if tmp["time"].dt.tz is not None:
        tmp["time"] = tmp["time"].dt.tz_convert(None)
    tmp["block_time"] = tmp["time"].dt.floor("3h")
    tmp["station_id"] = tmp["unit_id"].astype(str)

    rows: list[dict[str, Any]] = []
    for (sid, bt), grp in tmp.groupby(["station_id", "block_time"], sort=False):
        try:
            mats = [np.asarray(json.loads(mj), dtype=float) for mj in grp["members_json"]]
            min_len = min(len(m) for m in mats)
            if min_len == 0:
                continue
            cum_members = np.sum(np.vstack([m[:min_len] for m in mats]), axis=0)
            cum_members = np.nan_to_num(cum_members, nan=0.0)
            rows.append(
                {
                    "station_id": sid,
                    "block_time": bt,
                    "ens_mean_3h": float(np.mean(cum_members)),
                    "ens_std_3h": float(np.std(cum_members)),
                    "ens_p90_3h": float(np.percentile(cum_members, 90)),
                    "ens_p95_3h": float(np.percentile(cum_members, 95)),
                    "ens_prob_05": float(np.mean(cum_members >= 0.5)),
                    "ens_prob_20": float(np.mean(cum_members >= 2.0)),
                }
            )
        except Exception:
            continue
    return pd.DataFrame(rows)


def _load_goes19_nowcast() -> dict[str, dict[str, Any]]:
    """Carga señales GOES-19 Banda 13 (Tb y ΔTb/30m) por quebrada."""
    p = ROOT / "outputs" / "goes19_live_lima.json"
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        out: dict[str, dict[str, Any]] = {}
        for q in data.get("quebradas", []):
            qid = str(q.get("id", ""))
            if qid:
                out[qid] = {
                    "tb_min_c": q.get("tb_min_c"),
                    "delta_tb_30m": q.get("delta_tb_30m"),
                    "rapid_cooling": bool(q.get("rapid_cooling", False)),
                }
        return out
    except Exception as exc:
        print(f"[WARN] No se pudo leer goes19_live_lima.json ({exc}); omitiendo ajuste nowcast.")
        return {}


def run_live_v13(refresh_senamhi: bool = True) -> dict[str, Any]:
    meta = build_geospatial_assets(force=False)
    districts = meta["districts"]
    quebradas = meta["quebradas"]
    all_units = districts + quebradas
    unit_lookup = {u["id"]: u for u in all_units}
    q_ids = {u["id"] for u in quebradas}

    model_bundle = joblib.load(ROOT / "models" / "senamhi_v13_fcst.joblib")
    fcols = model_bundle["feature_cols"]
    conf_q90 = float(model_bundle.get("conformal_q90_offset", 0.0))
    conf_q95 = float(model_bundle.get("conformal_q95_offset", 0.0))

    det_df_h, ens_df_h, fc_info = fetch_live_forecasts_68_units(all_units)
    ens_members = int(fc_info.get("n_ensemble_members", 0) or 0)
    ens_3h = _aggregate_ensemble_3h(ens_df_h)
    ens_fused = not ens_3h.empty
    if ens_fused:
        print(f"[ENS] Fusionando ensamble de {ens_members} miembros ({len(ens_3h)} bloques 3h).")
    else:
        print("[WARN] Ensamble vacío o con 429; usando solo modelo ML v1.3-FCST.")

    # Adapt column names expected by build_features_fcst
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

    now_bt = pd.Timestamp.now(tz="UTC").tz_convert(None).floor("3h")
    future = feats_all[feats_all["block_time"] >= now_bt].copy()
    future = future.sort_values(["station_id", "block_time"]).groupby("station_id").head(16).reset_index(drop=True)
    future["block_idx"] = future.groupby("station_id").cumcount()

    X = future[fcols]
    ml_p05 = np.clip(model_bundle["clf_05"].predict_proba(X)[:, 1], 0.0, 1.0)
    ml_p20 = np.clip(model_bundle["clf_20"].predict_proba(X)[:, 1], 0.0, 1.0)
    exp_tw = np.maximum(model_bundle["reg_tweedie"].predict(X), 0.0)
    p50 = np.maximum(model_bundle["reg_p50"].predict(X), 0.0)
    p90_raw = np.maximum(np.maximum(model_bundle["reg_p90"].predict(X), p50), 0.0)
    p95_raw = np.maximum(np.maximum(model_bundle["reg_p95"].predict(X), p90_raw), 0.0)
    p90 = np.maximum(p90_raw + conf_q90, p50)
    p95 = np.maximum(p95_raw + conf_q95, p90)

    future["p_rain_05"] = ml_p05
    future["p_heavy_20"] = ml_p20
    future["exp_mm"] = exp_tw
    future["p50_mm"] = p50
    future["p90_mm"] = p90
    future["p95_mm"] = p95

    # 1. Fusión con ensamble 102 miembros (ECMWF IFS + AIFS IA)
    if ens_fused:
        future = future.merge(ens_3h, on=["station_id", "block_time"], how="left")
        has_e = future["ens_prob_05"].notna()
        if has_e.any():
            w_ml, w_ens = 0.75, 0.25
            future.loc[has_e, "p_rain_05"] = w_ml * future.loc[has_e, "p_rain_05"] + w_ens * future.loc[has_e, "ens_prob_05"]
            future.loc[has_e, "p_heavy_20"] = w_ml * future.loc[has_e, "p_heavy_20"] + w_ens * future.loc[has_e, "ens_prob_20"]
            future.loc[has_e, "p90_mm"] = np.maximum(
                w_ml * future.loc[has_e, "p90_mm"] + w_ens * future.loc[has_e, "ens_p90_3h"],
                future.loc[has_e, "p50_mm"],
            )
            future.loc[has_e, "p95_mm"] = np.maximum(
                w_ml * future.loc[has_e, "p95_mm"] + w_ens * future.loc[has_e, "ens_p95_3h"],
                future.loc[has_e, "p90_mm"],
            )
    else:
        for col in ("ens_mean_3h", "ens_std_3h", "ens_p90_3h", "ens_p95_3h", "ens_prob_05", "ens_prob_20"):
            future[col] = np.nan

    # 2. Ajuste transparente de nowcasting GOES-19 ΔTb/Δt (0–6 h = bloques 0 y 1)
    goes_map = _load_goes19_nowcast()
    future["nowcast_boost"] = False
    future["goes19_delta_tb_30m"] = np.nan
    boosted_quebradas: list[str] = []
    for qid, ginfo in goes_map.items():
        if ginfo.get("rapid_cooling"):
            mask_q = future["station_id"] == qid
            if mask_q.any():
                boosted_quebradas.append(qid)
                future.loc[mask_q, "goes19_delta_tb_30m"] = ginfo.get("delta_tb_30m")
                mask_06 = mask_q & (future["block_idx"] <= 1)
                future.loc[mask_06, "p_rain_05"] = np.minimum(0.98, future.loc[mask_06, "p_rain_05"] + 0.12)
                future.loc[mask_06, "p_heavy_20"] = np.minimum(0.95, future.loc[mask_06, "p_heavy_20"] + 0.08)
                future.loc[mask_06, "exp_mm"] = future.loc[mask_06, "exp_mm"] * 1.15
                future.loc[mask_06, "p90_mm"] = future.loc[mask_06, "p90_mm"] * 1.15
                future.loc[mask_06, "p95_mm"] = np.maximum(
                    future.loc[mask_06, "p95_mm"] * 1.15,
                    future.loc[mask_06, "p90_mm"],
                )
                future.loc[mask_06, "nowcast_boost"] = True
    if boosted_quebradas:
        print(f"[NOWCAST] Ajuste 0–6 h GOES-19 ΔTb/Δt aplicado en: {sorted(boosted_quebradas)}")
    else:
        print("[NOWCAST] Ninguna quebrada con enfriamiento rápido activo (Tb <= -20 °C y ΔTb <= -4 °C/30m).")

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
        sum_p95_36h = float(grp36["p95_mm"].sum())
        sum_nwp_36h = float(grp36["nwp_precip_3h"].sum())
        sum_exp_36h = float(grp36["exp_mm"].sum())
        sum_p90_48h = float(grp["p90_mm"].sum())
        sum_p95_48h = float(grp["p95_mm"].sum())
        sum_nwp_48h = float(grp["nwp_precip_3h"].sum())
        sum_exp_48h = float(grp["exp_mm"].sum())
        sum_ens_p90_48h = float(grp["ens_p90_3h"].dropna().sum()) if grp["ens_p90_3h"].notna().any() else None
        max_ens_std_3h = float(grp["ens_std_3h"].dropna().max()) if grp["ens_std_3h"].notna().any() else None
        lvl = alert_level_v13(max_p05, max_p20, max_p90_3h, is_q)
        peak_idx = grp["p90_mm"].idxmax()
        peak_bt_pet = (grp.loc[peak_idx, "block_time"] - pd.Timedelta(hours=5)).strftime("%Y-%m-%d %H:%M PET")
        ginfo = goes_map.get(uid, {})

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
                "cum_p95_36h_mm": round(sum_p95_36h, 2),
                "cum_exp_36h_mm": round(sum_exp_36h, 2),
                "cum_nwp_36h_mm": round(sum_nwp_36h, 2),
                "cum_p90_48h_mm": round(sum_p90_48h, 2),
                "cum_p95_48h_mm": round(sum_p95_48h, 2),
                "cum_exp_48h_mm": round(sum_exp_48h, 2),
                "cum_nwp_48h_mm": round(sum_nwp_48h, 2),
                "cum_ens_p90_48h_mm": round(sum_ens_p90_48h, 2) if sum_ens_p90_48h is not None else None,
                "max_ens_std_3h_mm": round(max_ens_std_3h, 2) if max_ens_std_3h is not None else None,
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
                "blocks": blocks_list,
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
        "model_version": "v1.3-FCST (8 EMAs SENAMHI · Tweedie + Conformal · Ensamble 102m · GOES-19 ΔTb/Δt)",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "forecast_window_start_utc": future["block_time"].min().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "forecast_window_end_utc": future["block_time"].max().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "units_total": len(rows_summary),
        "alert_counts": df_sum["alert_v12"].value_counts().to_dict(),
        "senamhi_live_stations": sen_snap["stations_count"] if sen_snap else None,
        "ens_fused": ens_fused,
        "ens_members": ens_members,
        "conformal_q90_offset": round(conf_q90, 4),
        "conformal_q95_offset": round(conf_q95, 4),
        "nowcast_boosted_quebradas": sorted(boosted_quebradas),
        "summary": df_sum.to_dict(orient="records"),
        "series": unit_series,
    }
    out_json = ROOT / "outputs" / "live_forecast_36h_v12.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"OK: Lima-Rain v1.3-FCST en vivo ({len(rows_summary)} unidades) -> {out_json}")
    print(f"Ventana: {payload['forecast_window_start_utc']} -> {payload['forecast_window_end_utc']}")
    print("Alertas:", payload["alert_counts"])
    print("\n=== TOP 8 QUEBRADAS (v1.3-FCST, 48 h) ===")
    print(
        df_sum[df_sum["type"] == "quebrada"]
        .head(8)[["id", "name", "alert_v12", "max_p_rain_05_pct", "max_p_heavy_20_pct", "cum_exp_48h_mm", "cum_p90_48h_mm", "cum_p95_48h_mm", "cum_nwp_48h_mm"]]
        .to_string(index=False)
    )
    print("\n=== TOP 8 DISTRITOS (v1.3-FCST, 48 h) ===")
    print(
        df_sum[df_sum["type"] == "distrito"]
        .head(8)[["id", "name", "alert_v12", "max_p_rain_05_pct", "max_p_heavy_20_pct", "cum_exp_48h_mm", "cum_p90_48h_mm", "cum_nwp_48h_mm"]]
        .to_string(index=False)
    )
    return payload


if __name__ == "__main__":
    run_live_v13(refresh_senamhi=True)
