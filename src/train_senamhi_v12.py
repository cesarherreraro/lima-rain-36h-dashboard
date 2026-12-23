"""Entrena y evalúa Lima-Rain v1.2 directamente sobre 6 EMAs oficiales de SENAMHI.

Cero fuga de datos:
- ``yaku_2023`` (2023-02-01 a 2023-04-30) es HOLDOUT CIEGO estricto.
- Entrena dos variantes auditables y las compara contra NWP crudo y v1.0/v1.1:
  1. ``v1.2-ERA5`` (10 temporadas: 2017–2022, 2024–2026 + nov–dic 2026) usando
     predictores superficiales consistentes de ``models=era5``.
  2. ``v1.2-FCST`` (pronósticos archivados reales ``historical-forecast-api``
     de 2022, 2024, 2025 y 2026 + nov–dic 2026) usando variables de altura
     (850/700/500 hPa, CAPE), probado a ciegas con pronósticos reales de Yaku 2023.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from evaluate import compute_csi_pod_far, compute_sedi, pinball_loss

VALID_GAUGES = [
    "112181",   # Campo de Marte
    "472AC278", # Von Humboldt
    "111290",   # Ñaña
    "47278214", # Chosica
    "472CE45A", # Matucana
    "472EC742", # San Mateo de Otao
]


def _api_7d(series_3h: pd.Series, k_daily: float = 0.85) -> pd.Series:
    k_3h = k_daily ** (1.0 / 8.0)
    vals = series_3h.fillna(0.0).to_numpy(dtype=float)
    out = np.zeros_like(vals)
    acc = 0.0
    for i, v in enumerate(vals):
        acc = acc * k_3h + v
        out[i] = acc
    return pd.Series(out, index=series_3h.index)


def load_senamhi_3h() -> pd.DataFrame:
    sen = pd.read_csv(ROOT / "data" / "senamhi_ema_hourly_full.csv", dtype={"station_id": str})
    sen = sen[sen["station_id"].isin(VALID_GAUGES) & sen["rain_mmh"].notna()].copy()
    sen["rain_mmh"] = pd.to_numeric(sen["rain_mmh"], errors="coerce")
    sen = sen[sen["rain_mmh"].notna()]
    sen["ts_utc"] = pd.to_datetime(sen["time_utc"])
    sen["block_time"] = sen["ts_utc"].dt.floor("3h")
    g = (
        sen.groupby(["station_id", "station_name", "block_time"], as_index=False)
        .agg(y_obs=("rain_mmh", "sum"), n_hours_obs=("rain_mmh", "count"))
    )
    return g[g["n_hours_obs"] >= 2].copy()


def build_features_era5(df_h: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df = df_h.copy()
    df["station_id"] = df["station_id"].astype(str)
    df["time"] = pd.to_datetime(df["time"]).dt.tz_localize(None)
    df = df.sort_values(["station_id", "time"]).drop_duplicates(subset=["station_id", "time"])
    df["nwp_precip"] = df["nwp_precip"].fillna(0.0).clip(lower=0.0)
    df["dew_dep"] = df["temperature_2m"] - df["dew_point_2m"]
    wrad = np.deg2rad(df["wind_direction_10m"].fillna(0.0))
    df["u10"] = -df["wind_speed_10m"].fillna(0.0) * np.sin(wrad)
    df["v10"] = -df["wind_speed_10m"].fillna(0.0) * np.cos(wrad)
    df["block_time"] = df["time"].dt.floor("3h")

    agg = df.groupby(["station_id", "block_time"], as_index=False).agg(
        elev_m=("elev_m", "first"),
        dist_coast_km=("dist_coast_km", "first"),
        nwp_precip_3h=("nwp_precip", "sum"),
        nwp_precip_max_1h=("nwp_precip", "max"),
        nwp_pos_hours=("nwp_precip", lambda s: int((s >= 0.1).sum())),
        t2m_mean=("temperature_2m", "mean"),
        td2m_mean=("dew_point_2m", "mean"),
        dew_dep_mean=("dew_dep", "mean"),
        rh2m_mean=("relative_humidity_2m", "mean"),
        rh2m_min=("relative_humidity_2m", "min"),
        sp_mean=("surface_pressure", "mean"),
        cloud_mean=("cloud_cover", "mean"),
        ws10_mean=("wind_speed_10m", "mean"),
        u10_mean=("u10", "mean"),
        v10_mean=("v10", "mean"),
        swrad_mean=("shortwave_radiation", "mean"),
    )
    agg = agg.sort_values(["station_id", "block_time"]).reset_index(drop=True)
    agg["log1p_nwp_3h"] = np.log1p(agg["nwp_precip_3h"])
    agg["nwp_x_elev"] = agg["log1p_nwp_3h"] * (agg["elev_m"] / 1000.0)
    agg["nwp_6h_lag"] = agg.groupby("station_id")["nwp_precip_3h"].transform(lambda s: s.rolling(2, min_periods=1).sum())
    agg["nwp_24h_sum"] = agg.groupby("station_id")["nwp_precip_3h"].transform(lambda s: s.rolling(8, min_periods=1).sum())
    agg["nwp_api_7d"] = agg.groupby("station_id")["nwp_precip_3h"].transform(_api_7d)
    agg["nwp_prev_3h"] = agg.groupby("station_id")["nwp_precip_3h"].shift(1).fillna(0.0)
    agg["rh2m_tend_3h"] = agg.groupby("station_id")["rh2m_mean"].diff().fillna(0.0)

    hour_pet = (agg["block_time"].dt.hour - 5) % 24
    agg["hour_sin"] = np.sin(2 * math.pi * hour_pet / 24.0)
    agg["hour_cos"] = np.cos(2 * math.pi * hour_pet / 24.0)
    doy = agg["block_time"].dt.dayofyear
    agg["doy_sin"] = np.sin(2 * math.pi * doy / 365.25)
    agg["doy_cos"] = np.cos(2 * math.pi * doy / 365.25)

    fcols = [
        "nwp_precip_3h", "nwp_precip_max_1h", "nwp_pos_hours", "log1p_nwp_3h",
        "nwp_x_elev", "nwp_6h_lag", "nwp_24h_sum", "nwp_api_7d", "nwp_prev_3h",
        "t2m_mean", "td2m_mean", "dew_dep_mean", "rh2m_mean", "rh2m_min",
        "rh2m_tend_3h", "sp_mean", "cloud_mean", "ws10_mean", "u10_mean", "v10_mean",
        "swrad_mean", "elev_m", "dist_coast_km",
        "hour_sin", "hour_cos", "doy_sin", "doy_cos",
    ]
    return agg, fcols


def build_features_fcst(df_h: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df = df_h.copy()
    df["station_id"] = df["station_id"].astype(str)
    df["time"] = pd.to_datetime(df["time"]).dt.tz_localize(None)
    df = df.sort_values(["station_id", "time"]).drop_duplicates(subset=["station_id", "time"])
    df["nwp_precip"] = df["nwp_precip"].fillna(0.0).clip(lower=0.0)
    df["dew_dep"] = df["temperature_2m"] - df["dew_point_2m"]
    wrad = np.deg2rad(df["wind_direction_500hPa"].fillna(0.0))
    df["u500"] = -df["wind_speed_500hPa"].fillna(0.0) * np.sin(wrad)
    df["v500"] = -df["wind_speed_500hPa"].fillna(0.0) * np.cos(wrad)
    df["block_time"] = df["time"].dt.floor("3h")

    agg = df.groupby(["station_id", "block_time"], as_index=False).agg(
        elev_m=("elev_m", "first"),
        dist_coast_km=("dist_coast_km", "first"),
        nwp_precip_3h=("nwp_precip", "sum"),
        nwp_precip_max_1h=("nwp_precip", "max"),
        nwp_pos_hours=("nwp_precip", lambda s: int((s >= 0.1).sum())),
        t2m_mean=("temperature_2m", "mean"),
        td2m_mean=("dew_point_2m", "mean"),
        dew_dep_mean=("dew_dep", "mean"),
        t850_mean=("temperature_850hPa", "mean"),
        rh850_mean=("relative_humidity_850hPa", "mean"),
        rh700_mean=("relative_humidity_700hPa", "mean"),
        ws500_mean=("wind_speed_500hPa", "mean"),
        u500_mean=("u500", "mean"),
        v500_mean=("v500", "mean"),
        cape_max=("cape", "max"),
    )
    agg = agg.sort_values(["station_id", "block_time"]).reset_index(drop=True)
    agg["log1p_nwp_3h"] = np.log1p(agg["nwp_precip_3h"])
    agg["nwp_x_elev"] = agg["log1p_nwp_3h"] * (agg["elev_m"] / 1000.0)
    agg["virga_idx"] = (agg["rh700_mean"].fillna(50) - agg["rh850_mean"].fillna(50))
    agg["easterly_trasvase"] = (-agg["u500_mean"].fillna(0)).clip(lower=0)
    agg["nwp_6h_lag"] = agg.groupby("station_id")["nwp_precip_3h"].transform(lambda s: s.rolling(2, min_periods=1).sum())
    agg["nwp_24h_sum"] = agg.groupby("station_id")["nwp_precip_3h"].transform(lambda s: s.rolling(8, min_periods=1).sum())
    agg["nwp_api_7d"] = agg.groupby("station_id")["nwp_precip_3h"].transform(_api_7d)
    agg["nwp_prev_3h"] = agg.groupby("station_id")["nwp_precip_3h"].shift(1).fillna(0.0)
    agg["log1p_cape"] = np.log1p(agg["cape_max"].fillna(0.0).clip(lower=0.0))

    hour_pet = (agg["block_time"].dt.hour - 5) % 24
    agg["hour_sin"] = np.sin(2 * math.pi * hour_pet / 24.0)
    agg["hour_cos"] = np.cos(2 * math.pi * hour_pet / 24.0)
    doy = agg["block_time"].dt.dayofyear
    agg["doy_sin"] = np.sin(2 * math.pi * doy / 365.25)
    agg["doy_cos"] = np.cos(2 * math.pi * doy / 365.25)

    fcols = [
        "nwp_precip_3h", "nwp_precip_max_1h", "nwp_pos_hours", "log1p_nwp_3h",
        "nwp_x_elev", "nwp_6h_lag", "nwp_24h_sum", "nwp_api_7d", "nwp_prev_3h",
        "t2m_mean", "td2m_mean", "dew_dep_mean", "t850_mean", "rh850_mean", "rh700_mean",
        "virga_idx", "ws500_mean", "u500_mean", "v500_mean", "easterly_trasvase",
        "log1p_cape", "elev_m", "dist_coast_km",
        "hour_sin", "hour_cos", "doy_sin", "doy_cos",
    ]
    return agg, fcols


def fit_and_eval(df: pd.DataFrame, fcols: list[str], tag: str) -> tuple[dict[str, Any], dict[str, Any]]:
    is_yaku = (df["block_time"] >= "2023-02-01") & (df["block_time"] <= "2023-04-30 23:59:59")
    # Exclude Jan 2023 from train too so Yaku season is cleanly separated
    is_yaku_season = (df["block_time"] >= "2023-01-01") & (df["block_time"] <= "2023-04-30 23:59:59")
    train = df[~is_yaku_season].copy()
    test = df[is_yaku].copy()

    X_tr = train[fcols]
    y_tr = train["y_obs"].to_numpy(dtype=float)
    y_tr05 = (y_tr >= 0.5).astype(int)
    y_tr20 = (y_tr >= 2.0).astype(int)

    X_te = test[fcols]
    y_te = test["y_obs"].to_numpy(dtype=float)
    y_te05 = (y_te >= 0.5).astype(int)
    y_te20 = (y_te >= 2.0).astype(int)
    nwp_te = test["nwp_precip_3h"].to_numpy(dtype=float)

    clf_05 = lgb.LGBMClassifier(
        n_estimators=260, learning_rate=0.03, num_leaves=23, min_child_samples=40,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=2.0,
        random_state=42, verbosity=-1,
    )
    clf_05.fit(X_tr, y_tr05)

    clf_20 = lgb.LGBMClassifier(
        n_estimators=220, learning_rate=0.03, num_leaves=15, min_child_samples=50,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=1.5, reg_lambda=3.0,
        random_state=42, verbosity=-1,
    )
    clf_20.fit(X_tr, y_tr20)

    # Conditional mean + quantile regressors trained on wet blocks (y >= 0.1 mm)
    wet_m = y_tr >= 0.1
    reg_mean = lgb.LGBMRegressor(
        n_estimators=240, learning_rate=0.03, num_leaves=23, min_child_samples=25,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=2.0,
        random_state=42, verbosity=-1,
    )
    reg_mean.fit(X_tr.iloc[wet_m], np.log1p(y_tr[wet_m]))

    reg_p50 = lgb.LGBMRegressor(
        objective="quantile", alpha=0.50, n_estimators=220, learning_rate=0.03,
        num_leaves=15, min_child_samples=40, subsample=0.8, colsample_bytree=0.8,
        random_state=42, verbosity=-1,
    )
    reg_p50.fit(X_tr, y_tr)

    reg_p90 = lgb.LGBMRegressor(
        objective="quantile", alpha=0.90, n_estimators=240, learning_rate=0.03,
        num_leaves=23, min_child_samples=35, subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.5, reg_lambda=1.0, random_state=42, verbosity=-1,
    )
    reg_p90.fit(X_tr, y_tr)

    p05 = clf_05.predict_proba(X_te)[:, 1]
    p20 = clf_20.predict_proba(X_te)[:, 1]
    cond_mu = np.expm1(np.clip(reg_mean.predict(X_te), 0.0, 5.0))
    # Expected 3h rainfall: hurdle P(>=0.5)*E[y|wet] plus small tail allowance
    exp_mm = np.maximum(p05 * cond_mu, 0.0)
    p50 = np.maximum(reg_p50.predict(X_te), 0.0)
    p90 = np.maximum(np.maximum(reg_p90.predict(X_te), p50), 0.0)

    base = float(np.mean(y_te05))
    bs_clim = float(brier_score_loss(y_te05, np.full_like(p05, base)))
    bs_mod = float(brier_score_loss(y_te05, p05))
    bs_nwp = float(brier_score_loss(y_te05, (nwp_te >= 0.5).astype(float)))
    sedi_ml = compute_sedi(y_te20, (p20 >= 0.15).astype(int))
    sedi_nwp = compute_sedi(y_te20, (nwp_te >= 2.0).astype(int))
    corr_ml = float(np.corrcoef(y_te, exp_mm)[0, 1]) if np.std(exp_mm) > 0 else 0.0
    corr_nwp = float(np.corrcoef(y_te, nwp_te)[0, 1]) if np.std(nwp_te) > 0 else 0.0

    # Per-station summary on Yaku 2023 holdout
    by_station = {}
    test_eval = test[["station_name", "elev_m", "y_obs", "nwp_precip_3h"]].copy()
    test_eval["p05"] = p05
    test_eval["exp_mm"] = exp_mm
    test_eval["p90"] = p90
    for sname, grp in test_eval.groupby("station_name"):
        yy = grp["y_obs"].to_numpy(dtype=float)
        pp = grp["p05"].to_numpy(dtype=float)
        ee = grp["exp_mm"].to_numpy(dtype=float)
        q9 = grp["p90"].to_numpy(dtype=float)
        nw = grp["nwp_precip_3h"].to_numpy(dtype=float)
        by_station[sname] = {
            "n_blocks": int(len(grp)),
            "obs_mm": round(float(yy.sum()), 1),
            "nwp_mm": round(float(nw.sum()), 1),
            "pred_exp_mm": round(float(ee.sum()), 1),
            "pred_p90_sum_mm": round(float(q9.sum()), 1),
            "pr_auc_05": round(float(average_precision_score((yy >= 0.5).astype(int), pp)), 4) if (yy >= 0.5).sum() > 0 else None,
            "pr_auc_05_nwp": round(float(average_precision_score((yy >= 0.5).astype(int), nw)), 4) if (yy >= 0.5).sum() > 0 else None,
            "cov90": round(float(np.mean(yy <= q9)), 4),
        }

    # Feature importance top 10
    imp = sorted(
        zip(fcols, clf_05.feature_importances_.tolist()),
        key=lambda x: x[1], reverse=True
    )[:10]

    metrics = {
        "tag": tag,
        "n_train_blocks_3h": int(len(train)),
        "n_train_wet_05": int(y_tr05.sum()),
        "n_train_heavy_20": int(y_tr20.sum()),
        "train_obs_mm": round(float(y_tr.sum()), 1),
        "n_holdout_blocks_3h": int(len(test)),
        "holdout_obs_mm": round(float(y_te.sum()), 1),
        "holdout_nwp_mm": round(float(nwp_te.sum()), 1),
        "holdout_pred_exp_mm": round(float(exp_mm.sum()), 1),
        "pr_auc_05_model": round(float(average_precision_score(y_te05, p05)), 4),
        "pr_auc_05_raw_nwp": round(float(average_precision_score(y_te05, nwp_te)), 4),
        "pr_auc_20_model": round(float(average_precision_score(y_te20, p20)), 4),
        "brier_05_model": round(bs_mod, 4),
        "brier_05_raw_nwp": round(bs_nwp, 4),
        "bss_vs_clim": round(1.0 - bs_mod / max(bs_clim, 1e-6), 4),
        "bss_vs_raw_nwp": round(1.0 - bs_mod / max(bs_nwp, 1e-6), 4),
        "sedi_20_model": round(sedi_ml, 4) if sedi_ml is not None else None,
        "sedi_20_raw_nwp": round(sedi_nwp, 4) if sedi_nwp is not None else None,
        "corr_model": round(corr_ml, 4),
        "corr_raw_nwp": round(corr_nwp, 4),
        "cls_05_thr025": compute_csi_pod_far(y_te05, (p05 >= 0.25).astype(int)),
        "pinball_p50_model": round(pinball_loss(y_te, p50, 0.50), 4),
        "pinball_p50_raw_nwp": round(pinball_loss(y_te, nwp_te, 0.50), 4),
        "pinball_p90_model": round(pinball_loss(y_te, p90, 0.90), 4),
        "pinball_p90_raw_nwp": round(pinball_loss(y_te, nwp_te, 0.90), 4),
        "empirical_p90_coverage": round(float(np.mean(y_te <= p90)), 4),
        "top_features_clf05": [{"feature": k, "importance": int(v)} for k, v in imp],
        "by_station_yaku_2023": by_station,
    }
    bundle = {
        "tag": tag,
        "feature_cols": fcols,
        "clf_05": clf_05,
        "clf_20": clf_20,
        "reg_mean": reg_mean,
        "reg_p50": reg_p50,
        "reg_p90": reg_p90,
    }
    return metrics, bundle


def main() -> None:
    sen3 = load_senamhi_3h()
    print(f"SENAMHI 3h oficiales (6 EMAs): {len(sen3)} bloques | {sen3['y_obs'].sum():.1f} mm")
    print(f"Rango fechas SENAMHI: {sen3['block_time'].min()} -> {sen3['block_time'].max()}")

    # 1. v1.2-ERA5 (10 temporadas: 2017–2026)
    era_h = pd.read_pickle(ROOT / "data" / "senamhi_6st_era5_2017_2026.pkl")
    era_f, era_cols = build_features_era5(era_h)
    era_m = era_f.merge(sen3, on=["station_id", "block_time"], how="inner")
    print(f"\n[v1.2-ERA5] Emparejados: {len(era_m)} bloques 3h")
    m_era, b_era = fit_and_eval(era_m, era_cols, "v1.2-ERA5 (2017-2022 + 2024-2026 -> Yaku 2023 ciego)")
    joblib.dump(b_era, ROOT / "models" / "senamhi_v12_era5.joblib")

    # 2. v1.2-FCST (pronósticos archivados reales 2022, 2024–2026 -> Yaku 2023 ciego)
    fc_h = pd.read_pickle(ROOT / "data" / "senamhi_6st_histfcst_2022_2026.pkl")
    fc_f, fc_cols = build_features_fcst(fc_h)
    fc_m = fc_f.merge(sen3, on=["station_id", "block_time"], how="inner")
    print(f"[v1.2-FCST] Emparejados: {len(fc_m)} bloques 3h")
    m_fc, b_fc = fit_and_eval(fc_m, fc_cols, "v1.2-FCST (2022 + 2024-2026 -> Yaku 2023 ciego)")
    joblib.dump(b_fc, ROOT / "models" / "senamhi_v12_fcst.joblib")

    report = {
        "senamhi_total_3h_blocks": int(len(sen3)),
        "senamhi_total_obs_mm": round(float(sen3["y_obs"].sum()), 1),
        "v1_2_era5": m_era,
        "v1_2_fcst": m_fc,
    }
    out_path = ROOT / "outputs" / "senamhi_v12_report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== RESULTADOS HOLDOUT CIEGO YAKU 2023 (6 EMAs OFICIALES SENAMHI) ===")
    for m in (m_era, m_fc):
        print(f"\n>> {m['tag']}")
        print(f"   Train: {m['n_train_blocks_3h']} bloques (wet={m['n_train_wet_05']}, heavy={m['n_train_heavy_20']}, sum={m['train_obs_mm']} mm)")
        print(f"   PR-AUC(>=0.5): {m['pr_auc_05_model']:.4f}  (NWP crudo: {m['pr_auc_05_raw_nwp']:.4f})")
        print(f"   PR-AUC(>=2.0): {m['pr_auc_20_model']:.4f}")
        print(f"   Brier(>=0.5):  {m['brier_05_model']:.4f}  (NWP crudo: {m['brier_05_raw_nwp']:.4f}) | BSS vs clim: {m['bss_vs_clim']:+.4f}")
        print(f"   SEDI(>=2.0):   {m['sedi_20_model']}  (NWP crudo: {m['sedi_20_raw_nwp']})")
        print(f"   Pinball P90:   {m['pinball_p90_model']:.4f}  (NWP crudo: {m['pinball_p90_raw_nwp']:.4f}) | Cov90: {m['empirical_p90_coverage']:.3f}")
        print(f"   Corr r:        {m['corr_model']:.4f}  (NWP crudo: {m['corr_raw_nwp']:.4f})")
        print(f"   Sum mm:        pred={m['holdout_pred_exp_mm']:.1f} / obs={m['holdout_obs_mm']:.1f} (NWP={m['holdout_nwp_mm']:.1f})")
        for sn, sm in m["by_station_yaku_2023"].items():
            print(f"      - {sn:18s}: obs={sm['obs_mm']:5.1f} nwp={sm['nwp_mm']:5.1f} ml={sm['pred_exp_mm']:5.1f} | PR-AUC={sm['pr_auc_05']} (nwp={sm['pr_auc_05_nwp']}) | cov90={sm['cov90']}")


if __name__ == "__main__":
    main()
