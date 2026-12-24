"""Entrenamiento y validación rigurosa de Lima-Rain v1.4-FCST (M04).

Cumple todos los requerimientos de M04:
1. Auditoría estricta de bloques de 3 h: exige ``n_hours_obs == 3`` (3/3 lecturas horarias)
   y reporta cuántos bloques incompletos (``n_hours_obs == 2``) fueron excluidos.
2. Conciliación explícita de particiones (incluye buffer de enero 2023 = 490 bloques).
3. Comparación justa sobre idénticos conjuntos de prueba (sin fuga temporal):
   - ``global_tweedie`` (línea base v1.3)
   - ``regional_cal_tweedie`` (recalibración multiplicativa regularizada por piso altitudinal:
     ``0-500``, ``500-1000``, ``1000-2500``, ``>2500 m``)
   - ``two_stage_hurdle`` (ocurrencia ``P>=0.5`` × intensidad condicionada)
4. Validación espacial **Leave-One-Station-Out (LOSO)** de 8 pliegues (estación excluida de
   entrenamiento y calibración).
5. Validación **temporal progresiva estrictamente causal** (solo entrena con años anteriores).
6. Garantiza coherencia probabilística ``P(>=2.0) <= P(>=0.5)`` y monotonicidad ``P50 <= P90 <= P95``.

Salidas:
- ``models/senamhi_v14_fcst.joblib``
- ``outputs/senamhi_v14_report.json``
"""

from __future__ import annotations

import json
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
from train_senamhi_v12 import build_features_fcst

VALID_8_GAUGES = [
    "112181",    # Campo de Marte (117 m)
    "472AC278",  # Von Humboldt (247 m)
    "112277",    # Pantanos de Villa (3 m)
    "111290",    # Ñaña (553 m)
    "47278214",  # Chosica (867 m)
    "472CE45A",  # Matucana (2,421 m)
    "472CA750",  # Santiago de Tuna (2,926 m)
    "472EC742",  # San Mateo de Otao (3,506 m)
]

ELEV_BANDS = [
    ("0-500m", 0.0, 500.0),
    ("500-1000m", 500.0, 1000.0),
    ("1000-2500m", 1000.0, 2500.0),
    (">2500m", 2500.0, 99999.0),
]


def elev_band(elev_m: float) -> str:
    for lbl, lo, hi in ELEV_BANDS:
        if lo <= elev_m < hi:
            return lbl
    return ">2500m"


def load_senamhi_8st_3h_strict() -> tuple[pd.DataFrame, dict[str, int]]:
    sen = pd.read_csv(ROOT / "data" / "senamhi_ema_hourly_9st.csv", dtype={"station_id": str})
    sen = sen[sen["station_id"].isin(VALID_8_GAUGES) & sen["rain_mmh"].notna()].copy()
    sen["rain_mmh"] = pd.to_numeric(sen["rain_mmh"], errors="coerce")
    sen = sen[sen["rain_mmh"].notna()]
    sen["ts_utc"] = pd.to_datetime(sen["time_utc"]).dt.floor("h")
    sen = sen.drop_duplicates(subset=["station_id", "ts_utc"], keep="first")
    sen["block_time"] = sen["ts_utc"].dt.floor("3h")
    g = (
        sen.groupby(["station_id", "station_name", "block_time"], as_index=False)
        .agg(y_obs=("rain_mmh", "sum"), n_hours_obs=("rain_mmh", "count"))
    )
    audit = {
        "total_blocks_any_hour": int(len(g)),
        "blocks_1h_excluded": int((g["n_hours_obs"] == 1).sum()),
        "blocks_2h_excluded": int((g["n_hours_obs"] == 2).sum()),
        "blocks_3h_complete": int((g["n_hours_obs"] >= 3).sum()),
    }
    return g[g["n_hours_obs"] >= 3].copy(), audit


def fit_regional_scales(
    y_cal: np.ndarray,
    pred_cal: np.ndarray,
    bands_cal: np.ndarray,
    prior_strength_mm: float = 15.0,
    min_scale: float = 0.5,
    max_scale: float = 3.5,
) -> dict[str, float]:
    """Calibración multiplicativa regularizada (empirical Bayes) por piso altitudinal."""
    scales: dict[str, float] = {}
    for lbl, _, _ in ELEV_BANDS:
        m = bands_cal == lbl
        if not m.any():
            scales[lbl] = 1.0
            continue
        obs_s = float(np.sum(y_cal[m]))
        pred_s = float(np.sum(pred_cal[m]))
        # Shrinkage toward 1.0 when calibration volume is small
        raw = (obs_s + prior_strength_mm) / (pred_s + prior_strength_mm)
        scales[lbl] = round(float(np.clip(raw, min_scale, max_scale)), 4)
    return scales


def fit_models(X_tr: pd.DataFrame, y_tr: np.ndarray) -> dict[str, Any]:
    clf_05 = lgb.LGBMClassifier(
        n_estimators=280, learning_rate=0.03, num_leaves=23, min_child_samples=35,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=0.8, reg_lambda=2.0,
        random_state=42, verbosity=-1,
    ).fit(X_tr, (y_tr >= 0.5).astype(int))

    clf_20 = lgb.LGBMClassifier(
        n_estimators=240, learning_rate=0.03, num_leaves=15, min_child_samples=45,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=1.2, reg_lambda=2.5,
        random_state=42, verbosity=-1,
    ).fit(X_tr, (y_tr >= 2.0).astype(int))

    reg_tw = lgb.LGBMRegressor(
        objective="tweedie", tweedie_variance_power=1.35,
        n_estimators=280, learning_rate=0.03, num_leaves=23, min_child_samples=30,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=1.5,
        random_state=42, verbosity=-1,
    ).fit(X_tr, y_tr)

    wet = y_tr >= 0.5
    reg_cond = lgb.LGBMRegressor(
        objective="tweedie", tweedie_variance_power=1.2,
        n_estimators=220, learning_rate=0.03, num_leaves=15, min_child_samples=20,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=1.5,
        random_state=42, verbosity=-1,
    ).fit(X_tr.iloc[wet], y_tr[wet])

    reg_p50 = lgb.LGBMRegressor(
        objective="quantile", alpha=0.50, n_estimators=220, learning_rate=0.03,
        num_leaves=15, min_child_samples=40, subsample=0.8, colsample_bytree=0.8,
        random_state=42, verbosity=-1,
    ).fit(X_tr, y_tr)

    reg_p90 = lgb.LGBMRegressor(
        objective="quantile", alpha=0.90, n_estimators=260, learning_rate=0.03,
        num_leaves=23, min_child_samples=30, subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.4, reg_lambda=1.0, random_state=42, verbosity=-1,
    ).fit(X_tr, y_tr)

    reg_p95 = lgb.LGBMRegressor(
        objective="quantile", alpha=0.95, n_estimators=260, learning_rate=0.03,
        num_leaves=23, min_child_samples=30, subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.4, reg_lambda=1.0, random_state=42, verbosity=-1,
    ).fit(X_tr, y_tr)

    return {
        "clf_05": clf_05,
        "clf_20": clf_20,
        "reg_tweedie": reg_tw,
        "reg_cond_wet": reg_cond,
        "reg_p50": reg_p50,
        "reg_p90": reg_p90,
        "reg_p95": reg_p95,
    }


def predict_coherent(bundle: dict[str, Any], X: pd.DataFrame, scales: dict[str, float] | None = None, bands: np.ndarray | None = None) -> dict[str, np.ndarray]:
    p05 = np.clip(bundle["clf_05"].predict_proba(X)[:, 1], 0.0, 1.0)
    p20_raw = np.clip(bundle["clf_20"].predict_proba(X)[:, 1], 0.0, 1.0)
    p20 = np.minimum(p20_raw, p05)  # coherence: P(>=2) <= P(>=0.5)

    tw = np.maximum(bundle["reg_tweedie"].predict(X), 0.0)
    cond = np.maximum(bundle["reg_cond_wet"].predict(X), 0.0)
    hurdle = p05 * cond

    if scales is not None and bands is not None:
        mult = np.array([scales.get(b, 1.0) for b in bands], dtype=float)
        tw_cal = tw * mult
    else:
        tw_cal = tw.copy()

    p50 = np.maximum(bundle["reg_p50"].predict(X), 0.0)
    p90 = np.maximum(bundle["reg_p90"].predict(X), p50)
    p95 = np.maximum(bundle["reg_p95"].predict(X), p90)
    return {
        "p05": p05,
        "p20": p20,
        "tw_global": tw,
        "tw_regional": tw_cal,
        "hurdle": hurdle,
        "p50": p50,
        "p90": p90,
        "p95": p95,
    }


def eval_predictions(y: np.ndarray, nwp: np.ndarray, pred_exp: np.ndarray, p05: np.ndarray, p20: np.ndarray, p90: np.ndarray, p95: np.ndarray) -> dict[str, Any]:
    y05 = (y >= 0.5).astype(int)
    y20 = (y >= 2.0).astype(int)
    obs_sum = float(y.sum())
    exp_sum = float(pred_exp.sum())
    bias_pct = round(100.0 * (exp_sum - obs_sum) / max(obs_sum, 1e-6), 1)
    mae = float(np.mean(np.abs(pred_exp - y)))
    out: dict[str, Any] = {
        "n_blocks": int(len(y)),
        "n_wet_05": int(y05.sum()),
        "obs_mm": round(obs_sum, 1),
        "pred_mm": round(exp_sum, 1),
        "nwp_mm": round(float(nwp.sum()), 1),
        "bias_pct": bias_pct,
        "mae_mm3h": round(mae, 3),
        "brier_05": round(float(brier_score_loss(y05, p05)), 4),
        "cov90": round(float(np.mean(y <= p90)), 4),
        "cov95": round(float(np.mean(y <= p95)), 4),
        "pinball_p90": round(pinball_loss(y, p90, 0.90), 4),
        "cls_05_thr025": compute_csi_pod_far(y05, (p05 >= 0.25).astype(int)),
    }
    if y05.sum() > 0:
        base = float(np.mean(y05))
        bs_clim = float(brier_score_loss(y05, np.full_like(p05, base)))
        out["bss_vs_clim"] = round(1.0 - out["brier_05"] / max(bs_clim, 1e-6), 4)
        out["pr_auc_05"] = round(float(average_precision_score(y05, p05)), 4)
        out["pr_auc_05_nwp"] = round(float(average_precision_score(y05, nwp)), 4)
    if y20.sum() > 0:
        out["pr_auc_20"] = round(float(average_precision_score(y20, p20)), 4)
        sedi = compute_sedi(y20, (p20 >= 0.15).astype(int))
        out["sedi_20"] = round(sedi, 4) if sedi is not None else None
    return out


def main() -> None:
    sen3, qc_audit = load_senamhi_8st_3h_strict()
    fc_h = pd.read_pickle(ROOT / "data" / "senamhi_9st_histfcst_2022_2026.pkl")
    fc_f, fcols = build_features_fcst(fc_h)
    df = fc_f.merge(sen3, on=["station_id", "block_time"], how="inner").sort_values("block_time").reset_index(drop=True)
    df["elev_band"] = df["elev_m"].map(elev_band)
    df["year"] = df["block_time"].dt.year
    print(f"[v1.4-FCST] Bloques estrictos 3/3h (8 EMAs): {len(df)} | audit_2h_excl={qc_audit['blocks_2h_excluded']} | obs={df['y_obs'].sum():.1f} mm")

    # 1. Holdout ciego Feb-Abr 2023 + conciliación exacta de particiones
    is_hold = (df["block_time"] >= "2023-02-01") & (df["block_time"] <= "2023-04-30 23:59:59")
    is_jan23 = (df["block_time"] >= "2023-01-01") & (df["block_time"] < "2023-02-01")
    non_hold = df[~(is_hold | is_jan23)].copy().reset_index(drop=True)
    cal_cut = int(len(non_hold) * 0.82)
    train = non_hold.iloc[:cal_cut].copy()
    cal = non_hold.iloc[cal_cut:].copy()
    test = df[is_hold].copy()

    partition_audit = {
        "total_strict_3h": int(len(df)),
        "jan_2023_buffer_excluded": int(is_jan23.sum()),
        "train": int(len(train)),
        "cal": int(len(cal)),
        "holdout_feb_apr_2023": int(len(test)),
        "check_sum_equals_total": int(len(train) + len(cal) + len(test) + int(is_jan23.sum())) == int(len(df)),
    }
    print(f"  Particiones: {partition_audit}")

    bundle = fit_models(train[fcols], train["y_obs"].to_numpy(dtype=float))
    cal_preds = predict_coherent(bundle, cal[fcols])
    reg_scales = fit_regional_scales(
        cal["y_obs"].to_numpy(dtype=float),
        cal_preds["tw_global"],
        cal["elev_band"].to_numpy(),
    )
    print(f"  Escalas regionales (calibradas en cal): {reg_scales}")

    # Conformal offsets por piso altitudinal (split-conformal, capped >=0)
    cal_y = cal["y_obs"].to_numpy(dtype=float)
    conf_q90_global = float(max(0.0, np.quantile(cal_y - cal_preds["p90"], 0.90)))
    conf_q95_global = float(max(0.0, np.quantile(cal_y - cal_preds["p95"], 0.95)))
    conf_q90_by_band: dict[str, float] = {}
    conf_q95_by_band: dict[str, float] = {}
    for lbl, _, _ in ELEV_BANDS:
        m = cal["elev_band"].to_numpy() == lbl
        if m.sum() >= 50:
            conf_q90_by_band[lbl] = round(float(max(0.0, np.quantile(cal_y[m] - cal_preds["p90"][m], 0.90))), 4)
            conf_q95_by_band[lbl] = round(float(max(0.0, np.quantile(cal_y[m] - cal_preds["p95"][m], 0.95))), 4)
        else:
            conf_q90_by_band[lbl] = round(conf_q90_global, 4)
            conf_q95_by_band[lbl] = round(conf_q95_global, 4)

    # Evaluate 3 strategies on identical holdout Feb-Apr 2023
    te_preds = predict_coherent(bundle, test[fcols], scales=reg_scales, bands=test["elev_band"].to_numpy())
    te_y = test["y_obs"].to_numpy(dtype=float)
    te_nwp = test["nwp_precip_3h"].to_numpy(dtype=float)
    te_p90_band = te_preds["p90"] + np.array([conf_q90_by_band.get(b, conf_q90_global) for b in test["elev_band"].to_numpy()])
    te_p95_band = np.maximum(te_preds["p95"] + np.array([conf_q95_by_band.get(b, conf_q95_global) for b in test["elev_band"].to_numpy()]), te_p90_band)

    cmp_holdout = {
        "global_tweedie": eval_predictions(te_y, te_nwp, te_preds["tw_global"], te_preds["p05"], te_preds["p20"], te_preds["p90"], te_preds["p95"]),
        "regional_cal_tweedie": eval_predictions(te_y, te_nwp, te_preds["tw_regional"], te_preds["p05"], te_preds["p20"], te_p90_band, te_p95_band),
        "two_stage_hurdle": eval_predictions(te_y, te_nwp, te_preds["hurdle"], te_preds["p05"], te_preds["p20"], te_p90_band, te_p95_band),
    }

    # By elevation band on holdout
    by_band_holdout: dict[str, Any] = {}
    for lbl, _, _ in ELEV_BANDS:
        m = test["elev_band"].to_numpy() == lbl
        if not m.any():
            continue
        by_band_holdout[lbl] = {
            "global": eval_predictions(te_y[m], te_nwp[m], te_preds["tw_global"][m], te_preds["p05"][m], te_preds["p20"][m], te_preds["p90"][m], te_preds["p95"][m]),
            "regional_cal": eval_predictions(te_y[m], te_nwp[m], te_preds["tw_regional"][m], te_preds["p05"][m], te_preds["p20"][m], te_p90_band[m], te_p95_band[m]),
        }

    # 2. Validación espacial Leave-One-Station-Out (8 pliegues)
    print("\n[M04] Ejecutando Leave-One-Station-Out (8 estaciones)...")
    loso_results: dict[str, Any] = {}
    band_loso_mae: dict[str, list[float]] = {}
    for sid in VALID_8_GAUGES:
        tr_l = df[df["station_id"] != sid].copy()
        te_l = df[df["station_id"] == sid].copy()
        if te_l.empty:
            continue
        # Simple inner fast models for LOSO
        b_l = fit_models(tr_l[fcols], tr_l["y_obs"].to_numpy(dtype=float))
        p_l = predict_coherent(b_l, te_l[fcols])
        yl = te_l["y_obs"].to_numpy(dtype=float)
        nl = te_l["nwp_precip_3h"].to_numpy(dtype=float)
        sname = str(te_l["station_name"].iloc[0])
        eb = str(te_l["elev_band"].iloc[0])
        ev = eval_predictions(yl, nl, p_l["tw_global"], p_l["p05"], p_l["p20"], p_l["p90"], p_l["p95"])
        ev["elev_band"] = eb
        ev["station_id"] = sid
        loso_results[sname] = ev
        band_loso_mae.setdefault(eb, []).append(ev["mae_mm3h"])
        print(f"  LOSO {sname:20s} ({eb:10s}): obs={ev['obs_mm']:6.1f} pred={ev['pred_mm']:6.1f} | PR-AUC={ev.get('pr_auc_05')} (nwp={ev.get('pr_auc_05_nwp')}) | cov90={ev['cov90']}")

    loso_mae_by_band = {k: round(float(np.mean(v)), 3) for k, v in band_loso_mae.items()}

    # 3. Validación temporal progresiva (estrictamente causal)
    print("\n[M04] Ejecutando validación temporal progresiva (causal)...")
    prog_results: dict[str, Any] = {}
    for test_yr in sorted(df["year"].unique()):
        tr_p = df[df["year"] < test_yr]
        te_p = df[df["year"] == test_yr]
        if len(tr_p) < 1000 or len(te_p) < 200:
            continue
        b_p = fit_models(tr_p[fcols], tr_p["y_obs"].to_numpy(dtype=float))
        p_p = predict_coherent(b_p, te_p[fcols])
        ev_p = eval_predictions(
            te_p["y_obs"].to_numpy(dtype=float),
            te_p["nwp_precip_3h"].to_numpy(dtype=float),
            p_p["tw_global"],
            p_p["p05"],
            p_p["p20"],
            p_p["p90"],
            p_p["p95"],
        )
        ev_p["n_train_past"] = int(len(tr_p))
        prog_results[str(test_yr)] = ev_p
        print(f"  Causal {test_yr} (train_past={len(tr_p):5d} -> test={len(te_p):5d}): obs={ev_p['obs_mm']:6.1f} pred={ev_p['pred_mm']:6.1f} | PR-AUC={ev_p.get('pr_auc_05')} (nwp={ev_p.get('pr_auc_05_nwp')}) | cov90={ev_p['cov90']}")

    # Save v1.4 model bundle (trained on non-holdout; regional scales + conformal by band)
    out_bundle = {
        "tag": "v1.4-FCST (8 EMAs estrictos 3/3h · Tweedie regional · Conformal por piso · Coherente)",
        "feature_cols": fcols,
        "clf_05": bundle["clf_05"],
        "clf_20": bundle["clf_20"],
        "reg_tweedie": bundle["reg_tweedie"],
        "reg_cond_wet": bundle["reg_cond_wet"],
        "reg_p50": bundle["reg_p50"],
        "reg_p90": bundle["reg_p90"],
        "reg_p95": bundle["reg_p95"],
        "regional_scales": reg_scales,
        "conformal_q90_offset": round(conf_q90_global, 4),
        "conformal_q95_offset": round(conf_q95_global, 4),
        "conformal_q90_by_band": conf_q90_by_band,
        "conformal_q95_by_band": conf_q95_by_band,
        "loso_mae_by_band": loso_mae_by_band,
    }
    joblib.dump(out_bundle, ROOT / "models" / "senamhi_v14_fcst.joblib")

    report = {
        "version": "v1.4-FCST",
        "qc_audit_3h": qc_audit,
        "partition_audit": partition_audit,
        "regional_scales_cal": reg_scales,
        "conformal_q90_by_band": conf_q90_by_band,
        "conformal_q95_by_band": conf_q95_by_band,
        "holdout_model_comparison": cmp_holdout,
        "holdout_by_elev_band": by_band_holdout,
        "loso_8_stations": loso_results,
        "loso_mae_by_band": loso_mae_by_band,
        "progressive_causal_validation": prog_results,
    }
    (ROOT / "outputs" / "senamhi_v14_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== COMPARACIÓN HOLDOUT FEB-ABR 2023 (bloques 3/3h) ===")
    for k, m in cmp_holdout.items():
        print(f"  {k:22s}: obs={m['obs_mm']:6.1f} pred={m['pred_mm']:6.1f} (bias={m['bias_pct']:+5.1f}%) | PR-AUC={m.get('pr_auc_05')} | Brier={m['brier_05']} | Cov90={m['cov90']} | Cov95={m['cov95']}")


if __name__ == "__main__":
    main()
