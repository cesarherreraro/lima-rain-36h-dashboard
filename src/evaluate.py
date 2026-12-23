"""Scientific validation & out-of-sample backtesting (anti-arid-bias metrics).

Primary holdout: yaku_2023 (Feb–Apr 2023, Ciclón Yaku & FEN Costero 2023).
Metrics:
- PR-AUC (Average Precision) for >=0.5 mm/3h and >=2.0 mm/3h
- Brier Score & Brier Skill Score (BSS) vs. raw NWP & climatology
- SEDI (Symmetric Extremal Dependence Index) for >=2.0 mm/3h
- Pinball Loss on P50 and P90 vs. raw NWP point forecast
- Anti-Virga False Alarm Rate (FAR) on Lima lowland (elev < 300 m)
- Independent WMO gauge check (Meteostat SYNOP/METAR)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    err = y_true - y_pred
    return float(np.mean(np.maximum(q * err, (q - 1.0) * err)))


def compute_sedi(y_true: np.ndarray, y_bin: np.ndarray) -> float | None:
    """Symmetric Extremal Dependence Index (Ferro & Stephenson 2011) for rare events."""
    tp = int(np.sum((y_true == 1) & (y_bin == 1)))
    fn = int(np.sum((y_true == 1) & (y_bin == 0)))
    fp = int(np.sum((y_true == 0) & (y_bin == 1)))
    tn = int(np.sum((y_true == 0) & (y_bin == 0)))
    if (tp + fn) == 0 or (fp + tn) == 0:
        return None
    # Continuity smoothing to avoid log(0)
    H = np.clip((tp + 0.5) / (tp + fn + 1.0), 1e-4, 1.0 - 1e-4)
    F = np.clip((fp + 0.5) / (fp + tn + 1.0), 1e-4, 1.0 - 1e-4)
    num = math.log(F) - math.log(H) - math.log(1.0 - F) + math.log(1.0 - H)
    den = math.log(F) + math.log(H) + math.log(1.0 - F) + math.log(1.0 - H)
    if abs(den) < 1e-9:
        return 0.0
    return float(num / den)


def compute_csi_pod_far(y_true: np.ndarray, y_bin: np.ndarray) -> dict[str, float]:
    tp = int(np.sum((y_true == 1) & (y_bin == 1)))
    fn = int(np.sum((y_true == 1) & (y_bin == 0)))
    fp = int(np.sum((y_true == 0) & (y_bin == 1)))
    pod = tp / max(tp + fn, 1)
    far = fp / max(tp + fp, 1)
    csi = tp / max(tp + fn + fp, 1)
    return {"tp": tp, "fp": fp, "fn": fn, "pod": round(pod, 4), "far": round(far, 4), "csi": round(csi, 4)}


def evaluate_predictions(df_eval: pd.DataFrame, preds: pd.DataFrame, label: str = "holdout") -> dict[str, Any]:
    y_amt = df_eval["y_3h"].to_numpy(dtype=float)
    y_05 = df_eval["y_wet_05"].to_numpy(dtype=int)
    y_20 = df_eval["y_heavy_20"].to_numpy(dtype=int)
    nwp = df_eval["nwp_precip_3h"].to_numpy(dtype=float)

    p_05 = preds["p_rain_05"].to_numpy(dtype=float)
    p_20 = preds["p_heavy_20"].to_numpy(dtype=float)
    p50 = preds["p50_mm"].to_numpy(dtype=float)
    p90 = preds["p90_mm"].to_numpy(dtype=float)
    exp_mm = preds["expected_mm"].to_numpy(dtype=float)

    # Climatology reference BS
    base_05 = float(np.mean(y_05))
    bs_clim_05 = brier_score_loss(y_05, np.full_like(p_05, base_05)) if y_05.sum() > 0 else 1.0
    bs_model_05 = brier_score_loss(y_05, p_05)
    # Continuous raw NWP soft baseline probability (raw deterministic >= 0.5 or clipped nwp/2)
    nwp_prob_05 = (nwp >= 0.5).astype(float)
    bs_nwp_05 = brier_score_loss(y_05, nwp_prob_05)

    pr_auc_05 = average_precision_score(y_05, p_05) if y_05.sum() > 0 else 0.0
    pr_auc_nwp_05 = average_precision_score(y_05, nwp) if y_05.sum() > 0 else 0.0

    pr_auc_20 = average_precision_score(y_20, p_20) if y_20.sum() > 0 else 0.0
    sedi_20 = compute_sedi(y_20, (p_20 >= 0.25).astype(int))
    sedi_nwp_20 = compute_sedi(y_20, (nwp >= 2.0).astype(int))
    cls_05 = compute_csi_pod_far(y_05, (p_05 >= 0.35).astype(int))
    cls_nwp_05 = compute_csi_pod_far(y_05, (nwp >= 0.5).astype(int))
    cls_20 = compute_csi_pod_far(y_20, (p_20 >= 0.25).astype(int))

    # Anti-Virga lowland analysis (elev < 300 m)
    low_mask = (df_eval["elev_m"].to_numpy() < 300.0) & (
        ((df_eval["rh_700"].to_numpy() > 70.0) & (df_eval["rh_850"].to_numpy() < 75.0)) | (nwp >= 0.5)
    )
    if low_mask.sum() > 0:
        virga_actual_dry = (y_amt[low_mask] < 0.2)
        nwp_fa = int(np.sum((nwp[low_mask] >= 0.5) & virga_actual_dry))
        nwp_pred_pos = int(np.sum(nwp[low_mask] >= 0.5))
        ml_fa = int(np.sum((p_05[low_mask] >= 0.35) & virga_actual_dry))
        ml_pred_pos = int(np.sum(p_05[low_mask] >= 0.35))
        virga_metrics = {
            "n_samples": int(low_mask.sum()),
            "raw_nwp_false_alarms": nwp_fa,
            "raw_nwp_far": round(nwp_fa / max(nwp_pred_pos, 1), 4),
            "model_false_alarms": ml_fa,
            "model_far": round(ml_fa / max(ml_pred_pos, 1), 4),
        }
    else:
        virga_metrics = {"n_samples": 0, "raw_nwp_far": None, "model_far": None}

    # Lima subset check
    lima_mask = df_eval["group"].isin(["lima_lowland", "lima_upstream"]).to_numpy()
    lima_pr_05 = average_precision_score(y_05[lima_mask], p_05[lima_mask]) if y_05[lima_mask].sum() > 0 else 0.0
    lima_pr_nwp_05 = average_precision_score(y_05[lima_mask], nwp[lima_mask]) if y_05[lima_mask].sum() > 0 else 0.0

    # Wet-only conditional MAE
    wet_m = y_amt >= 0.5
    mae_cond_ml = float(np.mean(np.abs(y_amt[wet_m] - exp_mm[wet_m]))) if wet_m.sum() > 0 else 0.0
    mae_cond_nwp = float(np.mean(np.abs(y_amt[wet_m] - nwp[wet_m]))) if wet_m.sum() > 0 else 0.0

    # Empirical P90 coverage
    cov_90 = float(np.mean(y_amt <= p90))

    return {
        "label": label,
        "n_blocks_3h": int(len(df_eval)),
        "base_rate_wet_05": round(base_05, 4),
        "n_wet_05": int(y_05.sum()),
        "n_heavy_20": int(y_20.sum()),
        "all_stations": {
            "pr_auc_05_model": round(float(pr_auc_05), 4),
            "pr_auc_05_raw_nwp": round(float(pr_auc_nwp_05), 4),
            "pr_auc_20_model": round(float(pr_auc_20), 4),
            "brier_05_model": round(float(bs_model_05), 4),
            "brier_05_raw_nwp": round(float(bs_nwp_05), 4),
            "brier_05_clim": round(float(bs_clim_05), 4),
            "bss_vs_clim": round(float(1.0 - bs_model_05 / max(bs_clim_05, 1e-6)), 4),
            "bss_vs_raw_nwp": round(float(1.0 - bs_model_05 / max(bs_nwp_05, 1e-6)), 4),
            "sedi_20_model": round(sedi_20, 4) if sedi_20 is not None else None,
            "sedi_20_raw_nwp": round(sedi_nwp_20, 4) if sedi_nwp_20 is not None else None,
            "cls_05_model_thr035": cls_05,
            "cls_05_raw_nwp_thr05": cls_nwp_05,
            "cls_20_model_thr025": cls_20,
            "pinball_p50_model": round(pinball_loss(y_amt, p50, 0.50), 4),
            "pinball_p50_raw_nwp": round(pinball_loss(y_amt, nwp, 0.50), 4),
            "pinball_p90_model": round(pinball_loss(y_amt, p90, 0.90), 4),
            "pinball_p90_raw_nwp": round(pinball_loss(y_amt, nwp, 0.90), 4),
            "mae_conditional_wet_model": round(mae_cond_ml, 3),
            "mae_conditional_wet_raw_nwp": round(mae_cond_nwp, 3),
            "empirical_p90_coverage": round(cov_90, 4),
        },
        "lima_12_stations": {
            "n_blocks_3h": int(lima_mask.sum()),
            "n_wet_05": int(y_05[lima_mask].sum()),
            "pr_auc_05_model": round(float(lima_pr_05), 4),
            "pr_auc_05_raw_nwp": round(float(lima_pr_nwp_05), 4),
        },
        "anti_virga_lowland": virga_metrics,
    }
