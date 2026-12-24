"""Evaluación y optimización de alertas (M06, v1.4).

Reconstruye el semáforo de 4 niveles (``VERDE``, ``AMARILLO``, ``NARANJA``, ``ROJO``)
sobre los bloques históricos estrictos 3/3 h de las 8 EMAs oficiales SENAMHI:
1. Evalúa los umbrales vigentes de ``v1.3`` (referencia).
2. Evalúa un conjunto candidato ajustado SOLO en ``cal`` (nunca en ``test``) para
   reducir omisiones en ``VERDE`` (lluvia >= 2.0 mm/3h clasificada como VERDE).
3. Reporta matriz de confusión por nivel, ``POD``, ``FAR``, ``CSI`` y tasa de omisión,
   guardando ``outputs/alerts_eval_v14.json`` sin modificar producción hasta revisión.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from train_senamhi_v12 import build_features_fcst
from train_senamhi_v14 import elev_band, load_senamhi_8st_3h_strict, predict_coherent

LEVELS = ["VERDE", "AMARILLO", "NARANJA", "ROJO"]


def classify_obs_level(y_mm3h: np.ndarray) -> np.ndarray:
    """Categoría meteorológica observada (separada de impacto hidráulico/huaycos)."""
    out = np.full(len(y_mm3h), "VERDE", dtype=object)
    out[y_mm3h >= 0.5] = "AMARILLO"
    out[y_mm3h >= 2.0] = "NARANJA"
    out[y_mm3h >= 6.0] = "ROJO"
    return out


def classify_pred_level(
    p05: np.ndarray,
    p20: np.ndarray,
    p90: np.ndarray,
    is_high: np.ndarray,
    thr_am_p05: float = 0.35,
    thr_na_p20: float = 0.20,
    thr_ro_p20: float = 0.35,
) -> np.ndarray:
    out = np.full(len(p05), "VERDE", dtype=object)
    # AMARILLO
    m_am = np.where(is_high, (p05 >= thr_am_p05) | (p90 >= 1.5), (p05 >= max(0.20, thr_am_p05 - 0.05)) | (p90 >= 1.0))
    out[m_am] = "AMARILLO"
    # NARANJA
    m_na = np.where(is_high, (p20 >= thr_na_p20) | (p90 >= 4.0), (p20 >= thr_na_p20) | (p90 >= 3.0))
    out[m_na] = "NARANJA"
    # ROJO
    m_ro = np.where(is_high, (p20 >= thr_ro_p20) | (p90 >= 8.0), (p20 >= thr_ro_p20 + 0.05) | (p90 >= 6.0))
    out[m_ro] = "ROJO"
    return out


def eval_alert_matrix(obs_lvl: np.ndarray, pred_lvl: np.ndarray, y_obs: np.ndarray) -> dict[str, Any]:
    matrix: dict[str, dict[str, int]] = {}
    for o in LEVELS:
        matrix[o] = {p: int(np.sum((obs_lvl == o) & (pred_lvl == p))) for p in LEVELS}
    # Key safety metrics
    heavy = y_obs >= 2.0
    rain = y_obs >= 0.5
    pred_warn = pred_lvl != "VERDE"
    pred_high = (pred_lvl == "NARANJA") | (pred_lvl == "ROJO")
    tp_r = int(np.sum(rain & pred_warn))
    fp_r = int(np.sum((~rain) & pred_warn))
    fn_r = int(np.sum(rain & (~pred_warn)))
    omissions_heavy_in_green = int(np.sum(heavy & (pred_lvl == "VERDE")))
    return {
        "n_blocks": int(len(y_obs)),
        "n_rain_05": int(rain.sum()),
        "n_heavy_20": int(heavy.sum()),
        "omissions_heavy_20_in_verde": omissions_heavy_in_green,
        "omission_heavy_pct": round(100.0 * omissions_heavy_in_green / max(int(heavy.sum()), 1), 1),
        "pod_any_warning_vs_05": round(tp_r / max(tp_r + fn_r, 1), 4),
        "far_any_warning_vs_05": round(fp_r / max(tp_r + fp_r, 1), 4),
        "csi_any_warning_vs_05": round(tp_r / max(tp_r + fp_r + fn_r, 1), 4),
        "far_naranja_rojo_vs_05": round(float(np.sum((~rain) & pred_high)) / max(int(pred_high.sum()), 1), 4),
        "confusion_matrix_obs_rows_pred_cols": matrix,
    }


def main() -> None:
    model_path = ROOT / "models" / "senamhi_v14_fcst.joblib"
    if not model_path.exists():
        raise FileNotFoundError("Falta models/senamhi_v14_fcst.joblib; corre train_senamhi_v14.py primero.")
    bundle = joblib.load(model_path)
    fcols = bundle["feature_cols"]

    sen3, _ = load_senamhi_8st_3h_strict()
    fc_h = pd.read_pickle(ROOT / "data" / "senamhi_9st_histfcst_2022_2026.pkl")
    fc_f, _ = build_features_fcst(fc_h)
    df = fc_f.merge(sen3, on=["station_id", "block_time"], how="inner").sort_values("block_time").reset_index(drop=True)
    df["elev_band"] = df["elev_m"].map(elev_band)

    is_hold = (df["block_time"] >= "2023-02-01") & (df["block_time"] <= "2023-04-30 23:59:59")
    is_jan23 = (df["block_time"] >= "2023-01-01") & (df["block_time"] < "2023-02-01")
    non_hold = df[~(is_hold | is_jan23)].copy().reset_index(drop=True)
    cal = non_hold.iloc[int(len(non_hold) * 0.82):].copy()
    test = df[is_hold].copy()

    p_cal = predict_coherent(bundle, cal[fcols])
    p_te = predict_coherent(bundle, test[fcols])

    y_cal = cal["y_obs"].to_numpy(dtype=float)
    y_te = test["y_obs"].to_numpy(dtype=float)
    hi_cal = cal["elev_m"].to_numpy(dtype=float) >= 800.0
    hi_te = test["elev_m"].to_numpy(dtype=float) >= 800.0
    obs_te_lvl = classify_obs_level(y_te)

    # 1. Baseline v1.3 thresholds on holdout
    pred_base = classify_pred_level(p_te["p05"], p_te["p20"], p_te["p90"], hi_te, thr_am_p05=0.35, thr_na_p20=0.20, thr_ro_p20=0.35)
    res_base = eval_alert_matrix(obs_te_lvl, pred_base, y_te)

    # 2. Search candidate thr_am_p05 on CAL only targeting POD >= 0.70 with FAR <= 0.45 (or best CSI)
    obs_cal_lvl = classify_obs_level(y_cal)
    best_thr = 0.35
    best_score = -1.0
    for thr in (0.15, 0.18, 0.20, 0.22, 0.25, 0.30, 0.35):
        pc = classify_pred_level(p_cal["p05"], p_cal["p20"], p_cal["p90"], hi_cal, thr_am_p05=thr)
        evc = eval_alert_matrix(obs_cal_lvl, pc, y_cal)
        if evc["far_any_warning_vs_05"] <= 0.50 and evc["csi_any_warning_vs_05"] > best_score:
            best_score = evc["csi_any_warning_vs_05"]
            best_thr = thr

    pred_opt = classify_pred_level(p_te["p05"], p_te["p20"], p_te["p90"], hi_te, thr_am_p05=best_thr, thr_na_p20=0.20, thr_ro_p20=0.35)
    res_opt = eval_alert_matrix(obs_te_lvl, pred_opt, y_te)

    report = {
        "note": "Evaluación offline sobre bloques 3/3h (no cambia umbrales en producción automáticamente).",
        "v13_baseline_thresholds": {"thr_am_p05_high": 0.35, "thr_na_p20": 0.20, "thr_ro_p20": 0.35},
        "v13_baseline_holdout": res_base,
        "candidate_thr_selected_on_cal": {"thr_am_p05_high": best_thr, "thr_na_p20": 0.20, "thr_ro_p20": 0.35},
        "candidate_holdout": res_opt,
        "promote_recommended": bool(res_opt["omissions_heavy_20_in_verde"] <= res_base["omissions_heavy_20_in_verde"] and res_opt["pod_any_warning_vs_05"] >= res_base["pod_any_warning_vs_05"]),
    }
    out_p = ROOT / "outputs" / "alerts_eval_v14.json"
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[M06] OK -> {out_p}")
    print(f"  v1.3 base (thr=0.35): POD={res_base['pod_any_warning_vs_05']} FAR={res_base['far_any_warning_vs_05']} CSI={res_base['csi_any_warning_vs_05']} | omisiones>=2mm en VERDE={res_base['omissions_heavy_20_in_verde']}/{res_base['n_heavy_20']}")
    print(f"  Candidato (thr={best_thr}): POD={res_opt['pod_any_warning_vs_05']} FAR={res_opt['far_any_warning_vs_05']} CSI={res_opt['csi_any_warning_vs_05']} | omisiones>=2mm en VERDE={res_opt['omissions_heavy_20_in_verde']}/{res_opt['n_heavy_20']}")


if __name__ == "__main__":
    main()
