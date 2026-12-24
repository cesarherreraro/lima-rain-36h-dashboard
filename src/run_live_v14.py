"""Inferencia operativa en vivo de Lima-Rain v1.4-FCST (M03 + M04).

Mejoras críticas sobre v1.3-FCST:
1. Modelo ``models/senamhi_v14_fcst.joblib`` entrenado sobre bloques estrictos 3/3 h
   de las 8 EMAs oficiales SENAMHI, con **calibración regional regularizada** por piso
   altitudinal (``0-500``, ``500-1000``, ``1000-2500``, ``>2500 m``) y **conformal por piso**.
2. Coherencia probabilística garantizada: ``P(>=2.0) <= P(>=0.5)`` y ``0 <= P50 <= P90 <= P95``.
3. **M03 — Cuantiles acumulados matemáticamente exactos (36 h y 48 h)**:
   * Conserva las trayectorias horarias de los **102 miembros** (ECMWF IFS + AIFS IA).
   * Suma **cada miembro por separado** a lo largo de 36 h y 48 h y calcula ``P50/P90/P95``
     directamente sobre los acumulados resultantes.
   * **Modo degradado explícito (decisión de diseño)**: si el ensamble falla o devuelve 429,
     **NO suma P90 marginales**; publica ``cum_p90_36h_mm = None`` y ``cum_p90_48h_mm = None``
     con bandera ``ens_degraded = True``.
   * Mantiene la linealidad de la esperanza para ``cum_exp_36h_mm`` / ``cum_exp_48h_mm``.
4. Nowcasting transparente **GOES-19 ``ΔTb/Δt`` (0–6 h)** sobre las 18 quebradas.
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
from train_senamhi_v14 import elev_band


def alert_level_v14(max_p05: float, max_p20: float, max_p90_3h: float, is_quebrada: bool) -> str:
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


def compute_cumulative_from_member_matrix(mat_t_by_m: np.ndarray) -> dict[str, float] | None:
    """Dado un arreglo ``(n_steps, n_members)``, suma cada miembro y calcula cuantiles exactos.

    Rechaza cualquier valor no finito (NaN/inf) en lugar de convertirlo silenciosamente a 0.
    """
    if mat_t_by_m is None or mat_t_by_m.size == 0 or mat_t_by_m.ndim != 2:
        return None
    if mat_t_by_m.shape[0] == 0 or mat_t_by_m.shape[1] == 0:
        return None
    if not np.all(np.isfinite(mat_t_by_m)):
        return None
    clean = np.maximum(mat_t_by_m, 0.0)
    cum = np.sum(clean, axis=0)
    p50 = float(np.percentile(cum, 50))
    p90 = float(max(np.percentile(cum, 90), p50))
    p95 = float(max(np.percentile(cum, 95), p90))
    return {
        "mean": float(np.mean(cum)),
        "std": float(np.std(cum)),
        "p50": p50,
        "p90": p90,
        "p95": p95,
        "prob_05": float(np.mean(cum >= 0.5)),
        "prob_20": float(np.mean(cum >= 2.0)),
    }


def _aggregate_ensemble_3h_and_cum(
    ens_df_h: pd.DataFrame,
    future_blocks_by_unit: dict[str, list[pd.Timestamp]],
    min_members_required: int = 1,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Agrega miembros del ensamble exigiendo horas únicas, consecutivas y finitas.

    Convención Open-Meteo (precipitación acumulada etiquetada al FINAL de la hora):
    - Un dato marcado ``03:00 UTC`` corresponde al intervalo físico ``02:00–03:00 UTC``.
    - Por tanto, un bloque ``[bt, bt+3h)`` consume exactamente las marcas
      ``bt+1h``, ``bt+2h`` y ``bt+3h``.
    - Acumulado 36 h: exige los 12 bloques canónicos consecutivos = **36 horas únicas finitas**.
    - Acumulado 48 h: exige los 16 bloques canónicos consecutivos = **48 horas únicas finitas**.
    """
    if ens_df_h is None or ens_df_h.empty or "members_json" not in ens_df_h.columns:
        return pd.DataFrame(), {}

    tmp = ens_df_h.copy()
    tmp["time"] = pd.to_datetime(tmp["time"])
    if tmp["time"].dt.tz is not None:
        tmp["time"] = tmp["time"].dt.tz_convert(None)
    tmp["time"] = tmp["time"].dt.floor("h")
    # Assign end-of-hour accumulation label to its physical 3h block start:
    # 01, 02, 03 -> (time - 1h) = 00, 01, 02 -> block 00:00
    tmp["block_time"] = (tmp["time"] - pd.Timedelta(hours=1)).dt.floor("3h")
    tmp["station_id"] = tmp["unit_id"].astype(str)
    tmp = tmp.drop_duplicates(subset=["station_id", "time"], keep="first")

    rows_3h: list[dict[str, Any]] = []
    cum_by_unit: dict[str, dict[str, Any]] = {}

    for sid, grp_u in tmp.groupby("station_id", sort=False):
        raw_bts = sorted(set(future_blocks_by_unit.get(str(sid), [])))
        bts_36 = raw_bts[:12]
        bts_48 = raw_bts[:16]

        block_cum_map: dict[pd.Timestamp, np.ndarray] = {}
        hour_count_by_block: dict[pd.Timestamp, int] = {}
        for bt, grp in grp_u.groupby("block_time", sort=False):
            expected_hrs = {bt + pd.Timedelta(hours=h) for h in (1, 2, 3)}
            present_hrs = set(grp["time"])
            hour_count_by_block[bt] = len(expected_hrs & present_hrs)
            if not expected_hrs.issubset(present_hrs):
                continue
            grp_sorted = grp[grp["time"].isin(expected_hrs)].sort_values("time")
            try:
                raw_lists = [json.loads(mj) for mj in grp_sorted["members_json"]]
                lens = {len(r) for r in raw_lists}
                if len(lens) != 1:
                    continue
                n_m = next(iter(lens))
                if n_m < min_members_required:
                    continue
                arr = np.array(
                    [[np.nan if v is None else float(v) for v in r] for r in raw_lists],
                    dtype=float,
                )
                finite_cols = np.all(np.isfinite(arr), axis=0)
                if int(finite_cols.sum()) < min_members_required:
                    continue
                stats = compute_cumulative_from_member_matrix(arr[:, finite_cols])
                if stats is None:
                    continue
                if np.all(finite_cols):
                    block_cum_map[bt] = np.sum(np.maximum(arr, 0.0), axis=0)
                rows_3h.append(
                    {
                        "station_id": str(sid),
                        "block_time": bt,
                        "ens_mean_3h": stats["mean"],
                        "ens_std_3h": stats["std"],
                        "ens_p50_3h": stats["p50"],
                        "ens_p90_3h": stats["p90"],
                        "ens_p95_3h": stats["p95"],
                        "ens_prob_05": stats["prob_05"],
                        "ens_prob_20": stats["prob_20"],
                    }
                )
            except Exception:
                continue

        hrs_36 = sum(hour_count_by_block.get(bt, 0) for bt in bts_36)
        hrs_48 = sum(hour_count_by_block.get(bt, 0) for bt in bts_48)
        unit_cum: dict[str, Any] = {"hours_36": hrs_36, "hours_48": hrs_48, "members_valid": 0}
        for label, bt_list, req_blocks in (("36h", bts_36, 12), ("48h", bts_48, 16)):
            if len(bt_list) < req_blocks:
                continue
            # Enforce exact consecutive canonical 3h sequence (no gaps or duplicates!)
            canonical = [bt_list[0] + pd.Timedelta(hours=3 * i) for i in range(req_blocks)]
            if bt_list != canonical:
                continue
            if not all(bt in block_cum_map for bt in canonical):
                continue
            vecs = [block_cum_map[bt] for bt in canonical]
            lens_m = {len(v) for v in vecs}
            if len(lens_m) != 1:
                continue
            n_m_valid = next(iter(lens_m))
            if n_m_valid < min_members_required:
                continue
            mat_b = np.vstack(vecs)
            c_stats = compute_cumulative_from_member_matrix(mat_b)
            if c_stats is not None:
                # A13: fraction of complete member trajectories with >=1 block reaching threshold
                max_per_member = np.max(np.maximum(mat_b, 0.0), axis=0)
                c_stats["prob_any_block_05"] = float(np.mean(max_per_member >= 0.5))
                c_stats["prob_any_block_20"] = float(np.mean(max_per_member >= 2.0))
                c_stats["n_blocks_covered"] = float(len(vecs))
                c_stats["n_hours_covered"] = float(len(vecs) * 3)
                c_stats["n_members_valid"] = float(n_m_valid)
                unit_cum[label] = c_stats
                unit_cum["members_valid"] = max(unit_cum["members_valid"], n_m_valid)
        cum_by_unit[str(sid)] = unit_cum

    return pd.DataFrame(rows_3h), cum_by_unit


def _load_goes19_nowcast() -> tuple[dict[str, dict[str, Any]], str | None]:
    """Carga señales GOES-19 Banda 13 (Tb y ΔTb/30m) por quebrada."""
    p = ROOT / "outputs" / "goes19_live_lima.json"
    if not p.exists():
        return {}, None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        out: dict[str, dict[str, Any]] = {}
        for q in data.get("quebradas", data.get("quebradas_18", [])):
            qid = str(q.get("id", ""))
            if qid:
                out[qid] = {
                    "tb_min_c": q.get("tb_min_c"),
                    "delta_tb_30m": q.get("delta_tb_30m"),
                    "rapid_cooling": bool(q.get("rapid_cooling", False)),
                }
        return out, data.get("scan_start_utc")
    except Exception as exc:
        print(f"[WARN] No se pudo leer goes19_live_lima.json ({exc}); omitiendo ajuste nowcast.")
        return {}, None


def run_live_v14(refresh_senamhi: bool = True) -> dict[str, Any]:
    meta = build_geospatial_assets(force=False)
    districts = meta["districts"]
    quebradas = meta["quebradas"]
    all_units = districts + quebradas
    unit_lookup = {u["id"]: u for u in all_units}
    q_ids = {u["id"] for u in quebradas}

    model_bundle = joblib.load(ROOT / "models" / "senamhi_v14_fcst.joblib")
    fcols = model_bundle["feature_cols"]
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

    # Align to the next COMPLETE future 3h block (no partial block 0!)
    now_bt = pd.Timestamp.now(tz="UTC").tz_convert(None).ceil("3h")
    future = feats_all[feats_all["block_time"] >= now_bt].copy()
    future = future.sort_values(["station_id", "block_time"]).groupby("station_id").head(16).reset_index(drop=True)
    future["block_idx"] = future.groupby("station_id").cumcount()
    future["elev_band"] = future["elev_m"].map(elev_band)

    future_blocks_by_unit = {
        str(sid): list(g.sort_values("block_time")["block_time"])
        for sid, g in future.groupby("station_id")
    }
    ens_3h, ens_cum_by_unit = _aggregate_ensemble_3h_and_cum(
        ens_df_h, future_blocks_by_unit, min_members_required=20
    )
    ens_fused = not ens_3h.empty
    ens_degraded = not ens_fused
    if ens_fused:
        print(f"[ENS] Ensamble activo ({ens_members} miembros, {len(ens_3h)} bloques 3h, cuantiles acumulados exactos 36h/48h).")
    else:
        print("[WARN] Ensamble vacío/429 -> MODO DEGRADADO (cum_p90_36h_mm / cum_p90_48h_mm = N/D).")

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

    # GOES-19 ΔTb/Δt 0–6 h nowcast
    goes_map, goes_scan_utc = _load_goes19_nowcast()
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
                future.loc[mask_06, "p95_mm"] = np.maximum(future.loc[mask_06, "p95_mm"] * 1.15, future.loc[mask_06, "p90_mm"])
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

        # Exact cumulative quantiles require FULL 36/36h and 48/48h coverage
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
        # A13: cumulative horizon probabilities (0-1 scale)
        p_tot_05_36 = round(c36["prob_05"], 4) if (c36 and ens_fused) else None
        p_tot_05_48 = round(c48["prob_05"], 4) if (c48 and ens_fused) else None
        p_any_05_48 = round(c48["prob_any_block_05"], 4) if (c48 and ens_fused) else None
        if c48 and ens_fused:
            q_mode = "ensemble_complete_48h"
        elif c36 and ens_fused:
            q_mode = "ensemble_complete_36h_only"
        else:
            q_mode = "degraded_insufficient_hours"

        # Linearity of expectation holds for expected value (Tweedie) & NWP sum
        sum_exp_36h = float(grp36["exp_mm"].sum())
        sum_exp_48h = float(grp["exp_mm"].sum())
        sum_nwp_36h = float(grp36["nwp_precip_3h"].sum())
        sum_nwp_48h = float(grp["nwp_precip_3h"].sum())

        lvl = alert_level_v14(max_p05, max_p20, max_p90_3h, is_q)
        peak_idx = grp["p90_mm"].idxmax()
        peak_bt_pet = (grp.loc[peak_idx, "block_time"] - pd.Timedelta(hours=5)).strftime("%Y-%m-%d %H:%M PET")
        ginfo = goes_map.get(uid, {})

        rows_summary.append(
            {
                "id": uid,
                "name": u.get("name", uid),
                "type": "quebrada" if is_q else "distrito",
                "elev_m": round(float(u.get("elev_m", 0.0)), 0),
                "elev_band": str(grp["elev_band"].iloc[0]),
                "alert_v12": lvl,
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
                "blocks": blocks_list,
            }
        )

    df_sum = pd.DataFrame(rows_summary).sort_values(
        ["type", "max_p90_3h_mm", "max_p_rain_05_pct"], ascending=[False, False, False]
    )
    df_sum.to_csv(ROOT / "outputs" / "live_forecast_summary_v12.csv", index=False)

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

    gen_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    w_start_bt = future["block_time"].min()
    w_end_bt = future["block_time"].max()
    w_end_excl_bt = w_end_bt + pd.Timedelta(hours=3)
    units_complete_48h = sum(1 for r in rows_summary if r["cum_quantiles_mode"] == "ensemble_complete_48h")
    ens_degraded = units_complete_48h == 0
    payload = {
        "run_id": f"v14-{gen_utc}",
        "model_version": "v1.4-FCST (8 EMAs 3/3h · Tweedie regional · Ensamble validado 48h · GOES-19 ΔTb/Δt)",
        "generated_utc": gen_utc,
        "forecast_window_start_utc": w_start_bt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "forecast_window_end_utc": w_end_bt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "forecast_window_end_exclusive_utc": w_end_excl_bt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "units_total": len(rows_summary),
        "units_complete_48h": units_complete_48h,
        "alert_counts": df_sum["alert_v12"].value_counts().to_dict(),
        "senamhi_live_stations": sen_snap["stations_count"] if sen_snap else None,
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
    for fname in ("live_forecast_48h_v14.json", "live_forecast_36h_v12.json"):
        (ROOT / "outputs" / fname).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )

    print(f"OK: Lima-Rain v1.4-FCST en vivo ({len(rows_summary)} unidades) | units_complete_48h={units_complete_48h}/{len(rows_summary)} | ens_degraded={ens_degraded}")
    print("Alertas:", payload["alert_counts"])
    print("\n=== TOP 8 QUEBRADAS (v1.4-FCST, 48 h exactos) ===")
    print(
        df_sum[df_sum["type"] == "quebrada"]
        .head(8)[["id", "name", "alert_v12", "max_p_rain_05_pct", "cum_exp_48h_mm", "cum_p90_48h_mm", "cum_p95_48h_mm", "cum_nwp_48h_mm"]]
        .to_string(index=False)
    )
    return payload


if __name__ == "__main__":
    run_live_v14(refresh_senamhi=True)
