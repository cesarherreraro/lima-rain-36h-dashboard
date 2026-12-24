"""Pruebas unitarias para los invariantes críticos de Lima-Rain v1.4 (M01, M02, M03)."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from run_live_v14 import compute_cumulative_from_member_matrix
from verify_live import (
    aggregate_3h_observation,
    compute_rain_increment,
    evaluate_pairs,
    horizon_bucket_label,
    parse_senamhi_obs_time_utc,
)


def test_m01_parse_station_pet_to_utc() -> None:
    st = {"date": "23/12/2026", "time": "18:00"}
    ts, src = parse_senamhi_obs_time_utc(st, "2026-12-23T23:55:00Z")
    assert src == "station"
    assert ts == "2026-12-23T23:00:00Z", f"Expected 23:00Z, got {ts}"


def test_m01_exact_3h_sum_example() -> None:
    # Proposal example: 0 + 1.2 + 2.3 = 3.5 mm in 3 hours
    obs = {
        "2026-12-23T18:00:00Z": {"rain_mmh": 0.0},
        "2026-12-23T19:00:00Z": {"rain_mmh": 1.2},
        "2026-12-23T20:00:00Z": {"rain_mmh": 2.3},
    }
    tot, n = aggregate_3h_observation(obs, "2026-12-23T18:00:00Z")
    assert n == 3 and abs(tot - 3.5) < 1e-6


def test_m01_missing_hour_never_zero_filled() -> None:
    obs = {
        "2026-12-23T18:00:00Z": {"rain_mmh": 1.0},
        "2026-12-23T20:00:00Z": {"rain_mmh": 2.0},
    }
    tot, n = aggregate_3h_observation(obs, "2026-12-23T18:00:00Z")
    assert tot is None and n == 2


def test_m01_cumulative_counter_reset() -> None:
    assert abs(compute_rain_increment(10.0, 12.5, is_cumulative=True) - 2.5) < 1e-6
    assert abs(compute_rain_increment(12.5, 1.2, is_cumulative=True) - 1.2) < 1e-6  # midnight reset


def test_m02_evaluate_pairs_excludes_partial_and_incomplete() -> None:
    obs_rows = [
        {"sid": "112181", "obs_hour_utc": "2026-12-23T18:00:00Z", "rain_mmh": 0.0, "qc_status": "ok"},
        {"sid": "112181", "obs_hour_utc": "2026-12-23T19:00:00Z", "rain_mmh": 1.2, "qc_status": "ok"},
        {"sid": "112181", "obs_hour_utc": "2026-12-23T20:00:00Z", "rain_mmh": 2.3, "qc_status": "ok"},
    ]
    fc_rows = [
        # Complete valid block
        {
            "uid": "150101", "sid": "112181", "dist_km": 2.0, "elev_diff_m": 10.0,
            "valid_start_utc": "2026-12-23T18:00:00Z", "horizon_h": 3.0,
            "horizon_bucket": horizon_bucket_label(3.0), "is_partial_block": False,
            "p05": 0.6, "p50": 1.0, "p90": 4.0, "nwp": 2.0,
        },
        # Partial block (must be excluded)
        {
            "uid": "150101", "sid": "112181", "dist_km": 2.0, "elev_diff_m": 10.0,
            "valid_start_utc": "2026-12-23T18:00:00Z", "horizon_h": 0.0,
            "horizon_bucket": "0-3h", "is_partial_block": True,
            "p05": 0.1, "p50": 0.0, "p90": 0.5, "nwp": 0.0,
        },
        # Incomplete obs block (must be excluded from primary eval)
        {
            "uid": "150101", "sid": "112181", "dist_km": 2.0, "elev_diff_m": 10.0,
            "valid_start_utc": "2026-12-23T15:00:00Z", "horizon_h": 0.0,
            "horizon_bucket": "0-3h", "is_partial_block": False,
            "p05": 0.2, "p50": 0.0, "p90": 1.0, "nwp": 0.5,
        },
    ]
    res = evaluate_pairs(fc_rows, obs_rows, now_utc=datetime(2026, 12, 23, 22, 0, tzinfo=timezone.utc))
    assert res["n_verified_pairs"] == 1
    assert res["n_incomplete_excluded"] == 1
    assert res["n_partial_blocks_excluded"] == 1
    assert abs(res["mean_obs_mm3h"] - 3.5) < 1e-6


def test_m03_cumulative_quantiles_corr_vs_anticorr() -> None:
    # 2 steps, 4 members
    # Perfectly correlated: sum = [0, 0, 10, 20] -> P90 > sum of lower? Actually equal to sum of marginals
    mat_corr = np.array([[0, 0, 5, 10], [0, 0, 5, 10]], dtype=float)
    q_corr = compute_cumulative_from_member_matrix(mat_corr)
    # Anticorrelated: sum = [10, 10, 5, 5] -> true P90 (10) is MUCH smaller than sum of marginal P90s (~17)!
    mat_anti = np.array([[0, 10, 5, 0], [10, 0, 0, 5]], dtype=float)
    q_anti = compute_cumulative_from_member_matrix(mat_anti)
    assert q_corr is not None and q_anti is not None
    assert q_corr["p50"] <= q_corr["p90"] <= q_corr["p95"]
    assert q_anti["p50"] <= q_anti["p90"] <= q_anti["p95"]
    marg_p90_sum = float(np.percentile(mat_anti[0], 90) + np.percentile(mat_anti[1], 90))
    assert q_anti["p90"] < marg_p90_sum, "True cumulative P90 must be < sum of marginal P90s under anticorrelation"


def test_a02_fallback_and_negative_excluded() -> None:
    obs_rows = [
        {"sid": "112181", "obs_hour_utc": "2026-12-23T18:00:00Z", "rain_mmh": 1.0, "obs_time_source": "fetched_fallback", "qc_status": "diagnostic_fallback_time"},
        {"sid": "112181", "obs_hour_utc": "2026-12-23T19:00:00Z", "rain_mmh": -0.5, "obs_time_source": "station", "qc_status": "excluded_negative"},
        {"sid": "112181", "obs_hour_utc": "2026-12-23T20:00:00Z", "rain_mmh": 2.0, "obs_time_source": "station", "qc_status": "ok"},
    ]
    fc_rows = [
        {
            "uid": "150101", "sid": "112181", "dist_km": 2.0, "elev_diff_m": 10.0,
            "valid_start_utc": "2026-12-23T18:00:00Z", "horizon_h": 3.0,
            "horizon_bucket": "3-6h", "is_partial_block": False,
            "p05": 0.5, "p50": 1.0, "p90": 3.0, "nwp": 1.5,
        }
    ]
    res = evaluate_pairs(fc_rows, obs_rows, now_utc=datetime(2026, 12, 23, 22, 0, tzinfo=timezone.utc))
    assert res["n_verified_pairs"] == 0, "Fallback/negative rows must not produce a valid 3/3 pair"
    assert res["n_fallback_obs_excluded"] >= 1


def test_a02_day_rollover_pet_to_utc() -> None:
    st = {"date": "23/12/2026", "time": "22:00"}
    ts, src = parse_senamhi_obs_time_utc(st, "2026-12-24T03:15:00Z")
    assert src == "station" and ts == "2026-12-24T03:00:00Z"
    ts_bad, src_bad = parse_senamhi_obs_time_utc({"date": "bad", "time": "99:99"}, "2026-12-24T03:15:00Z")
    assert src_bad == "fetched_fallback" and ts_bad == "2026-12-24T03:15:00Z"


if __name__ == "__main__":
    test_m01_parse_station_pet_to_utc()
    test_m01_exact_3h_sum_example()
    test_m01_missing_hour_never_zero_filled()
    test_m01_cumulative_counter_reset()
    test_m02_evaluate_pairs_excludes_partial_and_incomplete()
    test_m03_cumulative_quantiles_corr_vs_anticorr()
    test_a02_fallback_and_negative_excluded()
    test_a02_day_rollover_pet_to_utc()
    print("OK: TODAS LAS PRUEBAS UNITARIAS M01+M02+M03+A02 PASARON (8/8)")
