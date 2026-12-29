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
    # End-of-hour convention for [18:00Z, 21:00Z): 19Z + 20Z + 21Z = 0 + 1.2 + 2.3 = 3.5 mm
    obs = {
        "2026-12-23T19:00:00Z": {"rain_mmh": 0.0},
        "2026-12-23T20:00:00Z": {"rain_mmh": 1.2},
        "2026-12-23T21:00:00Z": {"rain_mmh": 2.3},
    }
    tot, n = aggregate_3h_observation(obs, "2026-12-23T18:00:00Z")
    assert n == 3 and abs(tot - 3.5) < 1e-6


def test_m01_missing_hour_never_zero_filled() -> None:
    obs = {
        "2026-12-23T19:00:00Z": {"rain_mmh": 1.0},
        "2026-12-23T21:00:00Z": {"rain_mmh": 2.0},
    }
    tot, n = aggregate_3h_observation(obs, "2026-12-23T18:00:00Z")
    assert tot is None and n == 2


def test_m01_cumulative_counter_reset() -> None:
    assert abs(compute_rain_increment(10.0, 12.5, is_cumulative=True) - 2.5) < 1e-6
    assert abs(compute_rain_increment(12.5, 1.2, is_cumulative=True) - 1.2) < 1e-6  # midnight reset


def test_m02_evaluate_pairs_excludes_partial_and_incomplete() -> None:
    obs_rows = [
        {"sid": "112181", "obs_hour_utc": "2026-12-23T19:00:00Z", "rain_mmh": 0.0, "obs_time_source": "station", "qc_status": "ok"},
        {"sid": "112181", "obs_hour_utc": "2026-12-23T20:00:00Z", "rain_mmh": 1.2, "obs_time_source": "station", "qc_status": "ok"},
        {"sid": "112181", "obs_hour_utc": "2026-12-23T21:00:00Z", "rain_mmh": 2.3, "obs_time_source": "station", "qc_status": "ok"},
    ]
    fc_rows = [
        # Complete valid block
        {
            "run_id": "v14-test",
            "uid": "150101", "sid": "112181", "dist_km": 2.0, "elev_diff_m": 10.0,
            "valid_start_utc": "2026-12-23T18:00:00Z", "horizon_h": 3.0,
            "horizon_bucket": horizon_bucket_label(3.0), "is_partial_block": False,
            "p05": 0.6, "p50": 1.0, "p90": 4.0, "nwp": 2.0,
        },
        # Partial block (must be excluded)
        {
            "run_id": "v14-test",
            "uid": "150101", "sid": "112181", "dist_km": 2.0, "elev_diff_m": 10.0,
            "valid_start_utc": "2026-12-23T18:00:00Z", "horizon_h": 0.0,
            "horizon_bucket": "0-3h", "is_partial_block": True,
            "p05": 0.1, "p50": 0.0, "p90": 0.5, "nwp": 0.0,
        },
        # Incomplete obs block (must be excluded from primary eval)
        {
            "run_id": "v14-test",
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


def _make_ens_df(n_hours: int, start_iso: str, val: float = 1.0, n_members: int = 102, nan_at: tuple[int, int] | None = None):
    import json
    import pandas as pd
    t0 = pd.Timestamp(start_iso)
    rows = []
    for h in range(n_hours):
        arr = [val] * n_members
        if nan_at and h == nan_at[0]:
            arr[nan_at[1]] = None
        rows.append({"time": t0 + pd.Timedelta(hours=h), "unit_id": "Q01", "members_json": json.dumps(arr)})
    return pd.DataFrame(rows)


def test_audit3_ensemble_1h_36h_47h_48h_and_nan() -> None:
    import pandas as pd
    from run_live_v14 import _aggregate_ensemble_3h_and_cum
    t0 = pd.Timestamp("2026-12-24 00:00:00")
    bts = [t0 + pd.Timedelta(hours=3 * i) for i in range(16)]
    fb = {"Q01": bts}

    # Open-Meteo end-of-hour convention: block 00:00 consumes labels 01, 02, 03 UTC
    # 36h starting at 02 UTC -> missing label 01 -> must be N/D for 48h AND 36h
    _, c = _aggregate_ensemble_3h_and_cum(_make_ens_df(36, "2026-12-24 02:00:00"), fb)
    assert "48h" not in c["Q01"] and "36h" not in c["Q01"]

    # 1h starting at 01 UTC -> N/D
    _, c = _aggregate_ensemble_3h_and_cum(_make_ens_df(1, "2026-12-24 01:00:00"), fb)
    assert "48h" not in c["Q01"] and "36h" not in c["Q01"]

    # 47h starting at 01 UTC -> 36h OK (36.0 mm), 48h N/D!
    _, c = _aggregate_ensemble_3h_and_cum(_make_ens_df(47, "2026-12-24 01:00:00"), fb)
    assert "36h" in c["Q01"] and abs(c["Q01"]["36h"]["p90"] - 36.0) < 1e-6
    assert "48h" not in c["Q01"]

    # 48h with 1 NaN -> 48h N/D (no silent zero-fill!)
    _, c = _aggregate_ensemble_3h_and_cum(_make_ens_df(48, "2026-12-24 01:00:00", nan_at=(5, 0)), fb)
    assert "48h" not in c["Q01"]

    # 48h complete finite (labels 01..48 UTC) -> 48.0 mm exact!
    _, c = _aggregate_ensemble_3h_and_cum(_make_ens_df(48, "2026-12-24 01:00:00"), fb)
    assert "48h" in c["Q01"] and abs(c["Q01"]["48h"]["p90"] - 48.0) < 1e-6
    assert c["Q01"]["48h"]["n_members_valid"] == 102.0


def test_audit4_open_meteo_boundary_pulse_and_canonical_gap() -> None:
    import pandas as pd
    from run_live_v14 import _aggregate_ensemble_3h_and_cum
    t0 = pd.Timestamp("2026-12-24 00:00:00")
    bts = [t0 + pd.Timedelta(hours=3 * i) for i in range(16)]
    df = _make_ens_df(48, "2026-12-24 01:00:00", val=0.0, n_members=4)
    # Pulse of 10 mm labeled 03:00 UTC -> must land in physical block 00:00-03:00 UTC!
    df.loc[df["time"] == pd.Timestamp("2026-12-24 03:00:00"), "members_json"] = "[10,10,10,10]"
    r3, c = _aggregate_ensemble_3h_and_cum(df, {"Q01": bts})
    b0 = float(r3.loc[r3["block_time"] == t0, "ens_p90_3h"].iloc[0])
    b1 = float(r3.loc[r3["block_time"] == t0 + pd.Timedelta(hours=3), "ens_p90_3h"].iloc[0])
    assert abs(b0 - 10.0) < 1e-6 and abs(b1 - 0.0) < 1e-6
    assert abs(c["Q01"]["48h"]["p90"] - 10.0) < 1e-6

    # Gap in target blocks (skip block 5) -> must NOT produce 48h cumulative!
    bts_gap = bts[:5] + bts[6:] + [t0 + pd.Timedelta(hours=48)]
    _, c_gap = _aggregate_ensemble_3h_and_cum(_make_ens_df(51, "2026-12-24 01:00:00", val=1.0, n_members=4), {"Q01": bts_gap})
    assert "48h" not in c_gap["Q01"]


def test_audit3_legacy_partial_and_missing_obs_source() -> None:
    fc_rows = [{
        "run_id": "v14-test",
        "uid": "150101", "sid": "112181", "dist_km": 2.0, "elev_diff_m": 10.0,
        "init_utc": "2026-12-23T23:28:55Z", "valid_start_utc": "2026-12-23T21:00:00Z",
        "p05": 0.5, "p50": 1.0, "p90": 3.0, "nwp": 1.5,
    }]
    obs_rows = [
        {"sid": "112181", "obs_hour_utc": "2026-12-23T21:00:00Z", "rain_mmh": 0.0},
        {"sid": "112181", "obs_hour_utc": "2026-12-23T22:00:00Z", "rain_mmh": 0.0},
        {"sid": "112181", "obs_hour_utc": "2026-12-23T23:00:00Z", "rain_mmh": 0.0},
    ]
    res = evaluate_pairs(fc_rows, obs_rows, now_utc=datetime(2026, 12, 24, 2, 0, tzinfo=timezone.utc))
    assert res["n_partial_blocks_excluded"] == 1
    assert res["n_candidates_elapsed"] == 0
    assert res["incomplete_blocks_pct"] is None
    assert res["n_fallback_obs_excluded"] == 3


def test_audit3_notify_alerts_retry_on_500_and_batches() -> None:
    import tempfile
    from notify_alerts import send_alerts
    class _Resp:
        def __init__(self, code: int):
            self.status_code = code
            self.ok = 200 <= code < 300
    calls = []
    def fake_500(url, json=None, timeout=15):
        calls.append((url, json))
        return _Resp(500)
    def fake_200(url, json=None, timeout=15):
        calls.append((url, json))
        return _Resp(200)
    fc = {"summary": [
        {"id": f"Q{i:02d}", "name": f"Q{i}", "type": "quebrada", "alert_v12": "ROJO", "max_p_rain_05_pct": 80, "cum_p90_48h_mm": float("nan") if i == 1 else None}
        for i in range(1, 12)
    ]}
    with tempfile.TemporaryDirectory() as td:
        sp = Path(td) / "state.json"
        r1 = send_alerts(fc, state_path=sp, tg_token="", tg_chat="", webhook="https://wh.invalid", post_fn=fake_500)
        assert not r1["delivered"] and not sp.exists()
        assert len(calls) == 2
        assert "None mm" not in calls[0][1]["text"] and "nan mm" not in calls[0][1]["text"].lower()
        calls.clear()
        r2 = send_alerts(fc, state_path=sp, tg_token="", tg_chat="", webhook="https://wh.invalid", post_fn=fake_200)
        assert r2["delivered"] and sp.exists() and len(calls) == 2


def test_audit4_notify_per_channel_retry_and_downgrade_retrigger() -> None:
    import tempfile
    from notify_alerts import send_alerts
    class _Resp:
        def __init__(self, code: int):
            self.status_code = code
            self.ok = 200 <= code < 300
    sent_urls: list[str] = []
    def tg_ok_wh_500(url, json=None, timeout=15):
        sent_urls.append(url)
        return _Resp(200 if "telegram" in url else 500)
    def all_200(url, json=None, timeout=15):
        sent_urls.append(url)
        return _Resp(200)

    def _fc(items):
        return {"summary": [{"id": uid, "name": uid, "type": "quebrada", "alert_v12": lvl, "max_p_rain_05_pct": 70, "cum_p90_48h_mm": 10.0} for uid, lvl in items]}

    with tempfile.TemporaryDirectory() as td:
        sp = Path(td) / "state.json"
        # Telegram 200, Webhook 500
        send_alerts(_fc([("A", "ROJO")]), state_path=sp, tg_token="t", tg_chat="c", webhook="https://wh.invalid", post_fn=tg_ok_wh_500)
        sent_urls.clear()
        # Next run: ONLY webhook should be retried!
        send_alerts(_fc([("A", "ROJO")]), state_path=sp, tg_token="t", tg_chat="c", webhook="https://wh.invalid", post_fn=all_200)
        assert len(sent_urls) == 1 and "wh.invalid" in sent_urls[0]

        # Simultaneous downgrade of A + escalation of B, then A back to ROJO -> A must re-trigger!
        sent_urls.clear()
        send_alerts(_fc([("A", "NARANJA"), ("B", "ROJO")]), state_path=sp, tg_token="", tg_chat="", webhook="https://wh.invalid", post_fn=all_200)
        sent_urls.clear()
        r3 = send_alerts(_fc([("A", "ROJO"), ("B", "ROJO")]), state_path=sp, tg_token="", tg_chat="", webhook="https://wh.invalid", post_fn=all_200)
        assert r3["delivered"] and r3["escalated"] == 1 and len(sent_urls) == 1


def test_audit5_a13_75_50_25_and_legacy_exclusion() -> None:
    import json
    import pandas as pd
    from run_live_v14 import _aggregate_ensemble_3h_and_cum
    t0 = pd.Timestamp("2026-12-24 00:00:00")
    bts = [t0 + pd.Timedelta(hours=3 * i) for i in range(16)]
    # Proposal exact synthetic case: 4 members A=[0,0], B=[0.3,0.3], C=[0.5,0], D=[0,0.5]
    # All other 14 blocks dry (0.0). Label end-of-hour: 01..48 UTC
    rows = []
    for h in range(1, 49):
        if h == 1:
            arr = [0.0, 0.3, 0.5, 0.0]
        elif h == 4:
            arr = [0.0, 0.3, 0.0, 0.5]
        else:
            arr = [0.0, 0.0, 0.0, 0.0]
        rows.append({"time": t0 + pd.Timedelta(hours=h), "unit_id": "Q01", "members_json": json.dumps(arr)})
    r3, c = _aggregate_ensemble_3h_and_cum(pd.DataFrame(rows), {"Q01": bts}, min_members_required=1)
    assert abs(c["Q01"]["48h"]["prob_05"] - 0.75) < 1e-6, "Expected 75% total >=0.5mm"
    assert abs(c["Q01"]["48h"]["prob_any_block_05"] - 0.50) < 1e-6, "Expected 50% any block >=0.5mm"
    assert abs(float(r3["ens_prob_05"].max()) - 0.25) < 1e-6, "Expected 25% max single block >=0.5mm"

    # Legacy forecast row without run_id must be excluded from current v1.4 metrics
    fc_leg = [{
        "uid": "150101", "sid": "112181", "dist_km": 2.0, "elev_diff_m": 10.0,
        "init_utc": "2026-12-23T23:00:00Z", "valid_start_utc": "2026-12-24T00:00:00Z",
        "p05": 0.1, "p50": 0.0, "p90": 0.5, "nwp": 0.0,
    }]
    obs_ok = [
        {"sid": "112181", "obs_hour_utc": f"2026-12-24T0{h}:00:00Z", "rain_mmh": 0.0, "obs_time_source": "station", "qc_status": "ok"}
        for h in range(3)
    ]
    res = evaluate_pairs(fc_leg, obs_ok, now_utc=datetime(2026, 12, 24, 5, 0, tzinfo=timezone.utc))
    assert res["n_verified_pairs"] == 0 and res["n_legacy_rows_excluded"] == 1


def test_station_block_deduplicated_cm() -> None:
    obs_rows = [
        {"sid": "112181", "obs_hour_utc": f"2026-12-25T{h:02d}:00:00Z", "rain_mmh": 0.2, "obs_time_source": "station", "qc_status": "ok"}
        for h in (10, 11, 12)
    ]
    # Two districts share EMA 112181 for the exact same block [09:00Z, 12:00Z); obs = 0.6 mm >= 0.5
    fc_rows = [
        {
            "run_id": "v14-2", "uid": "150101", "sid": "112181", "dist_km": 6.0, "elev_diff_m": 20.0,
            "init_utc": "2026-12-25T06:00:00Z", "valid_start_utc": "2026-12-25T09:00:00Z",
            "horizon_h": 3.0, "horizon_bucket": "3-6h", "is_partial_block": False,
            "p05": 0.1, "p50": 0.0, "p90": 0.2, "nwp": 0.0,  # FN, not covered
        },
        {
            "run_id": "v14-2", "uid": "150113", "sid": "112181", "dist_km": 1.5, "elev_diff_m": 5.0,
            "init_utc": "2026-12-25T06:00:00Z", "valid_start_utc": "2026-12-25T09:00:00Z",
            "horizon_h": 3.0, "horizon_bucket": "3-6h", "is_partial_block": False,
            "p05": 0.5, "p50": 0.4, "p90": 1.0, "nwp": 0.5,  # TP, covered, closer unit
        },
    ]
    res = evaluate_pairs(fc_rows, obs_rows, now_utc=datetime(2026, 12, 25, 14, 0, tzinfo=timezone.utc))
    assert res["unique_cm_05_thr035"]["n_pairs"] == 2
    assert res["unique_cm_05_thr035"]["tp"] == 1 and res["unique_cm_05_thr035"]["fn"] == 1
    assert res["unique_station_cm_05_thr035"]["n_pairs"] == 1
    assert res["unique_station_cm_05_thr035"]["tp"] == 1 and res["unique_station_cm_05_thr035"]["fn"] == 0
    assert res["unique_station_p90_coverage_wet_05"] == 1.0


def test_goes19_multiband_motion_fft() -> None:
    from goes19_live import _scan_stamp_from_key, estimate_cloud_motion_fft
    k1 = "ABI-L2-CMIPF/2026/363/18/OR_ABI-L2-CMIPF-M6C13_G19_s20263631850211_e20263631859530_c20263631859587.nc"
    k2 = "ABI-L2-CMIPF/2026/363/18/OR_ABI-L2-CMIPF-M6C09_G19_s20263631850211_e20263631859525_c20263631859587.nc"
    assert _scan_stamp_from_key(k1) == "20263631850"
    assert _scan_stamp_from_key(k1) == _scan_stamp_from_key(k2)
    # Synthetic cold cloud shifting +3 px East (+6 km) and -2 px North (-4 km) over 30 min
    yy, xx = np.mgrid[0:64, 0:64]
    prev = np.full((64, 64), 285.0, dtype=np.float32)
    curr = np.full((64, 64), 285.0, dtype=np.float32)
    prev -= 55.0 * np.exp(-((yy - 32) ** 2 + (xx - 30) ** 2) / 18.0)
    curr -= 55.0 * np.exp(-((yy - 30) ** 2 + (xx - 33) ** 2) / 18.0)
    mot = estimate_cloud_motion_fft(prev, curr, dt_minutes=30.0, km_per_px=2.0)
    assert mot["valid"] is True
    assert mot["dx_px"] == 3 and mot["dy_px"] == -2
    assert mot["speed_kmh"] > 10.0


if __name__ == "__main__":
    test_m01_parse_station_pet_to_utc()
    test_m01_exact_3h_sum_example()
    test_m01_missing_hour_never_zero_filled()
    test_m01_cumulative_counter_reset()
    test_m02_evaluate_pairs_excludes_partial_and_incomplete()
    test_m03_cumulative_quantiles_corr_vs_anticorr()
    test_a02_fallback_and_negative_excluded()
    test_a02_day_rollover_pet_to_utc()
    test_audit3_ensemble_1h_36h_47h_48h_and_nan()
    test_audit4_open_meteo_boundary_pulse_and_canonical_gap()
    test_audit3_legacy_partial_and_missing_obs_source()
    test_audit3_notify_alerts_retry_on_500_and_batches()
    test_audit4_notify_per_channel_retry_and_downgrade_retrigger()
    test_audit5_a13_75_50_25_and_legacy_exclusion()
    test_station_block_deduplicated_cm()
    test_goes19_multiband_motion_fft()
    print("OK: TODAS LAS PRUEBAS UNITARIAS AUDITORIA 05 PASARON (16/16)")
