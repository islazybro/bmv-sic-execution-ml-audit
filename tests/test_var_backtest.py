"""Unit tests for causal Historical (250d) and EWMA (0.94) VaR/CVaR backtesting."""
import math
import numpy as np
import pytest

from reto_quant_v2.var_backtest import (
    basel_traffic_light,
    christoffersen_independence,
    forecast_ewma_var_es,
    forecast_historical_var_es,
    kupiec_pof,
    run_var_cvar_suite,
)


def test_var_forecasts_are_strictly_causal_under_future_mutation():
    rng = np.random.default_rng(42)
    base = rng.normal(0.0, 0.012, size=320)
    mutated = base.copy()
    mutated[280:] = -0.35  # Extreme future crash starting at index 280

    h_var_a, h_es_a = forecast_historical_var_es(base, window=250, alpha=0.05)
    h_var_b, h_es_b = forecast_historical_var_es(mutated, window=250, alpha=0.05)
    e_var_a, e_es_a = forecast_ewma_var_es(base, window=250, lam=0.94, alpha=0.01)
    e_var_b, e_es_b = forecast_ewma_var_es(mutated, window=250, lam=0.94, alpha=0.01)

    # Forecast at t=280 uses strictly returns[:280], so it must be bit-identical
    np.testing.assert_array_equal(h_var_a[250:281], h_var_b[250:281])
    np.testing.assert_array_equal(h_es_a[250:281], h_es_b[250:281])
    np.testing.assert_array_equal(e_var_a[250:281], e_var_b[250:281])
    np.testing.assert_array_equal(e_es_a[250:281], e_es_b[250:281])
    # Forecast at t=281 must react to the crash at t=280
    assert e_var_b[281] > e_var_a[281]


def test_kupiec_exact_calibration_and_rejection():
    # Exact nominal hit rate: 10/200 = 5% -> LR_uc = 0, p = 1.0
    exact = np.array([1] * 10 + [0] * 190)
    res_ok = kupiec_pof(exact, alpha=0.05)
    assert res_ok["lr_uc"] == pytest.approx(0.0, abs=1e-12)
    assert res_ok["p_value"] == pytest.approx(1.0, abs=1e-12)
    assert res_ok["reject_5pct"] is False

    # Severe miss: 15/250 = 6% under alpha=1% -> strong rejection
    bad = np.array([1] * 15 + [0] * 235)
    res_bad = kupiec_pof(bad, alpha=0.01)
    assert res_bad["p_value"] < 1e-6
    assert res_bad["reject_5pct"] is True


def test_christoffersen_detects_clustered_exceptions():
    # 10 consecutive exceptions out of 250 -> extreme clustering
    clustered = np.array([0] * 100 + [1] * 10 + [0] * 140)
    res_cl = christoffersen_independence(clustered)
    assert res_cl["transitions"]["n11"] == 9
    assert res_cl["p_value"] < 1e-6
    assert res_cl["reject_5pct"] is True

    # Well-spaced exceptions (every 25th day, zero consecutive hits)
    spaced = np.zeros(250, dtype=int)
    spaced[10::25] = 1
    res_sp = christoffersen_independence(spaced)
    assert res_sp["transitions"]["n11"] == 0
    assert res_sp["reject_5pct"] is False


def test_basel_traffic_light_zones():
    assert basel_traffic_light(0) == "GREEN"
    assert basel_traffic_light(4) == "GREEN"
    assert basel_traffic_light(5) == "YELLOW"
    assert basel_traffic_light(9) == "YELLOW"
    assert basel_traffic_light(10) == "RED"
    with pytest.raises(ValueError, match="NEGATIVE_EXCEPTIONS"):
        basel_traffic_light(-1)


def test_ewma_normal_es_over_var_ratio_and_suite_end_to_end():
    rng = np.random.default_rng(2026)
    returns = rng.normal(0.0003, 0.01, size=600)
    suite = run_var_cvar_suite(returns, window=250, lam=0.94)
    assert suite["oos_days"] == 350
    ewma_95 = suite["results"]["ewma_094_95pct"]
    ewma_99 = suite["results"]["ewma_094_99pct"]
    # Exact analytical Normal ES/VaR ratios: phi(z)/alpha / z
    assert ewma_95["predicted_es_over_var"] == pytest.approx(1.253314 / 1.0, rel=1e-3)
    assert ewma_99["predicted_es_over_var"] == pytest.approx(1.14568, rel=1e-3)
    assert ewma_99["trailing_250d"]["basel_zone"] in {"GREEN", "YELLOW", "RED"}
    assert ewma_95["trailing_250d"]["basel_zone"] is None
    assert ewma_99["rolling_250d_basel"]["windows_evaluated"] == 350 - 250 + 1
    assert sum(ewma_99["rolling_250d_basel"]["zone_counts"].values()) == 101
    assert ewma_95["rolling_250d_basel"] is None
    assert suite["results"]["historical_250d_99pct"]["mean_es_pct"] >= suite["results"]["historical_250d_99pct"]["mean_var_pct"]


def test_rolling_250d_basel_detects_yellow_even_when_trailing_is_green():
    # 250 warm-up + 350 OOS days: inject 6 shocks early in OOS, none in final 250 days
    rng = np.random.default_rng(7)
    r = rng.normal(0.0, 0.008, size=600)
    for idx in (260, 270, 280, 290, 300, 310):
        r[idx] = -0.06
    dates = [f"D{i:03d}" for i in range(len(r))]
    suite = run_var_cvar_suite(r, dates=dates, window=250, lam=0.94, alphas=(0.01,))
    h99 = suite["results"]["historical_250d_99pct"]
    assert h99["trailing_250d"]["basel_zone"] == "GREEN"
    assert h99["rolling_250d_basel"]["max_exceptions"] >= 5
    assert h99["rolling_250d_basel"]["zone_counts"]["YELLOW"] > 0
