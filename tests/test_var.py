"""VaR tests on synthetic inputs (no network)."""

import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from src.var import (
    component_var,
    compute_weights,
    correlation_matrix,
    expected_shortfall,
    historical_covariance_matrix,
    iv_covariance_matrix,
    monte_carlo_var,
    parametric_var,
    run_full_var_analysis,
)

TICKERS = ["A", "B", "C"]
VOLS_DAILY = np.array([0.015, 0.02, 0.025])
CORR = np.array([[1.0, 0.5, 0.3], [0.5, 1.0, 0.4], [0.3, 0.4, 1.0]])
COV = pd.DataFrame(np.outer(VOLS_DAILY, VOLS_DAILY) * CORR, index=TICKERS, columns=TICKERS)
WEIGHTS = pd.Series([0.5, 0.3, 0.2], index=TICKERS)
PV = 100_000.0


def test_compute_weights():
    w = compute_weights({"A": 5000, "B": 3000, "C": 2000})
    assert w.sum() == pytest.approx(1.0)
    assert list(w) == pytest.approx([0.5, 0.3, 0.2])
    with pytest.raises(ValueError):
        compute_weights({"A": 0, "B": 0})


def test_parametric_var_closed_form():
    res = parametric_var(WEIGHTS, COV, PV, 0.99, 10)
    w = WEIGHTS.to_numpy()
    sigma = math.sqrt(w @ COV.to_numpy() @ w)
    assert res["var_dollar"] == pytest.approx(norm.ppf(0.99) * sigma * math.sqrt(10) * PV)
    assert res["var_pct"] == pytest.approx(res["var_dollar"] / PV)


@pytest.mark.parametrize("confidence,horizon", [(0.95, 1), (0.99, 1), (0.95, 10)])
def test_monte_carlo_matches_parametric(confidence, horizon):
    p = parametric_var(WEIGHTS, COV, PV, confidence, horizon)
    mc = monte_carlo_var(WEIGHTS, COV, 0.0, PV, confidence, horizon, n_paths=200_000, seed=2024)
    assert mc["pnl"].shape == (200_000,)
    assert mc["var_dollar"] == pytest.approx(p["var_dollar"], rel=0.04)


def test_expected_shortfall_parametric_vs_empirical():
    c = 0.975
    p = parametric_var(WEIGHTS, COV, PV, c, 1)
    es_analytic = expected_shortfall(p, c, PV)
    sigma = p["sigma_horizon"]
    assert es_analytic == pytest.approx(sigma * norm.pdf(norm.ppf(c)) / (1 - c) * PV)
    assert es_analytic > p["var_dollar"]
    mc = monte_carlo_var(WEIGHTS, COV, 0.0, PV, c, 1, n_paths=200_000, seed=11)
    assert mc["es_dollar"] == pytest.approx(es_analytic, rel=0.05)
    assert mc["es_dollar"] >= mc["var_dollar"]


def test_component_var_sums_to_total():
    for c, h in [(0.95, 1), (0.99, 10)]:
        comp = component_var(WEIGHTS, COV, c, h, PV)
        total = parametric_var(WEIGHTS, COV, PV, c, h)["var_dollar"]
        assert comp.sum() == pytest.approx(total, rel=1e-12)
        assert (comp > 0).all()


def test_iv_covariance_is_dcd():
    iv_annual = pd.Series(VOLS_DAILY * math.sqrt(252), index=TICKERS)
    corr = pd.DataFrame(CORR, index=TICKERS, columns=TICKERS)
    cov = iv_covariance_matrix(iv_annual, corr)
    np.testing.assert_allclose(cov.to_numpy(), COV.to_numpy(), rtol=1e-12)


def test_run_full_var_analysis_iid_normal_returns():
    rng = np.random.default_rng(5)
    rets = pd.DataFrame(rng.multivariate_normal(np.zeros(3), COV.to_numpy(), size=2000), columns=TICKERS)
    rets.index = pd.bdate_range("2015-01-01", periods=2000)
    prices = 100 * np.exp(rets.cumsum())
    hist_cov = historical_covariance_matrix(rets)
    corr = correlation_matrix(rets)
    iv = pd.Series(np.sqrt(np.diag(hist_cov)) * math.sqrt(252), index=TICKERS)
    res = run_full_var_analysis(prices, rets, WEIGHTS, iv, PV, [0.95, 0.99], [1, 10], 50_000, 0.0, seed=3)
    tb = res["table"]
    assert len(tb) == 4
    # IV set equal to historical vol -> IV-parametric and historical VaR coincide
    np.testing.assert_allclose(tb["param_iv_var"], tb["hist_var"], rtol=1e-9)
    np.testing.assert_allclose(tb["mc_iv_var"], tb["param_iv_var"], rtol=0.06)
    np.testing.assert_allclose(res["component"].sum().to_numpy(), tb["param_iv_var"].to_numpy(), rtol=1e-9)
    assert corr.shape == (3, 3)
