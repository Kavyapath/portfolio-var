"""Portfolio Value-at-Risk: implied-volatility covariance, parametric / Monte Carlo VaR, CVaR and
component VaR.

Conventions
-----------
* Returns are daily natural log returns; ``cov_daily`` is a *daily* covariance matrix.
* VaR and ES are reported as **positive dollar losses** (and as a fraction of portfolio value).
* ``horizon_days`` is in trading days; the square-root-of-time rule scales daily risk.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import norm

TRADING_DAYS_PER_YEAR = 252


# --------------------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------------------
def compute_weights(amounts: dict[str, float]) -> pd.Series:
    """Portfolio weights w_i = A_i / sum_j A_j from dollar amounts A_i."""
    s = pd.Series(amounts, dtype=float)
    if (s < 0).any():
        raise ValueError("Amounts must be non-negative (long-only portfolio).")
    total = s.sum()
    if total <= 0:
        raise ValueError("Total portfolio amount must be positive.")
    return s / total


def correlation_matrix(log_ret_df: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation matrix C_ij = Cov(r_i, r_j) / (sd_i * sd_j) of daily log returns."""
    return log_ret_df.corr()


def iv_covariance_matrix(iv_annual: pd.Series, corr: pd.DataFrame) -> pd.DataFrame:
    """Implied-vol daily covariance  Sigma = D C D,  D = diag(sigma_IV,i / sqrt(252)). ..."""
    iv = iv_annual.reindex(corr.index).astype(float)
    if iv.isna().any():
        raise ValueError(f"Missing implied vol for: {list(iv[iv.isna()].index)}")
    d = np.diag(iv.to_numpy() / math.sqrt(TRADING_DAYS_PER_YEAR))
    cov = d @ corr.to_numpy() @ d
    return pd.DataFrame(cov, index=corr.index, columns=corr.columns)


def historical_covariance_matrix(log_ret_df: pd.DataFrame) -> pd.DataFrame:
    """Sample covariance (ddof=1) of daily log returns: Sigma_hist = Cov(r)."""
    return log_ret_df.cov()


def _aligned(weights: pd.Series, cov_daily: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    w = weights.reindex(cov_daily.index).astype(float).to_numpy()
    if np.isnan(w).any():
        raise ValueError("weights and covariance matrix tickers do not match")
    return w, cov_daily.to_numpy(dtype=float)


def portfolio_daily_std(weights: pd.Series, cov_daily: pd.DataFrame) -> float:
    """sigma_p = sqrt(w' Sigma w)."""
    w, cov = _aligned(weights, cov_daily)
    return float(math.sqrt(max(w @ cov @ w, 0.0)))


# --------------------------------------------------------------------------------------------------
# VaR
# --------------------------------------------------------------------------------------------------
def parametric_var(
    weights: pd.Series,
    cov_daily: pd.DataFrame,
    portfolio_value: float,
    confidence: float,
    horizon_days: int,
) -> dict:
    """Delta-normal (variance-covariance) VaR with zero mean. ..."""
    sigma_p = portfolio_daily_std(weights, cov_daily)
    z = float(norm.ppf(confidence))
    sigma_h = sigma_p * math.sqrt(horizon_days)
    var_dollar = z * sigma_h * portfolio_value
    return {
        "var_dollar": var_dollar,
        "var_pct": var_dollar / portfolio_value,
        "sigma_daily": sigma_p,
        "sigma_horizon": sigma_h,
        "z": z,
        "confidence": confidence,
        "horizon_days": horizon_days,
    }


def simulate_portfolio_pnl(
    weights: pd.Series,
    cov_daily: pd.DataFrame,
    mu_daily: float | pd.Series,
    portfolio_value: float,
    horizon_days: int,
    n_paths: int,
    seed: int | None = None,
) -> np.ndarray:
    """Simulate horizon dollar P&L under correlated multi-asset GBM. ..."""
    w, cov = _aligned(weights, cov_daily)
    k = len(w)
    try:
        chol = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        chol = np.linalg.cholesky(cov + np.eye(k) * 1e-12 * np.trace(cov))
    if isinstance(mu_daily, pd.Series):
        mu = mu_daily.reindex(cov_daily.index).astype(float).to_numpy()
    else:
        mu = np.full(k, float(mu_daily))
    drift = mu - 0.5 * np.diag(cov)

    rng = np.random.default_rng(seed)
    cum_log = np.zeros((n_paths, k))
    for _ in range(horizon_days):  # step-by-step keeps memory at O(n_paths * k)
        z = rng.standard_normal((n_paths, k))
        cum_log += drift + z @ chol.T
    asset_values = (w * portfolio_value) * np.exp(cum_log)
    return asset_values.sum(axis=1) - portfolio_value


def monte_carlo_var(
    weights: pd.Series,
    cov_daily: pd.DataFrame,
    mu_daily: float | pd.Series,
    portfolio_value: float,
    confidence: float,
    horizon_days: int,
    n_paths: int,
    seed: int | None = None,
    pnl: np.ndarray | None = None,
) -> dict:
    """Monte Carlo VaR from simulated GBM P&L. ..."""
    if pnl is None:
        pnl = simulate_portfolio_pnl(
            weights, cov_daily, mu_daily, portfolio_value, horizon_days, n_paths, seed
        )
    var_dollar = float(-np.percentile(pnl, 100 * (1 - confidence)))
    es_dollar = expected_shortfall(pnl, confidence)
    return {
        "var_dollar": var_dollar,
        "var_pct": var_dollar / portfolio_value,
        "es_dollar": es_dollar,
        "es_pct": es_dollar / portfolio_value,
        "pnl": pnl,
        "confidence": confidence,
        "horizon_days": horizon_days,
    }


def expected_shortfall(
    pnl_array_or_dist: np.ndarray | dict,
    confidence: float,
    portfolio_value: float | None = None,
    mu_horizon: float = 0.0,
) -> float:
    """Expected shortfall (CVaR), returned as a positive dollar loss. ..."""
    if isinstance(pnl_array_or_dist, dict):
        if portfolio_value is None:
            raise ValueError("portfolio_value is required for the analytic expected shortfall")
        sigma = float(pnl_array_or_dist["sigma_horizon"])
        z = float(norm.ppf(confidence))
        es_ret = -mu_horizon + sigma * float(norm.pdf(z)) / (1 - confidence)
        return es_ret * portfolio_value

    pnl = np.asarray(pnl_array_or_dist, dtype=float)
    threshold = np.percentile(pnl, 100 * (1 - confidence))
    tail = pnl[pnl <= threshold]
    if tail.size == 0:
        return float(-threshold)
    return float(-tail.mean())


def component_var(
    weights: pd.Series,
    cov_daily: pd.DataFrame,
    confidence: float,
    horizon_days: int,
    portfolio_value: float,
) -> pd.Series:
    """Euler decomposition of parametric VaR. ..."""
    w, cov = _aligned(weights, cov_daily)
    sigma_p = math.sqrt(max(w @ cov @ w, 0.0))
    if sigma_p == 0:
        return pd.Series(0.0, index=cov_daily.index, name="component_var")
    z = float(norm.ppf(confidence))
    mvar = z * math.sqrt(horizon_days) * (cov @ w) / sigma_p
    return pd.Series(w * mvar * portfolio_value, index=cov_daily.index, name="component_var")


# --------------------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------------------
def run_full_var_analysis(
    prices_df: pd.DataFrame,
    log_ret_df: pd.DataFrame,
    weights: pd.Series,
    iv_series: pd.Series,
    portfolio_value: float,
    confidence_levels: list[float],
    horizons: list[int],
    n_paths: int,
    rf_rate: float,
    seed: int | None = None,
    iv_sources: dict[str, str] | None = None,
) -> dict:
    """Run every VaR flavour for each (confidence, horizon) pair. ..."""
    tickers = list(weights.index)
    log_ret_df = log_ret_df[tickers]
    corr = correlation_matrix(log_ret_df)
    cov_iv = iv_covariance_matrix(iv_series.reindex(tickers), corr)
    cov_hist = historical_covariance_matrix(log_ret_df)
    mu_daily = rf_rate / TRADING_DAYS_PER_YEAR

    pnl_by_h: dict[int, np.ndarray] = {}
    for i, h in enumerate(horizons):
        s = None if seed is None else seed + i
        pnl_by_h[h] = simulate_portfolio_pnl(weights, cov_iv, mu_daily, portfolio_value, h, n_paths, s)

    rows = []
    comp_cols: dict[str, pd.Series] = {}
    for c in confidence_levels:
        for h in horizons:
            p_iv = parametric_var(weights, cov_iv, portfolio_value, c, h)
            es_iv = expected_shortfall(p_iv, c, portfolio_value)
            mc = monte_carlo_var(weights, cov_iv, mu_daily, portfolio_value, c, h, n_paths, pnl=pnl_by_h[h])
            p_hist = parametric_var(weights, cov_hist, portfolio_value, c, h)
            es_hist = expected_shortfall(p_hist, c, portfolio_value)
            rows.append({
                "confidence": c,
                "horizon_days": h,
                "param_iv_var": p_iv["var_dollar"],
                "param_iv_pct": p_iv["var_pct"],
                "param_iv_es": es_iv,
                "param_iv_es_pct": es_iv / portfolio_value,
                "mc_iv_var": mc["var_dollar"],
                "mc_iv_pct": mc["var_pct"],
                "mc_iv_es": mc["es_dollar"],
                "mc_iv_es_pct": mc["es_pct"],
                "hist_var": p_hist["var_dollar"],
                "hist_pct": p_hist["var_pct"],
                "hist_es": es_hist,
                "hist_es_pct": es_hist / portfolio_value,
                "sigma_iv_daily": p_iv["sigma_daily"],
                "sigma_hist_daily": p_hist["sigma_daily"],
            })
            comp_cols[f"{c:.0%} / {h}d"] = component_var(weights, cov_iv, c, h, portfolio_value)

    component = pd.DataFrame(comp_cols)
    first = component.iloc[:, 0]
    component_pct = first / first.sum() if first.sum() != 0 else first * 0

    hist_vol = log_ret_df.std(ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR)
    return {
        "portfolio_value": portfolio_value,
        "weights": weights,
        "amounts": weights * portfolio_value,
        "iv": iv_series.reindex(tickers),
        "iv_sources": iv_sources or {},
        "hist_vol": hist_vol,
        "corr": corr,
        "cov_iv": cov_iv,
        "cov_hist": cov_hist,
        "table": pd.DataFrame(rows),
        "component": component,
        "component_pct": component_pct,
        "pnl": pnl_by_h,
        "n_obs": len(log_ret_df),
        "date_range": (log_ret_df.index.min(), log_ret_df.index.max()),
        "rf_rate": rf_rate,
        "n_paths": n_paths,
    }