# 02 — `src/var.py`: parametric VaR, Monte Carlo VaR, CVaR, component VaR

This module takes **weights**, a **daily covariance matrix**, and a **portfolio value**, and
turns them into every risk number the project reports. It never touches `yfinance` — everything
here is pure `numpy`/`pandas`/`scipy` math, which is exactly why `tests/test_var.py` (doc `08`)
can test it completely offline with synthetic covariance matrices.

## Full source

```python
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
            rows.append({ ... })  # see table columns below
            comp_cols[f"{c:.0%} / {h}d"] = component_var(weights, cov_iv, c, h, portfolio_value)

    component = pd.DataFrame(comp_cols)
    first = component.iloc[:, 0]
    component_pct = first / first.sum() if first.sum() != 0 else first * 0

    hist_vol = log_ret_df.std(ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR)
    return { ... }  # see return dict below
```

## Line-by-line walkthrough

### Header and imports (lines 1–20)

The module docstring states the three conventions that make every function's math unambiguous:
returns and covariances are **daily**; VaR/ES are **positive losses**; horizons scale by
`sqrt(h)`. `scipy.stats.norm` supplies the standard-normal CDF inverse (`ppf`, i.e. the "z-score
for confidence `c`") and PDF (`pdf`, used in the analytic CVaR formula).

### `compute_weights` (lines 25–33)

- `pd.Series(amounts, dtype=float)` turns `{"AAPL": 5000, "MSFT": 3000}` into a Series indexed by
  ticker.
- `(s < 0).any()` rejects negative dollar amounts — this is explicitly a **long-only** tool (no
  shorting), so a negative amount is a user error, not a short position.
- `total <= 0` rejects an all-zero or empty portfolio (division by zero otherwise).
- `s / total` — vectorized `w_i = A_i / sum(A)` for every ticker at once.

### `correlation_matrix` (lines 36–38)

A one-line wrapper around pandas' built-in `.corr()`. Having this as a named function (rather than
calling `.corr()` directly everywhere) keeps the "this is Pearson correlation of **daily log
returns**" documentation attached to the call site, and gives `run_full_var_analysis` a single
place to swap in a different correlation estimator later if needed.

### `iv_covariance_matrix` (lines 41–52) — the `Σ = D·C·D` formula

This is the heart of the "implied-volatility" half of the project.
- `iv.reindex(corr.index)` lines the IV series up with the correlation matrix's row/column order
  (defends against the two being built in different ticker orders).
- `iv.isna().any()` — if any ticker is missing an IV value (shouldn't happen given `get_implied_
  volatility`'s fallback, but checked anyway), raise a clear error naming which ticker(s).
- `d = np.diag(iv / sqrt(252))` builds the **diagonal** matrix `D`, converting each ticker's
  *annualized* implied vol into a *daily* vol (`sigma_daily = sigma_annual / sqrt(252)`, the
  inverse of the annualizing formula in `data.historical_volatility`).
- `cov = D @ C @ D` — matrix multiplication implementing `Σ_ij = D_ii * C_ij * D_jj`, i.e.
  "take historical co-movement (`C`), but rescale it using forward-looking, option-implied
  volatilities instead of historical ones." This is exactly what lets the diagonal of `Σ` differ
  from historical variance while keeping realistic correlation structure.
- Wrapped back into a `DataFrame` with the original tickers as both index and columns so it keeps
  behaving like a labeled matrix for the rest of the pipeline.

### `historical_covariance_matrix` (lines 55–57)

The comparison baseline: plain sample covariance of the same daily log returns, no IV involved.
Used to produce the "historical VaR, shown next to IV VaR" the spec asks for.

### `_aligned` (lines 60–64)

A private helper used by every function below that needs both `weights` and `cov_daily` as raw
numpy arrays **in the same order**. `weights.reindex(cov_daily.index)` forces the weight vector
into the covariance matrix's exact row order; if a ticker in `cov_daily` has no matching entry in
`weights` (or vice versa), `reindex` produces `NaN` there, and the `isnan().any()` check turns
that silent misalignment into a loud, clear error instead of a wrong answer computed from
misaligned data — this single helper is what every VaR function trusts for correctness.

### `portfolio_daily_std` (lines 67–70)

`sigma_p = sqrt(w' Σ w)` — the quadratic form `w @ cov @ w` is the portfolio variance; `max(...,
0.0)` guards against a tiny negative value from floating-point rounding (which would otherwise
crash `sqrt`) when `Σ` is only numerically, not exactly, positive semi-definite.

### `parametric_var` (lines 76–104) — the delta-normal VaR

Implements, verbatim, the formula in the docstring:
```
sigma_p = sqrt(w' Sigma w)          (daily)
VaR_$   = z_c * sigma_p * sqrt(h) * V
```
- `z = norm.ppf(confidence)` — e.g. `norm.ppf(0.95) ≈ 1.645`, `norm.ppf(0.99) ≈ 2.326`: the
  number of standard deviations the loss must exceed to be in the worst `(1-confidence)` tail
  under a normal distribution.
- `sigma_h = sigma_p * sqrt(horizon_days)` — the **square-root-of-time rule**: under the
  assumption that daily log returns are i.i.d., variance scales linearly with time, so standard
  deviation scales with `sqrt(time)`.
- `var_dollar = z * sigma_h * portfolio_value` — converts a "number of standard deviations of
  return" into a dollar loss by multiplying by portfolio value.
- The returned dict carries not just the final number but every intermediate (`sigma_daily`,
  `sigma_horizon`, `z`) — this is what lets `expected_shortfall` later reuse `sigma_horizon`
  directly for the analytic CVaR formula without recomputing anything.

### `simulate_portfolio_pnl` (lines 107–144) — the Monte Carlo engine

This is the most mathematically dense function in the file; it is what every Monte Carlo VaR/CVaR
number is built from.

- `_aligned(...)` gets `w` and `cov` as aligned numpy arrays; `k = len(w)` is the number of assets.
- **Cholesky decomposition**: `chol = np.linalg.cholesky(cov)` finds the lower-triangular `L`
  such that `L @ L.T = cov`. If `cov` is only numerically (not exactly) positive-definite — a
  common floating-point issue with covariance matrices — the decomposition can fail; the
  `except` branch adds a tiny diagonal "jitter" (`1e-12 * trace(cov)`, scaled to the matrix's own
  magnitude so it's negligible relative to real variances) and retries. This is a standard
  numerical-stability trick, not a modeling choice.
- **Drift**: if `mu_daily` is a `pd.Series` (per-asset drift), it's reindexed to match; otherwise a
  single scalar drift (e.g. the risk-free rate) is broadcast to every asset with
  `np.full(k, mu_daily)`.
- `drift = mu - 0.5 * diag(cov)` — this is the standard **GBM Itô correction**: for geometric
  Brownian motion, the expected log return over a small step is `(mu - sigma^2/2) dt`, not `mu dt`
  (the `-sigma^2/2` term corrects for the difference between the arithmetic mean of the price and
  the mean of its logarithm). `diag(cov)` gives each asset's own daily variance.
- **The simulation loop**:
  - `rng = np.random.default_rng(seed)` — a seedable, modern numpy RNG (so results are
    reproducible when a seed is given, and the spec's "fixed random seed option" is satisfied).
  - `cum_log = np.zeros((n_paths, k))` accumulates each path's cumulative log return per asset.
  - For each of `horizon_days` steps: draw `z`, a `(n_paths, k)` matrix of **independent**
    standard normals, then `z @ chol.T` turns each row into **correlated** normals with covariance
    `cov` (the standard "apply the Cholesky factor to i.i.d. normals" trick: if `z ~ N(0,I)` then
    `L z ~ N(0, L L') = N(0, Sigma)`; here it's done as `z @ chol.T` because `z` is laid out as
    `(n_paths, k)` row-vectors rather than `(k, n_paths)` column-vectors). Adding `drift` gives
    that day's log return per asset per path, and accumulating it into `cum_log` builds up the
    full-horizon cumulative log return.
  - Doing this **step by step** instead of in one `(n_paths, k, horizon_days)` tensor is a
    deliberate memory optimization noted in the comment — memory stays `O(n_paths * k)` instead of
    growing with the horizon length, which matters when `n_paths` is 10,000+ and horizons go up to
    dozens of days.
- **Converting to dollars** (this is the function's most important correctness detail, flagged
  explicitly in the docstring): `asset_values = (w * portfolio_value) * exp(cum_log)` computes
  **each position's own dollar value** at the horizon (starting dollar allocation times its
  compounded growth factor), and only *then* sums across assets:
  `asset_values.sum(axis=1) - portfolio_value` gives the portfolio dollar P&L. This is correct for
  a **buy-and-hold, no-rebalancing** portfolio — it is *not* the same (and would be wrong) to sum
  weighted *log* returns across assets, because a dollar-weighted sum of exponentials is not the
  exponential of a weighted sum. Tracking each asset's dollar trajectory separately and summing at
  the end avoids that error, which is exactly what the project spec demanded ("not naive log-sum
  — be correct").

### `monte_carlo_var` (lines 147–182)

A thin wrapper around `simulate_portfolio_pnl` that turns a raw P&L array into reportable
numbers.
- `pnl=None` lets a caller pass in an already-simulated array (`run_full_var_analysis` does this
  to reuse one simulation across multiple confidence levels at the same horizon, instead of
  resimulating for every confidence level — a real performance optimization since the GBM
  simulation doesn't depend on `confidence` at all, only `horizon_days` does).
- `var_dollar = -percentile(pnl, 100*(1-confidence))` — e.g. for 95% confidence, take the 5th
  percentile of the P&L distribution (the cutoff below which only 5% of outcomes fall) and negate
  it so a loss becomes a positive number.
- `es_dollar = expected_shortfall(pnl, confidence)` delegates to the function below, reusing the
  same raw array.

### `expected_shortfall` (lines 185–218) — dual-mode CVaR

This single function implements **both** the analytic-normal CVaR and the empirical
(simulation-based) CVaR, dispatching on the type of its first argument.

- **Analytic branch** (`isinstance(pnl_array_or_dist, dict)`) — intended to be called with the
  dict returned by `parametric_var` (which has a `sigma_horizon` key).
  - `z = norm.ppf(confidence)` as before.
  - `es_ret = -mu_horizon + sigma * norm.pdf(z) / (1 - confidence)` — this is the textbook
    closed-form expected shortfall of a normal distribution,
    `ES_c = mu - sigma * phi(z_c)/(1-c)` for a *return* `R ~ N(mu, sigma^2)`, rewritten in the
    *loss* convention `L = -R` (hence the leading minus sign on `mu_horizon`, which defaults to
    `0.0` because `parametric_var` itself assumes a zero-mean return distribution). `norm.pdf(z)`
    is the standard normal density at the VaR cutoff — intuitively, "how much extra weight sits
    just beyond the VaR threshold," scaled by `1/(1-c)` because CVaR averages over only that tail
    probability mass.
  - Multiplying by `portfolio_value` converts the return-space ES into dollars.
- **Empirical branch** (array input) — used for Monte Carlo P&L:
  - `threshold = percentile(pnl, 100*(1-confidence))` — same cutoff as the VaR calculation.
  - `tail = pnl[pnl <= threshold]` — every simulated path whose P&L falls in the worst
    `(1-confidence)` tail.
  - `return -tail.mean()` — CVaR is, by definition, the *average* loss conditional on being
    in the tail, which is a strictly more informative (and always $\ge$ VaR) number than VaR
    alone. The `tail.size == 0` guard (extremely unlikely with any real sample, but a true
    degenerate edge case) falls back to just the threshold itself.

### `component_var` (lines 221–243) — Euler/marginal decomposition

Answers "how much of the total portfolio VaR does each position actually contribute?"
- `sigma_p = sqrt(w' Σ w)` as before.
- Zero-variance guard: if `sigma_p == 0` (e.g. a one-asset portfolio with zero vol, or a
  degenerate test case), return an all-zero Series rather than dividing by zero.
- `mvar = z * sqrt(h) * (Σ w) / sigma_p` — the **marginal VaR** vector: `(Σ w)_i` is the `i`-th
  entry of the covariance matrix applied to the weight vector, which is the partial derivative of
  portfolio variance with respect to `w_i` (up to a factor of 2); dividing by `sigma_p` and scaling
  by `z*sqrt(h)` turns that into "how much the **portfolio's** VaR would increase per unit
  increase in asset `i`'s weight."
- `component = w * mvar * portfolio_value` — multiplying the marginal by the actual weight (Euler's
  homogeneous-function theorem: for a function homogeneous of degree 1 in `w`, like portfolio
  standard deviation, `sum_i w_i * d(f)/d(w_i) = f(w)`) is exactly why
  `sum_i CVaR_i = z * sigma_p * sqrt(h) * V = total parametric VaR` — the test
  `test_component_var_sums_to_total` in `tests/test_var.py` checks exactly this identity, to
  floating-point precision.

### `run_full_var_analysis` (lines 248–341) — orchestration

Ties every function above together into the single call `main.py` makes.
- `tickers = list(weights.index)` fixes a canonical ticker order for the whole analysis, and
  `log_ret_df[tickers]` reorders the returns frame to match it (defends against upstream code
  passing columns in a different order).
- Builds both covariance matrices once: `cov_iv` via `iv_covariance_matrix`, `cov_hist` via
  `historical_covariance_matrix`.
- `mu_daily = rf_rate / 252` — the risk-neutral daily drift used for the Monte Carlo simulation.
  Using the risk-free rate (rather than each stock's own historical drift) as the GBM drift is a
  deliberate modeling choice, documented in the comment: it's consistent with the fact that
  implied volatility is itself a **risk-neutral** (option-pricing-model) quantity, so pairing it
  with a risk-neutral drift keeps the whole `Σ_IV`-based simulation internally consistent, rather
  than mixing a risk-neutral vol with a real-world (historical) drift estimate.
- **Pre-simulating P&L per horizon**: the `for i, h in enumerate(horizons)` loop runs
  `simulate_portfolio_pnl` exactly once per distinct horizon (not once per confidence level),
  storing the raw path array in `pnl_by_h[h]`. `s = seed + i` (when a seed is given) ensures each
  horizon gets a different-but-reproducible random stream, instead of resetting to the exact same
  draws for every horizon.
- **Main double loop** (`for c in confidence_levels: for h in horizons:`) builds one result row per
  (confidence, horizon) combination:
  - `p_iv` — parametric VaR using the IV covariance.
  - `es_iv` — its analytic CVaR (calling `expected_shortfall` on the `p_iv` dict).
  - `mc` — Monte Carlo VaR/ES, reusing the pre-simulated `pnl_by_h[h]` array via the `pnl=` kwarg
    (so no extra simulation work happens inside this loop — only percentile/mean computations on
    the already-generated array).
  - `p_hist`/`es_hist` — the same parametric+analytic-CVaR pair, but using `cov_hist` instead of
    `cov_iv`, for direct side-by-side comparison.
  - `comp_cols[...]` stores one component-VaR Series per combo, keyed by a human-readable label
    like `"95% / 1d"`.
- `rows.append({...})` — each row dict carries both dollar and percentage versions of every
  number (`param_iv_var`/`param_iv_pct`, etc.) so `report.py` never has to recompute a percentage
  from a dollar figure.
- **Component-VaR percentage breakdown**: `first = component.iloc[:, 0]` takes the first
  confidence/horizon combo's component VaR column as the representative one for a "share of total
  risk" breakdown (`component_pct`), with a zero-sum guard.
- `hist_vol = log_ret_df.std(ddof=1) * sqrt(252)` — each ticker's own annualized historical
  volatility, included in the output purely for display (so the console/HTML report can show
  "implied vol vs. historical vol" per ticker, not just at the portfolio level).
- **Return dict** — bundles absolutely everything downstream code needs: the inputs
  (`portfolio_value`, `weights`, `amounts`), the vol data (`iv`, `iv_sources`, `hist_vol`), both
  matrices (`corr`, `cov_iv`, `cov_hist`), the full results table, the component breakdown, the raw
  per-horizon P&L arrays (`pnl`, which `report.py`'s histogram figure plots directly), and some
  metadata (`n_obs`, `date_range`, `rf_rate`, `n_paths`) used for the "Portfolio value $X | N daily
  returns (date range) | ..." header line printed in the console report.
