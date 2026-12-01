# 06 — Tests: `tests/test_var.py`

Synthetic, in-memory data only — no network access — so `python -m pytest tests/ -v` runs in
about a second and never flakes.

## Coverage

- `test_compute_weights` — weights sum to 1 and are proportional to amounts; an all-zero-amount
  dict raises `ValueError`.
- `test_parametric_var_closed_form` — recomputes the expected VaR independently from the raw
  formula (`z·σ·√h·V`) and checks `parametric_var`'s output matches exactly.
- `test_monte_carlo_matches_parametric` (parametrized over 3 confidence/horizon combos) — Monte
  Carlo VaR agrees with parametric VaR within 4% at `n_paths=200,000`.
- `test_expected_shortfall_parametric_vs_empirical` — the analytic normal-CVaR formula matches an
  independently recomputed version; `ES > VaR` always holds; the empirical (MC) CVaR agrees with
  the analytic one within 5%.
- `test_component_var_sums_to_total` — the Euler-decomposition identity: summing every ticker's
  component VaR reproduces the total parametric VaR to `rtol=1e-12`.
- `test_iv_covariance_is_dcd` — the `D·C·D` construction round-trips an annualized IV series back
  to the original covariance matrix.
- `test_run_full_var_analysis_iid_normal_returns` — end-to-end integration test: generates 2000
  days of multivariate-normal synthetic returns with a known covariance, derives an IV series
  equal to the historical vol by construction (so IV-based parametric VaR and historical VaR must
  be identical, `rtol=1e-9`), checks MC VaR agrees within 6%, and re-confirms the component-VaR
  identity through the full orchestration function.

## Running

```bash
python -m pytest tests/ -v
```

`pytest.ini` sets `pythonpath = .` so `from src.var import ...` resolves regardless of the
directory pytest is invoked from.
