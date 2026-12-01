# 00 — Project overview: `portfolio-var`

> **Educational risk analysis tool — NOT investment advice. Not a substitute for professional
> financial advice.**

`portfolio-var` computes implied-volatility Value-at-Risk for a long-only stock portfolio.

This project was split out of a combined `portfolio-risk-ou` repo that also contained an
Ornstein-Uhlenbeck mean-reversion model and a Kalman filter built on top of it. Those now live in
a separate sibling project, `ou-mean-reversion`. The two share no code at runtime — `src/data.py`
(price/IV fetching) was copied into both rather than factored into a shared package, so each repo
is self-contained.

## What it computes

Each stock's ~30-day at-the-money implied volatility (average of the call and put nearest spot, at
the expiry closest to 30 calendar days) is combined with the historical correlation matrix:
`Σ = D·C·D`, `D = diag(IV/√252)`. From that:

- parametric (delta-normal) VaR: `z·√(w'Σw)·√h·V`
- Monte Carlo VaR from correlated GBM, tracking each position's dollar value separately
- expected shortfall (CVaR), both analytic-normal and empirical from the Monte Carlo run
- Euler component VaR, which sums exactly to total VaR
- historical-covariance VaR, shown alongside for comparison

If no option data is available for a ticker, it falls back to historical volatility and prints a
warning.

## File map

| File | Role |
|---|---|
| `src/data.py` | prices, log returns, implied volatility, caching (doc `01`) |
| `src/var.py` | parametric VaR, Monte Carlo VaR, CVaR, component VaR (doc `02`) |
| `src/report.py` | rich console tables + Plotly HTML report (doc `03`) |
| `main.py` | CLI entrypoint and pipeline orchestrator (doc `04`) |
| `app.py` | Streamlit front end, reuses `main.py`'s `Config`/`run_pipeline` (doc `05`) |
| `tests/test_var.py` | synthetic-data tests, no network (doc `06`) |
| `portfolio.yaml`, `requirements.txt`, `README.md` | config and walkthrough (doc `07`) |

See `README.md` for install, CLI flags, and outputs.
