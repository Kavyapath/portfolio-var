# portfolio-var

> **Educational risk analysis tool — NOT investment advice. Not a substitute for professional financial advice.**

Implied-volatility portfolio Value-at-Risk for a long-only stock portfolio.

Each stock's ~30-day at-the-money implied volatility (average of the call and put nearest spot, at the expiry closest to 30 calendar days) is combined with the historical correlation matrix: `Σ = D·C·D`, `D = diag(IV/√252)`. From that it computes:

- parametric (delta-normal) VaR: `z·√(w'Σw)·√h·V`
- Monte Carlo VaR from correlated GBM, tracking each position's dollar value separately
- expected shortfall (CVaR), both analytic-normal and empirical from the Monte Carlo run
- Euler component VaR, which sums exactly to total VaR
- historical-covariance VaR, shown alongside for comparison

If no option data is available for a ticker, it falls back to historical volatility and prints a warning.

This project was split out of a combined `portfolio-risk-ou` project; the companion Ornstein-Uhlenbeck mean-reversion + Kalman-filter + live-trading project now lives separately as `ou-mean-reversion`.

## Install

```bash
pip install -r requirements.txt
```

## CLI

```bash
python main.py                                    # uses portfolio.yaml
python main.py --tickers AAPL MSFT --amounts 5000 5000 --lookback-days 400 --n-paths 2000
python main.py --config portfolio.yaml --confidence 0.975 0.99 --horizons 1 5 10 --seed 7
python main.py --offline-demo                     # synthetic prices, no network needed
```

| Flag | Default | Meaning |
|---|---|---|
| `--tickers` / `--amounts` | from config | symbols and dollar amounts (same order) |
| `--config` | `portfolio.yaml` when no tickers/amounts are given | YAML config; CLI flags override it |
| `--confidence` | `0.95 0.99` | VaR confidence levels |
| `--horizons` | `1 10` | horizons in trading days |
| `--lookback-days` | `504` | trading days of price history |
| `--n-paths` | `10000` | Monte Carlo VaR paths |
| `--rf-rate` | `0.04` | annual rate used as the Monte Carlo drift |
| `--seed` | none | RNG seed (reproducible MC) |
| `--no-html` | off | skip the HTML report |
| `--offline-demo` | off | run on synthetic data |

If a ticker is invalid, delisted, or has too little history, the tool prints a message, drops that ticker, re-normalizes the weights, and analyzes the rest. It exits with an error only if every ticker fails or the config is invalid.

## Config file

See [`portfolio.yaml`](portfolio.yaml). The keys are `tickers`, `amounts`, `confidence_levels`, `horizons`, `lookback_days`, `n_paths`, `risk_free_rate` and `seed`.

## Streamlit

```bash
streamlit run app.py
```

Enter tickers and amounts, then press **Run analysis**. The app is dark-themed (`.streamlit/config.toml`) and shows the VaR and component VaR tables plus the P&L histogram and VaR comparison charts.

## Outputs

- **Console (rich):**
  - VaR table: Param IV, MC IV, CVaR and Historical VaR for each confidence × horizon
  - component VaR per ticker, including the vol source (`implied` or `historical_fallback`)
- **HTML report (dark theme):** written to `reports/portfolio_var_report_<timestamp>.html` as a single self-contained file with plotly.js embedded. It contains a P&L histogram with VaR/CVaR lines and IV vs. historical VaR bars.
- **Cache:** daily prices are cached in `cache/{TICKER}_{lookback}.parquet` and re-downloaded when the file is more than one day old.

### Units and conventions

- VaR and ES are **positive dollar losses**. Horizons are in trading days, scaled by √h.

## Tests

```bash
python -m pytest tests/ -v
```

The tests use synthetic data only and need no network access.

## Limitations

- Normal and GBM assumptions understate fat tails. The √h scaling assumes i.i.d. returns.
- ATM 30-day IV is a single point on the vol surface. The correlations are historical, not implied.

## Documentation

`docs/` walks through every file: `00_overview.md` first, then `01_data_py.md`, `02_var_py.md`, `03_report_py.md`, `04_main_py.md`, `05_app_py.md`, `06_tests.md`, `07_config_and_walkthrough.md`.

**Educational risk analysis tool — NOT investment advice. Not a substitute for professional financial advice.**
