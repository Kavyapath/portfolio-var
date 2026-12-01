# 07 — Config, requirements, and reading the output

## `portfolio.yaml`

```yaml
tickers: [AAPL, MSFT, NVDA]
amounts: [5000, 3000, 2000]
confidence_levels: [0.95, 0.99]
horizons: [1, 10]
lookback_days: 504
n_paths: 10000
risk_free_rate: 0.04
seed: 42
```

Every key is one field of `main.py`'s `Config` dataclass. Running `python main.py` with no
arguments loads this file; any key can be overridden from the CLI without editing it, e.g.
`python main.py --confidence 0.975 0.99`.

Defaults: `[0.95, 0.99]` are the two most conventional VaR confidence levels; `[1, 10]`-day
horizons give "overnight" and "two trading weeks" risk; `lookback_days: 504` is roughly 2 calendar
years of trading days; `seed: 42` fixes all randomness (Monte Carlo VaR paths) so repeated runs
with the same config produce identical numbers.

## `requirements.txt`

No market-data SDK is listed: `src/data.py` talks to Alpaca's market-data API directly over plain
`urllib`. `scipy` covers both the VaR z-scores/normal PDF and the Black-Scholes implied-vol
inversion (`brentq`); `plotly`/`rich` are the two report front ends; `pyarrow` backs the parquet
price cache.

## Reading a VaR table row

For a $166.40 parametric IV VaR at 95%/1-day: under the delta-normal model
(`VaR = z_0.95 · σ_p · √1 · V`), there's roughly a 5% chance this portfolio loses more than $166.40
in one trading day, using the options market's current view of each stock's volatility. Monte
Carlo IV VaR should sit close to this (agreement is exact in expectation for normal returns).
Historical-vol VaR sitting above or below the IV figures reflects whether realized volatility has
recently run hotter or cooler than the market's forward-looking implied volatility. CVaR/ES
figures are always larger than their corresponding VaR, since CVaR averages the loss *beyond* the
VaR threshold rather than sitting at it.

## Error handling exercised

- A bad ticker mixed with good ones is skipped with a message, weights re-normalize over the
  survivors, and the run completes.
- A portfolio of only bad tickers exits with code 1 ("All tickers failed to load").
- A config with mismatched ticker/amount counts exits with code 2 ("Invalid configuration").

**Educational risk analysis tool — NOT investment advice. Not a substitute for professional
financial advice.**
