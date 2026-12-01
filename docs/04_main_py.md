# 04 — `main.py`: the CLI entrypoint and pipeline orchestrator

`main.py` wires `src/data.py` and `src/var.py` together: it parses user input (CLI flags and/or a
YAML config), runs the data → VaR → report pipeline, and prints the result. `app.py` (doc `05`)
reuses `Config` and `run_pipeline` from this exact file instead of reimplementing any logic.

This is the VaR-only half of the original combined `main.py`: the OU/simulation/Kalman stages,
their `Config` fields, and their CLI flags were removed along with the `--ou-*`/`--kalman-*`
options. Everything else — the config merge logic, the retry-on-alignment-failure loop, the
re-normalization of weights when a ticker is skipped — is unchanged.

## `Config`

Fields: `tickers`, `amounts`, `confidence_levels` (default `[0.95, 0.99]`), `horizons` (default
`[1, 10]`), `lookback_days` (504), `n_paths` (10,000), `risk_free_rate` (0.04), `seed`.
`validate()` checks ticker/amount counts match, no duplicates, positive total amount, confidence
in `(0.5, 1)`, positive horizons, `lookback_days >= 60`, `n_paths >= 100`.

## `build_config`

Merges a YAML config (default `portfolio.yaml`, used when neither `--config` nor both
`--tickers`/`--amounts` are given) with CLI overrides — CLI flags default to `None` so only
explicitly-set flags override the file. Unknown YAML keys raise a clear error.

## `run_pipeline(cfg, console=None, offline_demo=False)`

1. **Prices** — `data.fetch_histories` (or `data.synthetic_price_panel` in offline-demo mode),
   then `data.align_prices`. On an alignment failure it drops the shortest-history ticker and
   retries until the remaining set aligns or nothing is left (raising only then).
2. **Implied vols** — `data.get_implied_volatility` per ticker, falling back to historical vol in
   offline-demo mode or when no usable option chain exists.
3. **VaR** — re-filters `amounts` down to the surviving tickers (which is what makes the portfolio
   re-normalize automatically when one is skipped), then calls `var.run_full_var_analysis`.

Returns `{"var_results", "skipped", "prices", "config"}`.

## `main()`

Exit code `2` for a configuration error, `1` for an analysis failure, `0` on success. On success,
prints the rich console report and, unless `--no-html`, writes the HTML report via
`report.build_html_report`.
