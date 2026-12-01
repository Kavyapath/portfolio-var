# 05 — `app.py`: the Streamlit interactive front end

`app.py` is a second "view" on the exact same pipeline `main.py` uses — it imports `Config` and
`run_pipeline` directly from `main.py` rather than reimplementing any analysis logic, so if a
formula in `var.py` ever changes, both front ends pick up the change automatically.

This is the VaR-only half of the original combined `app.py`: the OU and Kalman tabs, the Kalman
settings expander, and the `has_run` session-state workaround (needed there because the Kalman
ticker picker triggers reruns) were removed, since there's nothing below the single results view
that needs to rerun independently.

## Layout

- A form collects tickers, amounts, confidence, horizon, Monte Carlo paths, lookback, risk-free
  rate, seed, and an offline-demo toggle. Every `number_input`'s `min_value`/`max_value` mirrors
  `Config.validate()`'s bounds as a UX nicety, but `cfg.validate()` still runs afterward as the
  authoritative check.
- `cached_pipeline` wraps `run_pipeline` in `@st.cache_data(ttl=3600)` so repeated submissions with
  identical inputs return instantly.
- On success: five headline `st.metric` cards (portfolio value, parametric IV VaR, MC IV VaR, MC
  expected shortfall, historical-vol VaR), the VaR table, the component-VaR table, then the two
  charts from `report.build_figures(var_res)`.
- `theme=None` on `st.plotly_chart` keeps the project's own dark Plotly styling instead of
  Streamlit's default theme.

Only a single confidence level and horizon are used in the form (unlike the CLI, which accepts
lists) — a deliberate simplification for one-scenario-at-a-time interactive exploration.
