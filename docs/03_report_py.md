# 03 — `src/report.py`: rich console tables + Plotly HTML report

This module is purely presentational — it takes the dicts/DataFrames produced by `var.py` and
renders them two ways: colored tables in the terminal (`rich`) and one self-contained interactive
HTML file (`plotly`). It has no dependency on anything OU/Kalman-related; the dark-theme palette
constants (`BG`, `FG`, `GRID`, `GREY`, `RED`) and `apply_dark_theme` are defined locally instead of
being imported from a `kalman_plots` module, since that module now lives in the sibling
`ou-mean-reversion` project.

## Key functions

- `build_rich_console_report(var_results, console=None)` — prints the disclaimer banner, a
  portfolio summary line, the VaR table (Param IV, MC IV, CVaR both ways, Hist VaR, one row per
  confidence × horizon), and the component-VaR table (one row per ticker: amount, weight,
  annualized vol, vol source, historical vol, each component-VaR column, share of VaR, plus a
  bold TOTAL row). `_fmt_money`/`_fmt_pct` turn `NaN`/`None` into `"n/a"` instead of a literal
  `"nan"`.
- `pnl_histogram_figure` — a 120-bin histogram of the raw Monte Carlo P&L array with vertical
  reference lines for MC VaR, MC CVaR and parametric IV VaR.
- `var_comparison_figure` — grouped bars: parametric IV / Monte Carlo IV / historical VaR, one
  group per confidence × horizon.
- `build_figures(var_results)` — the two figures above, dark-themed, as `(title, figure)` pairs;
  shared by both the HTML report and `app.py`'s Streamlit page so a chart edited here updates both
  automatically.
- `build_html_report(var_results, output_path)` — writes one self-contained HTML file
  (`portfolio_var_report_<timestamp>.html` if `output_path` is a directory, or an exact path).
  Plotly.js is embedded only once (`include_plotlyjs=(i == 0)`), so the file stays reasonably small
  despite containing multiple interactive charts.

## Shared constants

`DISCLAIMER`/`DISCLAIMER_LONG` are the single source of truth for the compliance text, reused by
the console panel, the HTML page (top and bottom) and imported directly by `app.py` for the
Streamlit warning banner.
