"""Console (rich) and HTML (plotly) reporting.

Expected input structure (produced by ``main.run_pipeline``):

* ``var_results``: output of :func:`src.var.run_full_var_analysis`.
"""

from __future__ import annotations

import html
from datetime import datetime
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

DISCLAIMER = "Educational risk analysis tool — NOT investment advice."
DISCLAIMER_LONG = DISCLAIMER + " Not a substitute for professional financial advice."

BG, FG, GRID, GREY, RED = "#262a33", "#d7dae0", "#3a3f4b", "#9aa0ac", "#E45756"


def _fmt_money(x: float) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"${x:,.2f}"


def _fmt_pct(x: float, digits: int = 2) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x * 100:.{digits}f}%"


def apply_dark_theme(fig: go.Figure) -> go.Figure:
    """Match the dark HTML report and the dark Streamlit theme in ``.streamlit/config.toml``."""
    fig.update_layout(
        paper_bgcolor=BG, plot_bgcolor=BG, font=dict(color=FG),
        xaxis=dict(gridcolor=GRID, zerolinecolor=GRID), yaxis=dict(gridcolor=GRID, zerolinecolor=GRID),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    return fig


# --------------------------------------------------------------------------------------------------
# Console
# --------------------------------------------------------------------------------------------------
def build_rich_console_report(var_results: dict, console: Console | None = None) -> None:
    """Print the portfolio VaR and component VaR tables with rich."""
    console = console or Console()
    console.print(Panel(f"[bold red]{DISCLAIMER_LONG}[/bold red]", expand=False))

    pv = var_results["portfolio_value"]
    start, end = var_results["date_range"]
    console.print(
        f"Portfolio value [bold]{_fmt_money(pv)}[/bold] | {var_results['n_obs']} daily returns "
        f"({start:%Y-%m-%d} to {end:%Y-%m-%d}) | MC paths {var_results['n_paths']:,} | "
        f"MC drift = rf {var_results['rf_rate']:.2%}/yr"
    )

    t = Table(title="Portfolio VaR (losses, positive numbers)", header_style="bold cyan")
    for col in ["Conf", "Horizon", "Param IV VaR", "%", "MC IV VaR", "%", "CVaR (MC IV)", "%",
                "CVaR (Param IV)", "Hist VaR", "%"]:
        t.add_column(col, justify="right")
    for _, r in var_results["table"].iterrows():
        t.add_row(
            f"{r['confidence']:.1%}", f"{int(r['horizon_days'])}d",
            _fmt_money(r["param_iv_var"]), _fmt_pct(r["param_iv_pct"]),
            _fmt_money(r["mc_iv_var"]), _fmt_pct(r["mc_iv_pct"]),
            _fmt_money(r["mc_iv_es"]), _fmt_pct(r["mc_iv_es_pct"]),
            _fmt_money(r["param_iv_es"]),
            _fmt_money(r["hist_var"]), _fmt_pct(r["hist_pct"]),
        )
    console.print(t)

    comp = var_results["component"]
    ct = Table(title="Component VaR (IV-based parametric, Euler decomposition)", header_style="bold cyan")
    ct.add_column("Ticker")
    ct.add_column("Amount", justify="right")
    ct.add_column("Weight", justify="right")
    ct.add_column("Vol (ann.)", justify="right")
    ct.add_column("Vol source")
    ct.add_column("Hist vol", justify="right")
    for c in comp.columns:
        ct.add_column(c, justify="right")
    ct.add_column("% of VaR", justify="right")
    for tk in comp.index:
        ct.add_row(
            tk,
            _fmt_money(var_results["amounts"][tk]),
            _fmt_pct(var_results["weights"][tk], 1),
            _fmt_pct(var_results["iv"][tk], 1),
            var_results["iv_sources"].get(tk, "?"),
            _fmt_pct(var_results["hist_vol"][tk], 1),
            *[_fmt_money(comp.loc[tk, c]) for c in comp.columns],
            _fmt_pct(var_results["component_pct"][tk], 1),
        )
    ct.add_row("TOTAL", _fmt_money(pv), "100.0%", "", "", "",
               *[_fmt_money(comp[c].sum()) for c in comp.columns], "100.0%", style="bold")
    console.print(ct)
    console.print(Panel(f"[bold red]{DISCLAIMER_LONG}[/bold red]", expand=False))


# --------------------------------------------------------------------------------------------------
# Plotly figures
# --------------------------------------------------------------------------------------------------
def pnl_histogram_figure(var_results: dict, horizon: int | None = None, confidence: float | None = None) -> go.Figure:
    """Histogram of Monte Carlo P&L with VaR / CVaR vertical lines."""
    table = var_results["table"]
    horizon = horizon if horizon is not None else int(table["horizon_days"].min())
    confidence = confidence if confidence is not None else float(table["confidence"].max())
    pnl = var_results["pnl"][horizon]
    row = table[(table["horizon_days"] == horizon) & (np.isclose(table["confidence"], confidence))].iloc[0]
    fig = go.Figure(go.Histogram(x=pnl, nbinsx=120, name="Simulated P&L", marker_color="#4C78A8", opacity=0.8))
    lines = [
        (-row["mc_iv_var"], f"MC VaR {confidence:.0%}: {_fmt_money(row['mc_iv_var'])}", "#E45756"),
        (-row["mc_iv_es"], f"MC CVaR {confidence:.0%}: {_fmt_money(row['mc_iv_es'])}", "#9D3A3A"),
        (-row["param_iv_var"], f"Param IV VaR: {_fmt_money(row['param_iv_var'])}", "#F58518"),
    ]
    for i, (x, label, color) in enumerate(lines):
        fig.add_vline(x=x, line_color=color, line_dash="dash" if i else "solid", line_width=2)
        fig.add_annotation(x=x, y=1 - 0.08 * i, yref="paper", text=label, showarrow=False,
                           xanchor="right", font=dict(color=color), bgcolor="rgba(38,42,51,0.8)")
    fig.update_layout(title=f"Monte Carlo P&L distribution ({horizon}-day horizon, IV covariance)",
                      xaxis_title="P&L ($)", yaxis_title="Paths", bargap=0.02, showlegend=False)
    return fig


def var_comparison_figure(var_results: dict) -> go.Figure:
    """Grouped bars: IV-based parametric / MC VaR vs historical-vol VaR for every combo."""
    tb = var_results["table"]
    labels = [f"{c:.0%} / {int(h)}d" for c, h in zip(tb["confidence"], tb["horizon_days"])]
    fig = go.Figure()
    fig.add_bar(name="Parametric (IV)", x=labels, y=tb["param_iv_var"], marker_color="#4C78A8")
    fig.add_bar(name="Monte Carlo (IV)", x=labels, y=tb["mc_iv_var"], marker_color="#72B7B2")
    fig.add_bar(name="Parametric (historical vol)", x=labels, y=tb["hist_var"], marker_color="#F58518")
    fig.update_layout(barmode="group", title="Implied-vol VaR vs historical-vol VaR",
                      xaxis_title="Confidence / horizon", yaxis_title="VaR ($)")
    return fig


def build_figures(var_results: dict) -> list[tuple[str, go.Figure]]:
    """All report figures as ``(section title, figure)`` pairs (shared by HTML report and Streamlit).

    Every figure gets the shared dark theme.
    """
    figs: list[tuple[str, go.Figure]] = [
        ("P&L distribution", pnl_histogram_figure(var_results)),
        ("VaR comparison", var_comparison_figure(var_results)),
    ]
    return [(title, apply_dark_theme(fig)) for title, fig in figs]


def _var_table_html(var_results: dict) -> str:
    tb = var_results["table"]
    head = ("<tr><th>Confidence</th><th>Horizon</th><th>Param IV VaR</th><th>MC IV VaR</th>"
            "<th>MC CVaR</th><th>Param CVaR</th><th>Hist VaR</th></tr>")
    body = "".join(
        f"<tr><td>{r.confidence:.1%}</td><td>{int(r.horizon_days)}d</td>"
        f"<td>{_fmt_money(r.param_iv_var)} ({_fmt_pct(r.param_iv_pct)})</td>"
        f"<td>{_fmt_money(r.mc_iv_var)} ({_fmt_pct(r.mc_iv_pct)})</td>"
        f"<td>{_fmt_money(r.mc_iv_es)} ({_fmt_pct(r.mc_iv_es_pct)})</td>"
        f"<td>{_fmt_money(r.param_iv_es)}</td>"
        f"<td>{_fmt_money(r.hist_var)} ({_fmt_pct(r.hist_pct)})</td></tr>"
        for r in tb.itertuples()
    )
    return f"<table>{head}{body}</table>"


def build_html_report(var_results: dict, output_path: Path) -> Path:
    """Write a single self-contained HTML report (plotly.js embedded once).

    ``output_path`` may be a directory (a ``portfolio_var_report_<timestamp>.html`` file is created
    inside it) or an explicit ``.html`` file path. Returns the written path.
    """
    output_path = Path(output_path)
    if output_path.suffix.lower() != ".html":
        output_path.mkdir(parents=True, exist_ok=True)
        output_path = output_path / f"portfolio_var_report_{datetime.now():%Y%m%d_%H%M%S}.html"
    else:
        output_path.parent.mkdir(parents=True, exist_ok=True)

    sections = []
    figures = build_figures(var_results)
    for i, (title, fig) in enumerate(figures):
        div = pio.to_html(fig, full_html=False, include_plotlyjs=(i == 0), auto_play=False)
        sections.append(f"<section><h2>{html.escape(title)}</h2>{div}</section>")

    start, end = var_results["date_range"]
    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Portfolio VaR report</title>
<style>
 body {{ font-family: system-ui, -apple-system, Segoe UI, sans-serif; margin: 0 auto; max-width: 1200px;
        padding: 16px; color: {FG}; background: {BG}; }}
 .disclaimer {{ background: #3b2328; border: 1px solid {RED}; padding: 10px 14px; border-radius: 6px;
               font-weight: 600; }}
 .note {{ color: {GREY}; font-size: 13px; }}
 table {{ border-collapse: collapse; width: 100%; margin: 12px 0; font-size: 14px; }}
 th, td {{ border: 1px solid {GRID}; padding: 6px 8px; text-align: right; }}
 th {{ background: #2f343f; }} td:first-child, th:first-child, td:last-child {{ text-align: left; }}
 section {{ margin: 28px 0; }}
</style></head><body>
<h1>Portfolio VaR report</h1>
<p class="disclaimer">{html.escape(DISCLAIMER_LONG)}</p>
<p>Generated {datetime.now():%Y-%m-%d %H:%M}. Portfolio value {_fmt_money(var_results['portfolio_value'])};
data {start:%Y-%m-%d} to {end:%Y-%m-%d} ({var_results['n_obs']} daily returns);
{var_results['n_paths']:,} Monte Carlo paths.</p>
<h2>Value at Risk</h2>{_var_table_html(var_results)}
{''.join(sections)}
<p class="disclaimer">{html.escape(DISCLAIMER_LONG)}</p>
</body></html>"""
    output_path.write_text(doc, encoding="utf-8")
    return output_path
