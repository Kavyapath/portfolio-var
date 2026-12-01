"""Streamlit front end for the same pipeline used by main.py.

Run:  streamlit run app.py

Educational risk analysis tool — NOT investment advice.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from main import Config, run_pipeline
from src import report

st.set_page_config(page_title="Portfolio VaR", layout="wide", page_icon=":material/shield:")
st.title("Portfolio Value at Risk")
st.warning(report.DISCLAIMER_LONG, icon=":material/warning:")


@st.cache_data(ttl=3600, show_spinner=False, max_entries=20)
def cached_pipeline(cfg_dict: dict, offline_demo: bool) -> dict:
    """Run the analysis once per unique input set (cached for an hour)."""
    return run_pipeline(Config(**cfg_dict), offline_demo=offline_demo)


def show_fig(fig, key: str, alt: str) -> None:
    # theme=None keeps the project's own dark Plotly styling
    st.plotly_chart(fig, key=key, theme=None, alt=alt)


with st.form("inputs"):
    col1, col2 = st.columns(2)
    tickers_txt = col1.text_input("Tickers (comma-separated)", "AAPL, MSFT, NVDA")
    amounts_txt = col2.text_input("Amounts in $ (comma-separated, same order)", "5000, 3000, 2000")
    c1, c2, c3, c4 = st.columns(4)
    confidence = c1.number_input("Confidence", min_value=0.80, max_value=0.999, value=0.99, step=0.005, format="%.3f")
    horizon = c2.number_input("Horizon (trading days)", min_value=1, max_value=60, value=10, step=1)
    n_paths = c3.number_input("Monte Carlo paths", min_value=1000, max_value=200_000, value=10_000, step=1000)
    lookback = c4.number_input("Lookback (trading days)", min_value=60, max_value=2520, value=504, step=21)
    c5, c6 = st.columns(2)
    rf = c5.number_input("Risk-free rate", min_value=0.0, max_value=0.2, value=0.04, step=0.005, format="%.3f")
    seed = c6.number_input("Seed", min_value=0, value=42, step=1)
    offline = st.toggle("Offline demo (synthetic data)", value=False)
    submitted = st.form_submit_button("Run analysis", type="primary", icon=":material/play_arrow:")

if submitted:
    st.session_state.has_run = True
if not st.session_state.get("has_run"):
    st.info("Enter a portfolio and press **Run analysis**.")
    st.stop()

try:
    tickers = [t.strip().upper() for t in tickers_txt.split(",") if t.strip()]
    amounts = [float(a) for a in amounts_txt.split(",") if a.strip()]
    cfg = Config(
        tickers=tickers, amounts=amounts, confidence_levels=[float(confidence)], horizons=[int(horizon)],
        lookback_days=int(lookback), n_paths=int(n_paths), risk_free_rate=float(rf), seed=int(seed),
    )
    cfg.validate()
except ValueError as exc:
    st.error(f"Invalid input: {exc}")
    st.stop()

with st.spinner("Downloading data and running the analysis..."):
    try:
        res = cached_pipeline(cfg.__dict__.copy(), offline)
    except Exception as exc:
        st.error(f"Analysis failed: {exc}")
        st.stop()

if res["skipped"]:
    for t, msg in res["skipped"].items():
        st.warning(f"Skipped {t}: {msg}")

var_res = res["var_results"]
row = var_res["table"].iloc[0]
pv = var_res["portfolio_value"]

with st.container(horizontal=True):
    st.metric("Portfolio value", f"${pv:,.0f}", border=True)
    st.metric(f"Parametric IV VaR ({confidence:.1%}, {horizon}d)", f"${row['param_iv_var']:,.0f}", border=True)
    st.metric("Monte Carlo IV VaR", f"${row['mc_iv_var']:,.0f}", border=True)
    st.metric("Expected shortfall (MC)", f"${row['mc_iv_es']:,.0f}", border=True)
    st.metric("Historical-vol VaR", f"${row['hist_var']:,.0f}", border=True)

st.subheader("Value at Risk")
var_table = var_res["table"][[
    "confidence", "horizon_days", "param_iv_var", "param_iv_pct", "mc_iv_var", "mc_iv_pct",
    "mc_iv_es", "mc_iv_es_pct", "param_iv_es", "hist_var", "hist_pct",
]]
st.dataframe(var_table, hide_index=True, alt="Portfolio VaR table")

comp = pd.DataFrame({
    "amount": var_res["amounts"],
    "weight": var_res["weights"],
    "vol_annual": var_res["iv"],
    "vol_source": pd.Series(var_res["iv_sources"]),
    "hist_vol": var_res["hist_vol"],
    "component_var": var_res["component"].iloc[:, 0],
    "share_of_var": var_res["component_pct"],
})
st.subheader("Component VaR")
st.dataframe(comp, alt="Component VaR per ticker")

for title, fig in report.build_figures(var_res):
    show_fig(fig, f"fig_{title}", title)

st.caption(report.DISCLAIMER_LONG)
