"""Read-only dashboard for an exported backtest (``hybrid-trader export-app``).

It never trains, trades or holds credentials: it only reads files in app/data/.
Run locally:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

DATA = Path(__file__).parent / "data"
PCT = ["total_return", "cagr", "ann_volatility", "max_drawdown", "win_rate", "exposure"]

st.set_page_config(page_title="Hybrid ML-RL Trading Agent", layout="wide")
st.title("Hybrid ML-RL Trading Agent: backtest explorer")
st.warning(
    "**Educational research demo. Not financial advice.** Simulated results on historical "
    "data, including modelled costs; they are not a forecast of future returns. "
    "No real money is traded.",
)

if not (DATA / "metrics.csv").exists():
    st.error("No exported results found. Run `hybrid-trader run` then `hybrid-trader export-app`.")
    st.stop()


@st.cache_data
def load() -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    meta = json.loads((DATA / "meta.json").read_text())
    metrics = pd.read_csv(DATA / "metrics.csv", index_col=0)
    equity = pd.read_csv(DATA / "equity.csv", index_col=0, parse_dates=True)
    weights = pd.read_csv(DATA / "weights.csv", index_col=0, parse_dates=True)
    return meta, metrics, equity, weights


meta, metrics, equity, weights = load()
start, end = equity.index[0].date(), equity.index[-1].date()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Instrument", meta["ticker"])
c2.metric("Out-of-sample test", f"{start} → {end}")
c3.metric("Signal model → RL agent", f"{meta['signal_model']} → {meta['algo'].upper()}")
c4.metric("Costs per trade", f"{meta['cost_bps']} bps + {meta['slippage_bps']} bps slip")

st.subheader("Performance vs baselines (test period)")
strategies = st.multiselect("Strategies", list(equity.columns), default=list(equity.columns))
shown = metrics.loc[strategies]
fmt = {c: "{:.1%}" for c in PCT} | {
    c: "{:.2f}" for c in shown.columns if c not in PCT and c != "n_days"
}
st.dataframe(shown.drop(columns=["n_days"]).style.format(fmt, na_rep="-"), width="stretch")
st.caption(
    "Sharpe/Sortino annualised, risk-free rate 0. PSR = probability that the true Sharpe "
    "exceeds 0 given sample length, skew and kurtosis (Bailey & López de Prado)."
)

st.subheader("Growth of 1")
st.line_chart(equity[strategies] / equity[strategies].iloc[0])

col_a, col_b = st.columns(2)
with col_a:
    st.subheader("Drawdown")
    st.area_chart(-(1 - equity[strategies] / equity[strategies].cummax()))
with col_b:
    agent = next((c for c in weights.columns if c.startswith("hybrid_")), weights.columns[0])
    st.subheader(f"Agent exposure ({agent})")
    st.area_chart(weights[[agent]])

with st.expander("Signal model quality (classification, out-of-sample)"):
    st.json(meta["ml_metrics"])
    st.caption("AUC ≈ 0.5 means the signal has little predictive power; compare with base_rate.")

with st.expander("Run details"):
    st.json({k: v for k, v in meta.items() if k != "ml_metrics"})
