from __future__ import annotations

import io

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from quantmind.pipeline import agent_trace_table, run_quantmind_pipeline


st.set_page_config(
    page_title="QuantMind Agent Demo",
    page_icon="📈",
    layout="wide",
)

st.title("QuantMind: Multi-Agent Quant Research Demo")
st.caption(
    "AI Agent workflow for stock quantitative research, simulated backtesting, risk review, and report generation. "
    "Synthetic data only. Not investment advice."
)

st.markdown("[GitHub Repository](https://github.com/peterchen1457/quantmind-agent-demo)")

with st.sidebar:
    st.header("Simulation settings")
    tickers = st.slider("Number of synthetic stocks", min_value=20, max_value=120, value=50, step=10)
    days = st.slider("Business days", min_value=180, max_value=720, value=360, step=30)
    seed = st.number_input("Random seed", min_value=1, max_value=9999, value=7, step=1)
    rebalance = st.slider("Rebalance frequency, days", min_value=1, max_value=20, value=5, step=1)
    top_quantile = st.slider("Top quantile selected", min_value=0.05, max_value=0.50, value=0.20, step=0.05)
    max_weight = st.slider("Max single-name weight", min_value=0.03, max_value=0.30, value=0.10, step=0.01)
    transaction_cost_bps = st.slider("Transaction cost, bps", min_value=0.0, max_value=50.0, value=5.0, step=1.0)

    st.header("Composite factor weights")
    momentum_weight = st.slider("20D momentum", 0.0, 1.0, 0.35, 0.05)
    event_weight = st.slider("10D event score", 0.0, 1.0, 0.50, 0.05)
    low_vol_weight = st.slider("20D low-volatility", 0.0, 1.0, 0.15, 0.05)
    total_weight = momentum_weight + event_weight + low_vol_weight
    if total_weight == 0:
        st.error("At least one factor weight must be positive.")
        st.stop()
    weights = {
        "momentum_20d": momentum_weight / total_weight,
        "event_score_10d": event_weight / total_weight,
        "low_volatility_20d": low_vol_weight / total_weight,
    }

    run_button = st.button("Run multi-agent pipeline", type="primary")

if "pipeline_result" not in st.session_state or run_button:
    with st.spinner("Running Data -> Event -> Research -> Factor -> Backtest -> Risk -> Report agents..."):
        st.session_state.pipeline_result = run_quantmind_pipeline(
            tickers=tickers,
            days=days,
            seed=int(seed),
            rebalance=rebalance,
            top_quantile=top_quantile,
            max_weight=max_weight,
            transaction_cost_bps=transaction_cost_bps,
            weights=weights,
        )

result = st.session_state.pipeline_result
metrics = result["risk_metrics"]
daily = result["daily"]
trace_df = agent_trace_table(result["agent_results"])

metric_cols = st.columns(6)
metric_cols[0].metric("Annualized Return", f"{metrics['annualized_return'] * 100:.2f}%")
metric_cols[1].metric("Annualized Vol", f"{metrics['annualized_volatility'] * 100:.2f}%")
metric_cols[2].metric("Sharpe", f"{metrics['sharpe_ratio']:.2f}")
metric_cols[3].metric("Max Drawdown", f"{metrics['max_drawdown'] * 100:.2f}%")
metric_cols[4].metric("Avg Turnover", f"{metrics['average_turnover']:.3f}")
metric_cols[5].metric("Concentration HHI", f"{metrics['concentration_hhi']:.3f}")

st.subheader("Agent workflow trace")
st.dataframe(trace_df, use_container_width=True, hide_index=True)

left, right = st.columns([2, 1])
with left:
    st.subheader("Simulated equity curve")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(daily.index, daily["equity"])
    ax.set_xlabel("Date")
    ax.set_ylabel("Equity")
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)

with right:
    st.subheader("Risk warnings")
    for warning in result["warnings"]:
        st.warning(warning)

    st.subheader("Latest sector exposure")
    sector_df = pd.DataFrame(
        [{"Sector": k, "Exposure": v} for k, v in result["sector_exposure"].items()]
    )
    st.dataframe(sector_df, use_container_width=True, hide_index=True)

st.subheader("Structured event sample")
st.dataframe(result["events_structured"].tail(20), use_container_width=True, hide_index=True)

st.subheader("Generated research report")
st.markdown(result["report_markdown"])

report_bytes = result["report_markdown"].encode("utf-8")
st.download_button(
    "Download research_report.md",
    data=report_bytes,
    file_name="research_report.md",
    mime="text/markdown",
)

csv_bytes = daily.to_csv(index=True).encode("utf-8")
st.download_button(
    "Download backtest_daily.csv",
    data=csv_bytes,
    file_name="backtest_daily.csv",
    mime="text/csv",
)

st.info(
    "Compliance note: This demo uses synthetic data and simulated backtesting only. "
    "It should not be described as automatic real-money trading or personalized investment advice."
)
