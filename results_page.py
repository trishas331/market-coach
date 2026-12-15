"""Results tab: shows what `python run_research.py` measured. Reads results/ only."""

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import style

RESULTS = Path(__file__).resolve().parent / "results"
COLORS = {  # same validated palette as the README charts
    "Model top-5": "#257de0", "SPY buy-and-hold": "#f47230",
    "Equal-weight all, monthly rebalance": "#00b894", "Equal-weight buy-and-hold": "#f2a600",
    "200-day moving-average rule": "#ee7fac",
}


def _pct(v, d=2):
    return "n/a" if pd.isna(v) else f"{v * 100:.{d}f}%"


def render():
    st.header("Does any of this actually work?")
    st.markdown("This page shows the measured, out-of-sample results of the prediction model and the FDA "
                "event study, including where the model **doesn't** beat simple baselines.")
    style.note("<b>Not financial advice.</b> This is a learning and research project. "
               "Backtests describe the past and don't predict future returns.")

    summary_file = RESULTS / "summary.json"
    if not summary_file.exists():
        st.info("No results yet. On your computer, run `python run_research.py`, then commit the "
                "`results/` folder. This page fills in automatically.")
        return
    summary = json.loads(summary_file.read_text())
    st.caption(f"Generated {summary['generated_at']} from {summary['data']['price_source']} "
               f"({summary['data']['price_start']} to {summary['data']['price_end']}).")

    st.subheader("What we found")
    for line in summary["findings"]:
        st.markdown(f"- {line}")

    # ---------------------------------------------------------- backtest
    st.subheader("Model vs simple baselines")
    sm = pd.read_csv(RESULTS / "strategy_metrics.csv")
    cost = summary["settings"]["cost_bps"]
    main = sm[sm["cost_bps"] == cost].sort_values("sharpe", ascending=False)
    st.dataframe(pd.DataFrame({
        "Strategy": main["strategy"], "CAGR": main["cagr"].map(_pct), "Volatility": main["ann_vol"].map(_pct),
        "Sharpe": main["sharpe"].map(lambda v: f"{v:.2f}"), "Max drawdown": main["max_drawdown"].map(_pct),
        "Avg turnover / month": main["avg_turnover"].map(lambda v: _pct(v, 0)),
    }), hide_index=True, width="stretch")
    st.caption(f"After {cost} bps one-way trading costs. Sharpe uses the 13-week T-bill as the risk-free rate.")

    curves = pd.read_csv(RESULTS / "equity_curves.csv", parse_dates=["exit_date"])
    fig = go.Figure()
    for strat, g in curves.groupby("strategy"):
        fig.add_scatter(x=g["exit_date"], y=g["wealth"], name=strat, mode="lines",
                        line=dict(color=COLORS.get(strat, "#8A93A3"), width=2.5 if strat.startswith("Model") else 1.6),
                        hovertemplate="%{x|%b %Y}: %{y:.2f}x<extra>" + strat + "</extra>")
    fig.update_layout(title="Out-of-sample growth of $1", yaxis_title="Growth of $1", hovermode="closest",
                      legend=dict(orientation="h", yanchor="top", y=-0.12, x=0), margin=dict(b=110))
    st.plotly_chart(fig, width="stretch", theme=None)

    paired = pd.read_csv(RESULTS / "paired_vs_model.csv")
    st.markdown("**Is the difference real?** Monthly return of the model minus each baseline, with a 95% interval. "
                "If the interval crosses zero, there's no evidence of an edge.")
    st.dataframe(pd.DataFrame({
        "Model minus": paired["baseline"], "Average per month": paired["mean_diff"].map(_pct),
        "95% interval": [f"{_pct(a)} to {_pct(b)}" for a, b in zip(paired["ci_low"], paired["ci_high"])],
        "p-value": paired["p_value"].map(lambda v: f"{v:.3f}"), "Months": paired["n_periods"],
    }), hide_index=True, width="stretch")

    fm = pd.read_csv(RESULTS / "forecast_metrics.csv")
    st.markdown("**Forecast accuracy** for the next 21 trading days, on the same stock-months for every method:")
    st.dataframe(pd.DataFrame({
        "Method": fm["method"], "Directional accuracy": fm["directional_accuracy"].map(_pct),
        "95% interval": [f"{_pct(a)} to {_pct(b)}" if pd.notna(a) else "n/a"
                         for a, b in zip(fm["acc_ci_low"], fm["acc_ci_high"])],
        "MAE": fm["mae"].map(lambda v: _pct(v, 3)), "Forecasts": fm["n_forecasts"],
    }), hide_index=True, width="stretch")

    # ---------------------------------------------------------- event study
    st.subheader("Do FDA approvals move the stock?")
    ev = pd.read_csv(RESULTS / "event_car_summary.csv")
    ev = ev[ev["subset"] == "All approvals"]
    st.dataframe(pd.DataFrame({
        "Benchmark": ev["benchmark"], "Days": [f"{int(a)} to {int(b):+d}" for a, b in zip(ev["lo"], ev["hi"])],
        "Events": ev["n_events"], "Average abnormal return": ev["mean_car"].map(_pct),
        "95% interval": [f"{_pct(a)} to {_pct(b)}" for a, b in zip(ev["ci_low"], ev["ci_high"])],
        "p-value": ev["p_value"].map(lambda v: f"{v:.3f}"),
    }), hide_index=True, width="stretch")
    path = pd.read_csv(RESULTS / "event_caar_path.csv")
    bm = st.radio("Compare against", sorted(path["benchmark"].unique()), horizontal=True)
    d = path[path["benchmark"] == bm]
    fig = go.Figure()
    fig.add_scatter(x=list(d["rel_day"]) + list(d["rel_day"])[::-1],
                    y=list(d["ci_high"] * 100) + list(d["ci_low"] * 100)[::-1],
                    fill="toself", fillcolor="rgba(37,125,224,0.15)", line=dict(width=0),
                    name="95% interval", hoverinfo="skip")
    fig.add_scatter(x=d["rel_day"], y=d["caar"] * 100, name="Average", mode="lines",
                    line=dict(color="#257de0", width=2.5), hovertemplate="Day %{x}: %{y:.2f}%<extra></extra>")
    fig.add_vline(x=0, line_dash="dot", line_color=style.MUTED)
    fig.add_hline(y=0, line_color=style.LINE)
    fig.update_layout(title=f"Cumulative abnormal return around FDA approvals vs {bm} "
                            f"(N = {int(d['n_events'].max())})",
                      xaxis_title="Trading days from approval", yaxis_title="Cumulative abnormal return (%)",
                      hovermode="closest")
    st.plotly_chart(fig, width="stretch", theme=None)

    with st.expander("Methods and limitations"):
        st.markdown(
            "- **No look-ahead:** features use only data available at the signal date, trades happen at the next "
            "close, and each year's model trains only on outcomes that finished before that year's first trade.\n"
            "- **Baselines:** random walk, historical mean, always-up, a 200-day moving-average rule, equal-weight "
            "portfolios and SPY buy-and-hold.\n"
            "- **Event study:** market model on days -250 to -31 against SPY and XBI; t-based and bootstrap intervals.\n"
            "- **Limitations:** the 40 stocks were picked today (survivorship bias); the sample is a few years of "
            "monthly data; Yahoo Finance data is unofficial; FDA approvals are often expected in advance.\n"
            "- Full tables are in the `results/` folder and the README.")
