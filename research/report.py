"""Write results/ (CSV + JSON + PNG) and regenerate the README Results section.

Every number written here comes from the pipeline output. Prose is generated
from those numbers (e.g. whether a confidence interval includes zero), never typed in.
"""

import json
import re
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C

# Validated categorical palette (fixed order; see dataviz palette check).
STRATEGY_COLORS = {
    f"Model top-{C.TOP_K}": "#257de0",
    f"{C.MARKET} buy-and-hold": "#f47230",
    "Equal-weight all, monthly rebalance": "#00b894",
    "Equal-weight buy-and-hold": "#f2a600",
    f"{C.MA_DAYS}-day moving-average rule": "#ee7fac",
}
INK, MUTED, GRID = "#1C2536", "#5B6577", "#E6EAF0"
README_START, README_END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def pct(x, d=2):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:.{d}f}%"


def num(x, d=2):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def ci_verdict(lo, hi, better="higher"):
    if np.isnan(lo) or np.isnan(hi):
        return "not enough data to test"
    if lo > 0:
        return "the 95% interval is above zero" if better == "higher" else "the 95% interval is above zero (worse)"
    if hi < 0:
        return "the 95% interval is below zero"
    return "the 95% interval includes zero, so the difference is not statistically distinguishable from zero"


# ------------------------------------------------------------------ figures

def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.tick_params(colors=MUTED, labelsize=9)


def plot_equity(curves, path):
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
    last = {}
    for strat, color in STRATEGY_COLORS.items():
        c = curves[curves["strategy"] == strat]
        if c.empty:
            continue
        x = pd.to_datetime(c["exit_date"])
        ax.plot(x, c["wealth"], color=color, linewidth=2 if strat.startswith("Model") else 1.5, label=strat)
        last[strat] = (x.iloc[-1], c["wealth"].iloc[-1], color)
    # Direct labels at line ends, nudged apart so they don't collide.
    ys = sorted(last.items(), key=lambda kv: kv[1][1])
    placed = []
    span = ax.get_ylim()[1] - ax.get_ylim()[0]
    for strat, (x, y, color) in ys:
        yy = y
        while any(abs(yy - p) < span * 0.045 for p in placed):
            yy += span * 0.045
        placed.append(yy)
        ax.annotate(f"{strat}  {y:.2f}x", (x, y), xytext=(6, (yy - y) / span * 300), textcoords="offset points",
                    fontsize=8, color=INK, va="center")
    ax.set_ylabel(f"Growth of $1 (after {C.COST_BPS} bps costs)", color=MUTED, fontsize=9)
    ax.set_title("Walk-forward backtest: out-of-sample growth of $1", loc="left", color=INK, fontsize=12)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _style(ax)
    fig.subplots_adjust(right=0.68)
    fig.savefig(path)
    plt.close(fig)


def plot_caar(path_df, path):
    bms = list(path_df["benchmark"].unique())
    fig, axes = plt.subplots(1, len(bms), figsize=(9, 3.8), dpi=150, sharey=True, squeeze=False)
    for ax, bm in zip(axes[0], bms):
        d = path_df[path_df["benchmark"] == bm]
        ax.fill_between(d["rel_day"], d["ci_low"] * 100, d["ci_high"] * 100, color="#257de0", alpha=0.15,
                        linewidth=0, label="95% CI")
        ax.plot(d["rel_day"], d["caar"] * 100, color="#257de0", linewidth=2, label="Mean CAR")
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.axvline(0, color=MUTED, linewidth=0.8, linestyle=":")
        n = int(d["n_events"].max()) if len(d) else 0
        ax.set_title(f"vs {bm} (N = {n} events)", loc="left", color=INK, fontsize=10)
        ax.set_xlabel("Trading days relative to FDA approval (day 0)", color=MUTED, fontsize=9)
        _style(ax)
    axes[0][0].set_ylabel("Cumulative abnormal return (%)", color=MUTED, fontsize=9)
    axes[0][0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("FDA approvals: average cumulative abnormal return, days -20 to +20",
                 x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ------------------------------------------------------------------ tables

def _md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def build_tables(bt, ev):
    fm = bt["forecast_metrics"]
    forecast = pd.DataFrame({
        "Method": fm["method"],
        "Forecasts": fm["n_forecasts"].astype(int),
        "Directional accuracy": [pct(v) for v in fm["directional_accuracy"]],
        "95% CI (by month)": [f"{pct(a)} to {pct(b)}" if not np.isnan(a) else "n/a"
                              for a, b in zip(fm["acc_ci_low"], fm["acc_ci_high"])],
        "MAE (21-day return)": [pct(v, 3) for v in fm["mae"]],
    })
    sm = bt["strategy_metrics"]
    main = sm[sm["cost_bps"] == C.COST_BPS].sort_values("sharpe", ascending=False)
    strat = pd.DataFrame({
        "Strategy": main["strategy"],
        "CAGR": [pct(v) for v in main["cagr"]],
        "Volatility": [pct(v) for v in main["ann_vol"]],
        "Sharpe": [num(v) for v in main["sharpe"]],
        "Max drawdown": [pct(v) for v in main["max_drawdown"]],
        "Avg turnover / month": [pct(v, 0) for v in main["avg_turnover"]],
        "Months": main["n_periods"].astype(int),
    })
    p = bt["paired"]
    paired = pd.DataFrame({
        "Model minus": p["baseline"],
        "Mean monthly diff": [pct(v) for v in p["mean_diff"]],
        "95% CI": [f"{pct(a)} to {pct(b)}" for a, b in zip(p["ci_low"], p["ci_high"])],
        "p-value": [num(v, 3) for v in p["p_value"]],
        "Months": p["n_periods"].astype(int),
    })
    model_name = f"Model top-{C.TOP_K}"
    sens = (bt["strategy_metrics"][bt["strategy_metrics"]["strategy"].isin([model_name, "Equal-weight all, monthly rebalance", f"{C.MARKET} buy-and-hold"])]
            .pivot(index="cost_bps", columns="strategy", values="sharpe").reset_index())
    sens.columns.name = None
    sens = sens.rename(columns={"cost_bps": "Cost (bps, one-way)"})
    for c in sens.columns[1:]:
        sens[c] = [num(v) for v in sens[c]]
    sens["Cost (bps, one-way)"] = sens["Cost (bps, one-way)"].astype(int)

    s = ev["summary"]
    s_all = s[s["subset"] == "All approvals"]
    car = pd.DataFrame({
        "Benchmark": s_all["benchmark"],
        "Window": [f"[{int(a)}, {int(b):+d}]" for a, b in zip(s_all["lo"], s_all["hi"])],
        "N events": s_all["n_events"].astype(int),
        "Mean CAR": [pct(v) for v in s_all["mean_car"]],
        "95% CI (t)": [f"{pct(a)} to {pct(b)}" for a, b in zip(s_all["ci_low"], s_all["ci_high"])],
        "95% CI (bootstrap)": [f"{pct(a)} to {pct(b)}" for a, b in zip(s_all["boot_ci_low"], s_all["boot_ci_high"])],
        "p-value": [num(v, 3) for v in s_all["p_value"]],
        "Share positive": [pct(v, 0) for v in s_all["share_positive"]],
    })
    return {"forecast": forecast, "strategies": strat, "paired": paired, "cost_sensitivity": sens, "car": car}


# ------------------------------------------------------------------ prose

def findings(bt, ev):
    """Plain-English findings generated from the numbers."""
    out = []
    model = f"Model top-{C.TOP_K}"
    sm = bt["strategy_metrics"].set_index(["strategy", "cost_bps"])
    m = sm.loc[(model, C.COST_BPS)]
    best = sm.xs(C.COST_BPS, level="cost_bps")["sharpe"].drop(model).idxmax()
    b = sm.loc[(best, C.COST_BPS)]
    out.append(f"After {C.COST_BPS} bps one-way costs, the model portfolio's Sharpe ratio was {num(m.sharpe)} "
               f"(CAGR {pct(m.cagr)}). The best baseline by Sharpe was **{best}** at {num(b.sharpe)} "
               f"(CAGR {pct(b.cagr)}). "
               + ("The model's Sharpe was higher." if m.sharpe > b.sharpe else
                  "**The model did not beat the best baseline.**"))
    for _, r in bt["paired"].iterrows():
        out.append(f"Model minus {r['baseline']}: {pct(r['mean_diff'])} per month on average; "
                   f"{ci_verdict(r['ci_low'], r['ci_high'])} (p = {num(r['p_value'], 3)}, {int(r['n_periods'])} months).")
    fm = bt["forecast_metrics"].set_index("method")
    mrow = fm.loc["Model (gradient boosting)"]
    up = fm.loc["Always up (buy-and-hold view)"]
    out.append(f"Direction of the next 21-day return: the model was right {pct(mrow.directional_accuracy)} of the time; "
               f"simply predicting \"up\" every time was right {pct(up.directional_accuracy)}.")
    mae = bt["mae_vs_random_walk"].set_index("method").loc["Model (gradient boosting)"]
    rw = fm.loc["Random walk (price stays the same)"]
    if mae.ci_low > 0:
        mae_v = "the model's error is significantly LARGER than the random walk's (95% CI above zero)"
    elif mae.ci_high < 0:
        mae_v = "the model's error is significantly smaller than the random walk's (95% CI below zero)"
    else:
        mae_v = "the 95% interval includes zero, so the model does not beat the random walk"
    out.append(f"Forecast error (MAE): model {pct(mrow.mae, 3)} vs random walk {pct(rw.mae, 3)}; "
               f"average monthly difference {pct(mae.mean_diff, 3)}: {mae_v}.")
    bm = bt["beat_market"]
    out.append(f"Beat-the-market classifier: AUC {num(bm['auc'], 3)} (0.500 = no skill); "
               f"accuracy {pct(bm['model_accuracy'])} vs {pct(bm['majority_baseline'])} for always guessing the more common outcome.")
    s = ev["summary"]
    for bmk in (C.MARKET, C.BIOTECH):
        r = s[(s["subset"] == "All approvals") & (s["benchmark"] == bmk) & (s["lo"] == 0) & (s["hi"] == 1)]
        if r.empty:
            continue
        r = r.iloc[0]
        out.append(f"FDA approvals, days 0 to +1 vs {bmk}: mean abnormal return {pct(r.mean_car)} "
                   f"(95% CI {pct(r.ci_low)} to {pct(r.ci_high)}, N = {int(r.n_events)}); {ci_verdict(r.ci_low, r.ci_high)}.")
    return out


# ------------------------------------------------------------------ writer

def write(bt, ev, meta):
    out = C.RESULTS_DIR
    (out / "figures").mkdir(parents=True, exist_ok=True)
    for name, df in [("forecast_metrics", bt["forecast_metrics"]), ("mae_vs_random_walk", bt["mae_vs_random_walk"]),
                     ("strategy_metrics", bt["strategy_metrics"]), ("paired_vs_model", bt["paired"]),
                     ("equity_curves", bt["curves"]), ("walk_forward_folds", bt["folds"]),
                     ("event_car_summary", ev["summary"]), ("event_caar_path", ev["path"]),
                     ("fda_events", ev["events"]), ("fda_events_by_ticker", ev["by_ticker"]),
                     ("event_betas", ev["betas"]), ("fda_sponsor_matches", ev["sponsor_matches"]),
                     ("fda_approvals_by_ticker", ev["approvals_by_ticker"])]:
        df.to_csv(out / f"{name}.csv", index=False)
    plot_equity(bt["curves"], out / "figures" / "equity_curves.png")
    plot_caar(ev["path"], out / "figures" / "fda_caar.png")

    tables = build_tables(bt, ev)
    text = findings(bt, ev)
    summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "data": meta,
        "settings": {"universe_size": len(C.UNIVERSE), "horizon_days": C.HORIZON, "top_k": C.TOP_K,
                     "cost_bps": C.COST_BPS, "ma_days": C.MA_DAYS, "market": C.MARKET, "biotech": C.BIOTECH,
                     "estimation_window": list(C.EST_WINDOW), "min_train_years": C.MIN_TRAIN_YEARS},
        "backtest_sample": {k: str(v) for k, v in bt["sample"].items()},
        "insider_data": {k: str(v) for k, v in bt["insider"].items()},
        "beat_market": {k: float(v) for k, v in bt["beat_market"].items()},
        "event_counts": {k: str(v) for k, v in ev["counts"].items()},
        "findings": text,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    md = readme_section(tables, text, bt, ev, meta)
    (out / "RESULTS.md").write_text(md)
    update_readme(md)
    return summary


def readme_section(t, text, bt, ev, meta):
    s, cnt = bt["sample"], ev["counts"]
    return f"""{README_START}
## Results

> **Not financial advice.** This is a learning and research project. Past results, especially backtests,
> do not predict future returns.

_Generated {datetime.now():%Y-%m-%d} by `python run_research.py` from {meta['price_source']} prices
({meta['price_start']} to {meta['price_end']}). Full-precision numbers are in `results/*.csv`._

### Key findings
{chr(10).join('- ' + x for x in text)}

### 1. Does the prediction model beat simple baselines?
Out-of-sample sample: **{int(s['n_rows']):,} stock-months** ({int(s['n_stocks'])} stocks, {int(s['n_periods'])} months,
{str(s['first_signal'])[:10]} to {str(s['last_exit'])[:10]}).

**Forecast accuracy** (next 21 trading days; same rows for every method)

{_md(t['forecast'])}

**Portfolios** (monthly rebalance, {C.COST_BPS} bps one-way cost, Sharpe uses the 13-week T-bill as the risk-free rate)

{_md(t['strategies'])}

![Equity curves](results/figures/equity_curves.png)

**Is the model's edge statistically real?** (paired monthly differences, model minus baseline)

{_md(t['paired'])}

**Sharpe ratio at different trading costs**

{_md(t['cost_sensitivity'])}

### 2. Event study: FDA approvals
openFDA returned {int(cnt['approvals_raw'])} original NDA/BLA approvals for these companies (all years);
{int(cnt['approvals_in_price_window'])} fall inside the price history and became {int(cnt['events_after_merging_same_day'])} events after
merging same-day approvals; {int(cnt['dropped_overlapping'])} overlapping events were dropped and
{int(cnt['events_with_enough_history'])} had enough price history to estimate a market model.

{_md(t['car'])}

![FDA event study](results/figures/fda_caar.png)

### Methods
- **Data:** daily adjusted closes from Yahoo Finance (yfinance); insider purchases from the SEC's quarterly
  Insider Transactions Data Sets (Form 4, code P, matched to companies by CIK); FDA original NDA/BLA approvals
  from openFDA; risk-free rate from the 13-week T-bill (^IRX). Everything is stored in DuckDB, and features,
  baselines, portfolio accounting and the event study are written in SQL (`research/sql/`).
- **No look-ahead:** features use data up to the signal day's close; insider filings count only if filed before
  the signal day; trades execute at the next day's close; each yearly model is trained only on rows whose holding
  period ended before the first test trade (checked by an assertion and by tests that scramble future prices).
- **Model:** gradient-boosted trees (scikit-learn), hyperparameters fixed in advance (not tuned on test data),
  retrained every year on an expanding window. Features: 1/3/6-month momentum, 1-month volatility, distance from
  the 1-year high, insider purchase counts and value.
- **Baselines:** random walk (no change), historical mean, always-up, a {C.MA_DAYS}-day moving-average rule,
  equal-weight (monthly rebalanced and buy-and-hold) and {C.MARKET} buy-and-hold.
- **Costs:** {C.COST_BPS} bps per dollar traded (one-way), charged on turnover computed from drifted weights;
  sensitivity from {min(C.COST_SENSITIVITY_BPS)} to {max(C.COST_SENSITIVITY_BPS)} bps.
- **Event study:** market model estimated on days {C.EST_WINDOW[0]} to {C.EST_WINDOW[1]} (at least
  {C.EST_MIN_OBS} days) against {C.MARKET} and {C.BIOTECH}; day 0 is the first trading day on or after the FDA
  action date; t-based and bootstrap ({C.BOOTSTRAP_REPS:,} resamples) 95% confidence intervals.
- **Tests:** `pytest` checks the portfolio math against hand calculations and checks for look-ahead, and confirms the
  pipeline finds effects planted in synthetic data and finds nothing in pure noise.

### Limitations
- **Survivorship bias:** the 40 stocks were chosen in 2026, so the list favours companies that did well. This
  flatters every stock-based strategy, the model included.
- **Small sample:** {int(s['n_periods'])} out-of-sample months is short; confidence intervals are wide.
- **Overlapping stocks within a month are correlated:** accuracy intervals treat each month as one observation.
- **Data quality:** Yahoo Finance data is free but unofficial; openFDA approval dates are FDA action dates, which
  are often anticipated by the market, and big-pharma approvals are small relative to company size. CBER products
  (most vaccines) are not in drugs@FDA, so Moderna has no events, and some newer biologics (BLAs), for example
  many recent Janssen/J&J drugs, are missing from openFDA's Drugs@FDA data. See results/fda_sponsor_matches.csv.
- **Insider data lag:** the SEC publishes its insider-transaction data sets quarterly with a delay, so the most
  recent months have no insider-buying data. The model sees zero insider buys there.
- **Costs are simplified:** a flat cost per trade, no market impact, no taxes, no cost to exit at the end.
{README_END}"""


def update_readme(section):
    path = C.ROOT / "README.md"
    text = path.read_text() if path.exists() else ""
    if README_START in text and README_END in text:
        text = re.sub(re.escape(README_START) + r".*?" + re.escape(README_END), lambda _: section, text, flags=re.S)
    else:
        text = text.rstrip() + "\n\n" + section + "\n"
    path.write_text(text)
