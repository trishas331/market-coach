"""
Edge Lab: insider-buying scanner + prediction model + honest backtest
=====================================================================

Question the model answers:
    "What's the probability this stock beats the market (VTI) over the next ~month?"

Signals (features), all based ONLY on info public at that moment:
    - Momentum: 1, 3 and 6 month returns
    - Volatility over the last month
    - Distance from the 1-year high
    - Insider buying: open-market purchases by executives/directors in the last 90 days
      (from SEC Form 4 filings, dated by FILING date so the model never peeks)

Setup (one time):
    pip install yfinance pandas numpy scikit-learn requests

Run:
    python edge_lab.py

First run downloads a lot of SEC filings (cached in ./cache), so it can take
10-20 minutes. Later runs are fast.

For learning, not financial advice.
"""

import hashlib
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

# ============================== SETTINGS ==============================

# The SEC requires a contact in the User-Agent. Set it as an environment variable,
# never in code:   export SEC_USER_AGENT="Your Name you@example.com"
import os
SEC_CONTACT = os.environ.get("SEC_USER_AGENT", "")

# Stocks the model learns from. More stocks = more examples to learn from.
TRAIN_UNIVERSE = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "ORCL", "IBM", "CSCO", "INTC",
    "LLY", "UNH", "JNJ", "PFE", "MRK", "ABBV", "ISRG", "SYK", "MDT", "MRNA",
    "JPM", "BAC", "V", "MA", "BRK-B", "TRV", "COST", "WMT", "ROST", "MDLZ",
    "XOM", "CVX", "CAT", "GE", "LMT", "NOC", "GD", "F", "AAL", "WM",
]
# Stocks you want predictions for today.
WATCHLIST = ["NVDA", "MSFT", "AAPL", "LLY", "ISRG", "PFE", "MRNA", "AAL", "F"]

BENCHMARK = "VTI"        # "the market"
HORIZON = 21             # trading days ahead (~1 month)
START = "2018-01-01"
TOP_K = 5                # backtest: buy the 5 highest-probability stocks each month

CACHE = Path("cache")

# ======================================================================
#                          SEC insider buying
# ======================================================================

def _sec_get(url):
    """GET from SEC with caching and polite rate limiting (SEC allows ~10/sec)."""
    if "@" not in SEC_CONTACT:
        raise SystemExit('Set SEC_USER_AGENT first, e.g. export SEC_USER_AGENT="Your Name you@example.com"')
    CACHE.mkdir(exist_ok=True)
    f = CACHE / (hashlib.md5(url.encode()).hexdigest() + ".txt")
    if f.exists():
        return f.read_text()
    time.sleep(0.12)
    r = requests.get(url, headers={"User-Agent": SEC_CONTACT}, timeout=30)
    r.raise_for_status()
    f.write_text(r.text)
    return r.text


def ticker_cik_map():
    import json
    data = json.loads(_sec_get("https://www.sec.gov/files/company_tickers.json"))
    return {v["ticker"].upper().replace(".", "-"): str(v["cik_str"]).zfill(10)
            for v in data.values()}


def parse_form4(xml_text):
    """Return open-market PURCHASES (code 'P') from one Form 4 XML."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []
    owner = root.findtext("reportingOwner/reportingOwnerId/rptOwnerName") or "?"
    buys = []
    for t in root.iter("nonDerivativeTransaction"):
        if t.findtext("transactionCoding/transactionCode") != "P":
            continue
        try:
            shares = float(t.findtext("transactionAmounts/transactionShares/value") or 0)
            price = float(t.findtext("transactionAmounts/transactionPricePerShare/value") or 0)
        except ValueError:
            continue
        buys.append({"owner": owner, "value": shares * price})
    return buys


def insider_buys(ticker, cik_map, since=START, max_filings=400):
    """All open-market insider purchases for a ticker, dated by filing date."""
    cik = cik_map.get(ticker)
    if not cik:
        return pd.DataFrame(columns=["ticker", "filed", "owner", "value"])
    import json
    subs = json.loads(_sec_get(f"https://data.sec.gov/submissions/CIK{cik}.json"))
    recent = pd.DataFrame(subs["filings"]["recent"])
    f4 = recent[(recent["form"] == "4") & (recent["filingDate"] >= since)].head(max_filings)
    rows = []
    for _, r in f4.iterrows():
        acc = r["accessionNumber"].replace("-", "")
        doc = r["primaryDocument"].split("/")[-1]  # raw XML, not the styled view
        url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc}/{doc}"
        try:
            for b in parse_form4(_sec_get(url)):
                rows.append({"ticker": ticker, "filed": r["filingDate"], **b})
        except requests.RequestException:
            continue
    df = pd.DataFrame(rows, columns=["ticker", "filed", "owner", "value"])
    df["filed"] = pd.to_datetime(df["filed"])
    return df


# ======================================================================
#                         Features + target
# ======================================================================

FEATURES = ["ret_1m", "ret_3m", "ret_6m", "vol_1m", "from_high",
            "ins_count_30d", "ins_people_30d",
            "ins_count_90d", "ins_people_90d", "ins_value_90d"]


def build_dataset(prices, insiders, benchmark=BENCHMARK, horizon=HORIZON):
    """One row per (stock, rebalance date). Target = beat the benchmark next month?"""
    rets = prices.pct_change()
    dates = prices.index[126::horizon]  # monthly, after 6 months of history
    rows = []
    for d in dates:
        i = prices.index.get_loc(d)
        fwd_end = i + horizon
        bench_fwd = (prices[benchmark].iloc[fwd_end] / prices[benchmark].iloc[i] - 1
                     if fwd_end < len(prices) else np.nan)
        for t in prices.columns:
            if t == benchmark:
                continue
            p = prices[t]
            if pd.isna(p.iloc[i]) or pd.isna(p.iloc[i - 126]):
                continue
            fwd = p.iloc[fwd_end] / p.iloc[i] - 1 if fwd_end < len(prices) else np.nan
            ins = insiders[(insiders["ticker"] == t) &
                           (insiders["filed"] <= d) &
                           (insiders["filed"] > d - pd.Timedelta(days=90))]
            recent = ins[ins["filed"] > d - pd.Timedelta(days=30)]
            rows.append({
                "date": d, "ticker": t,
                "ret_1m": p.iloc[i] / p.iloc[i - 21] - 1,
                "ret_3m": p.iloc[i] / p.iloc[i - 63] - 1,
                "ret_6m": p.iloc[i] / p.iloc[i - 126] - 1,
                "vol_1m": rets[t].iloc[i - 20:i + 1].std() * np.sqrt(252),
                "from_high": p.iloc[i] / p.iloc[max(0, i - 252):i + 1].max() - 1,
                "ins_count_30d": len(recent),
                "ins_people_30d": recent["owner"].nunique(),
                "ins_count_90d": len(ins),
                "ins_people_90d": ins["owner"].nunique(),
                "ins_value_90d": np.log1p(ins["value"].sum()),
                "fwd_ret": fwd, "bench_fwd": bench_fwd,
                "target": (fwd > bench_fwd) if pd.notna(fwd) and pd.notna(bench_fwd) else np.nan,
            })
    return pd.DataFrame(rows)


# ======================================================================
#              Walk-forward test (no peeking into the future)
# ======================================================================

def walk_forward(ds, first_test_year=None):
    """Train only on the past, test on the next year, roll forward."""
    labeled = ds.dropna(subset=["target"]).copy()
    labeled["target"] = labeled["target"].astype(int)
    years = sorted(labeled["date"].dt.year.unique())
    first_test_year = first_test_year or years[2]  # need 2 years to learn from
    preds = []
    for y in [yr for yr in years if yr >= first_test_year]:
        # Gap of one horizon so training targets don't overlap the test period.
        cutoff = pd.Timestamp(f"{y}-01-01") - pd.Timedelta(days=45)
        train = labeled[labeled["date"] < cutoff]
        test = labeled[labeled["date"].dt.year == y]
        if len(train) < 200 or test.empty:
            continue
        model = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05,
                                               max_iter=200, random_state=0)
        model.fit(train[FEATURES], train["target"])
        out = test.copy()
        out["prob"] = model.predict_proba(test[FEATURES])[:, 1]
        preds.append(out)
    return pd.concat(preds) if preds else pd.DataFrame()


def report(oos, top_k=TOP_K):
    y, p = oos["target"], oos["prob"]
    acc = accuracy_score(y, p > 0.5)
    base = max(y.mean(), 1 - y.mean())
    auc = roc_auc_score(y, p)
    print("\n=== Honest test (only data the model had never seen) ===")
    print(f"Predictions tested:   {len(oos):,}")
    print(f"Model accuracy:       {acc:.1%}")
    print(f"Coin-flip baseline:   {base:.1%}   (always guessing the more common answer)")
    print(f"AUC:                  {auc:.3f}   (0.50 = no skill; 0.53+ is interesting in finance)")

    # Backtest: each month buy the top-k by probability, compare to the market.
    monthly = (oos.sort_values("prob", ascending=False)
               .groupby("date").head(top_k)
               .groupby("date").agg(strategy=("fwd_ret", "mean"), market=("bench_fwd", "first")))
    growth = (1 + monthly).cumprod()
    years = len(monthly) * HORIZON / 252
    cagr = growth.iloc[-1] ** (1 / years) - 1
    hit = (monthly["strategy"] > monthly["market"]).mean()
    print(f"\n=== Backtest: top {top_k} picks each month vs {BENCHMARK} ===")
    print(f"Months:               {len(monthly)}")
    print(f"$1,000 became:        strategy ${1000 * growth['strategy'].iloc[-1]:,.0f}"
          f"  vs  market ${1000 * growth['market'].iloc[-1]:,.0f}")
    print(f"Yearly return:        strategy {cagr['strategy']:.1%}  vs  market {cagr['market']:.1%}")
    print(f"Months it won:        {hit:.0%}")
    print("Note: ignores taxes, trading costs and the fact that the stock list was")
    print("picked today (survivorship bias), so real results would be worse.")
    return monthly


def predict_now(prices, insiders, ds, watchlist=None):
    watchlist = watchlist or WATCHLIST
    labeled = ds.dropna(subset=["target"]).copy()
    model = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05,
                                           max_iter=200, random_state=0)
    model.fit(labeled[FEATURES], labeled["target"].astype(int))
    latest = build_dataset(prices.iloc[-(126 + 1):], insiders)
    latest = latest[latest["date"] == latest["date"].max()]
    latest = latest[latest["ticker"].isin(watchlist)].copy()
    latest["prob_beat_market"] = model.predict_proba(latest[FEATURES])[:, 1]
    cols = ["ticker", "prob_beat_market", "ret_3m", "from_high", "ins_people_90d"]
    out = latest[cols].sort_values("prob_beat_market", ascending=False)
    print(f"\n=== Today's predictions: chance of beating {BENCHMARK} next month ===")
    print(out.to_string(index=False, formatters={
        "prob_beat_market": "{:.0%}".format, "ret_3m": "{:+.0%}".format,
        "from_high": "{:+.0%}".format}))
    print("Treat these as one input, not a buy signal. ~50% means 'no idea'.")
    return out


# ======================================================================

def main():
    tickers = sorted(set(TRAIN_UNIVERSE + WATCHLIST + [BENCHMARK]))
    print("Downloading prices...")
    prices = yf.download(tickers, start=START, progress=False, auto_adjust=True)["Close"]
    prices = prices.dropna(how="all").ffill()

    print("Scanning SEC insider purchases (cached after the first run)...")
    cik_map = ticker_cik_map()
    insiders = pd.concat([insider_buys(t, cik_map) for t in tickers if t != BENCHMARK],
                         ignore_index=True)
    insiders.to_csv("insider_buys.csv", index=False)
    print(f"Found {len(insiders)} insider purchases -> insider_buys.csv")

    ds = build_dataset(prices, insiders)
    oos = walk_forward(ds)
    monthly = report(oos)
    preds = predict_now(prices, insiders, ds)

    # Save results so the Streamlit app can show them.
    import json
    preds.to_csv("predictions.csv", index=False)
    monthly.to_csv("backtest_monthly.csv")
    y, p = oos["target"], oos["prob"]
    json.dump({"run_date": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
               "auc": float(roc_auc_score(y, p)),
               "accuracy": float(accuracy_score(y, p > 0.5)),
               "baseline": float(max(y.mean(), 1 - y.mean())),
               "tested": int(len(oos))},
              open("model_metrics.json", "w"), indent=2)
    print("\nSaved predictions.csv, backtest_monthly.csv, model_metrics.json for the app.")


if __name__ == "__main__":
    main()
