"""
Market Coach: Streamlit app
---------------------------
Learn investing with real data and guardrails: lessons, a pre-trade checklist,
practice trades, watchlist, skim rule, news mood, predictions and healthcare catalysts.

Setup (one time):
    pip install -r requirements.txt

Run on your laptop:
    streamlit run app.py
"""

from datetime import datetime, timezone

import pandas as pd
import plotly.express as px
import streamlit as st
import yfinance as yf

import coach
import learn
import results_page
import style
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

APP_NAME = "Market Coach"  # rename it whatever you like
st.set_page_config(page_title=APP_NAME, page_icon="📈", layout="wide")
style.apply()

DEFAULT_WATCHLIST = "IBIT, BTC-USD, ETH-USD, NVDA, MSFT, AAPL, SWTSX, LLY, ISRG"
_analyzer = SentimentIntensityAnalyzer()
# The default scorer doesn't know market slang, so teach it common headline words.
_analyzer.lexicon.update({
    "soar": 2.5, "soars": 2.5, "surge": 2.3, "surges": 2.3, "rally": 2.0, "rallies": 2.0,
    "jump": 1.8, "jumps": 1.8, "beat": 1.8, "beats": 1.8, "upgrade": 2.0, "upgraded": 2.0,
    "record": 1.2, "bullish": 2.2, "outperform": 1.8, "gains": 1.5, "rebound": 1.8,
    "plunge": -2.6, "plunges": -2.6, "tumble": -2.3, "tumbles": -2.3, "slump": -2.2,
    "slumps": -2.2, "sink": -2.0, "sinks": -2.0, "miss": -1.8, "misses": -1.8,
    "downgrade": -2.0, "downgraded": -2.0, "bearish": -2.2, "selloff": -2.2,
    "layoffs": -1.8, "lawsuit": -1.5, "probe": -1.5, "recall": -1.5, "crash": -2.8,
})


# ----------------------------- data -----------------------------------

@st.cache_data(ttl=900)  # refresh at most every 15 minutes
def fetch_prices(tickers):
    data = yf.download(list(tickers), period="1y", interval="1d",
                       progress=False, auto_adjust=True)
    if isinstance(data.columns, pd.MultiIndex):
        return data["Close"]
    closes = data[["Close"]]
    closes.columns = list(tickers)
    return closes


@st.cache_data(ttl=900)
def fetch_news(ticker, limit=8):
    try:
        raw = yf.Ticker(ticker).news or []
    except Exception:
        return []
    return [n for n in (parse_news_item(i) for i in raw[:limit]) if n]


def parse_news_item(item):
    """Handle both the newer and older yfinance news formats."""
    c = item.get("content", item)
    title = c.get("title")
    if not title:
        return None
    provider = c.get("provider")
    publisher = provider.get("displayName") if isinstance(provider, dict) else c.get("publisher", "")
    url_obj = c.get("canonicalUrl") or c.get("clickThroughUrl")
    link = url_obj.get("url") if isinstance(url_obj, dict) else c.get("link", "")
    when = c.get("pubDate")
    if not when and c.get("providerPublishTime"):
        when = datetime.fromtimestamp(c["providerPublishTime"], tz=timezone.utc).isoformat()
    score = _analyzer.polarity_scores(title)["compound"]
    return {"title": title, "publisher": publisher or "", "link": link or "",
            "published": (when or "")[:10], "sentiment": score}


def summarize(closes):
    rows = []
    for t in closes.columns:
        s = closes[t].dropna()
        if len(s) < 2:
            continue
        price = s.iloc[-1]

        def pct(days):
            return None if len(s) <= days else (price / s.iloc[-1 - days] - 1) * 100

        rows.append({"Ticker": t, "Price": price, "Day %": pct(1), "1 Week %": pct(5),
                     "1 Month %": pct(21), "From 1yr High %": (price / s.max() - 1) * 100})
    return pd.DataFrame(rows).set_index("Ticker").round(2)


def mood_label(score):
    if score >= 0.15:
        return "▲ Positive"
    if score <= -0.15:
        return "▼ Negative"
    return "● Neutral"


def skim_status(price, shares, base, trigger):
    value = shares * price
    target = base * (1 + trigger)
    if value >= target:
        return "skim", value, value - base, target
    if value < base:
        return "below", value, 0.0, target
    return "hold", value, 0.0, target


# ----------------------------- sidebar --------------------------------

st.sidebar.header("Settings")
tickers_text = st.sidebar.text_area("Watchlist (comma-separated)", DEFAULT_WATCHLIST)
tickers = tuple(sorted({t.strip().upper() for t in tickers_text.split(",") if t.strip()}))

st.sidebar.subheader("Bitcoin skim rule")
skim_ticker = st.sidebar.text_input("Ticker", "IBIT").upper()
shares = st.sidebar.number_input("Shares you own", min_value=0.0, value=0.0, step=1.0)
base = st.sidebar.number_input("Your base ($ put in)", min_value=0.0, value=1000.0, step=50.0)
trigger = st.sidebar.slider("Skim when this % above base", 5, 50, 20) / 100
tax_pct = st.sidebar.slider("Set aside for taxes (%)", 0, 40, 25) / 100

if st.sidebar.button("Refresh prices"):
    st.cache_data.clear()

all_tickers = tuple(sorted(set(tickers) | {skim_ticker, coach.BENCH}))

# ----------------------------- main -----------------------------------

header = st.container()  # the hero sentence goes above the tabs

(tab_learn, tab_buy, tab_practice, tab_watch, tab_skim,
 tab_news, tab_pred, tab_cat, tab_results) = st.tabs(
    ["Learn", "Before you buy", "Practice trades", "Watchlist", "Skim check",
     "News mood", "Predictions", "Health catalysts", "Results"])

# These tabs work even if live prices can't load.
with tab_results:
    results_page.render()
with tab_learn:
    learn.render()
with tab_buy:
    coach.before_you_buy()

try:
    closes = fetch_prices(all_tickers)
except Exception as e:
    with header:
        style.hero(None, APP_NAME)
    with tab_watch:
        st.error(f"Prices didn't load ({e}). Check your internet connection, then press "
                 "Refresh prices in the sidebar.")
    st.stop()

with header:
    style.hero(closes, APP_NAME, coach.BENCH)
with tab_practice:
    coach.practice_trades()

shown = [c for c in closes.columns if c in set(tickers) | {skim_ticker}]
summary = summarize(closes[shown])

with tab_watch:
    st.dataframe(
        summary.style.format({"Price": "${:,.2f}", "Day %": "{:+.1f}%", "1 Week %": "{:+.1f}%",
                              "1 Month %": "{:+.1f}%", "From 1yr High %": "{:+.1f}%"}, na_rep="-")
        .map(lambda v: f"color: {style.GAIN}" if isinstance(v, (int, float)) and v > 0
             else (f"color: {style.LOSS}" if isinstance(v, (int, float)) and v < 0 else ""),
             subset=["Day %", "1 Week %", "1 Month %"]),
        width="stretch",
    )
    pick = st.selectbox("Chart a ticker", list(summary.index))
    period = st.radio("Range", ["1M", "3M", "6M", "1Y"], horizontal=True, index=3)
    days = {"1M": 21, "3M": 63, "6M": 126, "1Y": 252}[period]
    series = closes[pick].dropna().tail(days)
    fig = px.line(series, labels={"value": "Price ($)", "index": ""}, title=pick)
    fig.update_traces(line=dict(color=style.BLUE, width=2),
                      hovertemplate="%{x|%b %d, %Y}<br>$%{y:,.2f}<extra></extra>")
    st.plotly_chart(fig.update_layout(showlegend=False, hovermode="closest"), width="stretch", theme=None)

with tab_skim:
    if skim_ticker not in closes.columns or shares <= 0:
        st.info(f"Enter how many {skim_ticker} shares you own in the sidebar.")
    else:
        price = closes[skim_ticker].dropna().iloc[-1]
        status, value, extra, target = skim_status(price, shares, base, trigger)
        c1, c2, c3 = st.columns(3)
        c1.metric("Current value", f"${value:,.2f}", f"{(value / base - 1) * 100:+.1f}% vs base")
        c2.metric("Base", f"${base:,.2f}")
        c3.metric("Skim unlocks at", f"${target:,.2f}")
        if status == "skim":
            st.success(f"**Skim time.** Sell about ${extra:,.2f} ({extra / price:.4f} shares). "
                       f"Set aside ${extra * tax_pct:,.2f} for taxes.")
        elif status == "below":
            st.warning("**Below base.** Don't touch it, and don't top it up from your paycheck.")
        else:
            st.info(f"**Holding.** ${target - value:,.2f} to go until you can skim.")

with tab_news:
    st.write("Headlines from Yahoo Finance. Mood is an automatic score of each headline's "
             "tone, from −1 (negative) to +1 (positive). It's a rough signal, not a prediction.")
    moods = []
    for t in tickers:
        items = fetch_news(t)
        if not items:
            continue
        avg = sum(i["sentiment"] for i in items) / len(items)
        moods.append({"Ticker": t, "Mood": avg, "Headlines": len(items)})
        with st.expander(f"{t}: {mood_label(avg)} ({avg:+.2f}), {len(items)} headline{'s' if len(items) != 1 else ''}"):
            for i in items:
                st.markdown(f"{mood_label(i['sentiment']).split()[0]} [{i['title']}]({i['link']})  \n"
                            f"<small>{i['publisher']}, {i['published']}</small>",
                            unsafe_allow_html=True)
    if moods:
        mood_df = pd.DataFrame(moods).sort_values("Mood")
        mood_df["Tone"] = mood_df["Mood"].map(
            lambda v: "Positive" if v >= 0.15 else ("Negative" if v <= -0.15 else "Neutral"))
        fig = px.bar(mood_df, x="Mood", y="Ticker", orientation="h", color="Tone",
                     color_discrete_map={"Positive": style.BLUE, "Negative": style.OCHRE,
                                         "Neutral": "#8A93A3"},
                     range_x=[-1, 1], title="Headline mood by ticker")
        fig.update_traces(marker_line_color="#fff", marker_line_width=2,
                          hovertemplate="%{y}: %{x:+.2f}<extra></extra>")
        fig.add_vline(x=0, line_color=style.LINE)
        st.plotly_chart(fig.update_layout(hovermode="closest", yaxis_title=None, legend_title_text=""),
                        width="stretch", theme=None)
    else:
        st.info("No headlines came back right now. Try Refresh in a few minutes.")

# ----------------------- Predictions (from edge_lab.py) -----------------------
with tab_pred:
    import json
    from pathlib import Path
    if not Path("predictions.csv").exists():
        st.info("Run `python edge_lab.py` in this folder first. It trains the model "
                "and saves results here. Re-run it about once a month.")
    else:
        m = json.loads(Path("model_metrics.json").read_text())
        st.caption(f"Model last trained {m['run_date']}")
        c1, c2, c3 = st.columns(3)
        c1.metric("AUC on unseen data", f"{m['auc']:.3f}",
                  help="0.50 = no skill. Around 0.53+ is interesting in finance.")
        c2.metric("Accuracy", f"{m['accuracy']:.1%}", f"{(m['accuracy'] - m['baseline']) * 100:+.1f} pts vs baseline")
        c3.metric("Predictions tested", f"{m['tested']:,}")
        if m["auc"] < 0.52:
            st.warning("The model shows little or no real skill on past data. "
                       "Treat these predictions as close to a coin flip.")

        preds = pd.read_csv("predictions.csv").rename(columns={
            "ticker": "Ticker", "prob_beat_market": "Chance to beat market",
            "ret_3m": "Last 3 months", "from_high": "From 1-year high",
            "ins_people_90d": "Insiders buying (90 days)"})
        st.subheader("Chance of beating the market next month")
        # Diverging scale: ochre below 50%, neutral at 50% (no idea), blue above.
        from matplotlib.colors import LinearSegmentedColormap
        cmap = LinearSegmentedColormap.from_list("coach", ["#EBCB9F", "#F4F5F7", "#B5CBE6"])
        st.dataframe(preds.style.format({"Chance to beat market": "{:.0%}", "Last 3 months": "{:+.0%}",
                                         "From 1-year high": "{:+.0%}"})
                     .background_gradient(subset=["Chance to beat market"], cmap=cmap,
                                          vmin=0.40, vmax=0.60),
                     width="stretch", hide_index=True)
        style.note("50% means the model has no idea. Even 57% means it's wrong more than "
                   "4 times out of 10. Use this as one input, never as a buy signal.")

        bt = pd.read_csv("backtest_monthly.csv", index_col=0, parse_dates=True)
        growth = (1 + bt).cumprod() * 1000
        growth.columns = ["Model's top picks", "Market (VTI)"]
        st.subheader("Backtest: $1,000 following the model vs the market")
        fig = px.line(growth, labels={"value": "Value ($)", "index": "", "variable": ""},
                      color_discrete_map={"Model's top picks": style.BLUE, "Market (VTI)": style.OCHRE})
        fig.update_traces(line_width=2, hovertemplate="$%{y:,.0f}")
        fig.update_layout(legend_title_text="")
        st.plotly_chart(fig, width="stretch", theme=None)
        st.caption("Ignores taxes and trading costs. Past results don't guarantee anything.")

# --------------------------- Healthcare catalysts -----------------------------
with tab_cat:
    from catalysts import SPONSORS, catalyst_tables

    @st.cache_data(ttl=6 * 3600)
    def load_catalysts(tks, ahead, back):
        return catalyst_tables(list(tks), ahead, back)

    st.write("Big healthcare stock moves often happen around **Phase 3 trial results** "
             "and **FDA approvals**. Edit `SPONSORS` in catalysts.py to add companies.")
    picked = st.multiselect("Companies", list(SPONSORS), default=list(SPONSORS))
    ahead = st.slider("Trial results due within (days)", 30, 365, 120)
    trials, approvals, errors = load_catalysts(tuple(picked), ahead, 180)

    st.subheader("Upcoming Phase 3 readouts")
    if trials.empty:
        st.info("No Phase 3 readouts found in that window.")
    else:
        st.dataframe(trials, width="stretch", hide_index=True,
                     column_config={"link": st.column_config.LinkColumn("Details")})
        st.caption("Dates marked ESTIMATED often slip. Results are usually announced "
                   "weeks to months after this date.")

    st.subheader("New FDA approvals in the last 180 days")
    if approvals.empty:
        st.info("No new approvals found.")
    else:
        st.dataframe(approvals, width="stretch", hide_index=True)
    for e in errors:
        st.caption(f"Couldn't load: {e}")

st.divider()
st.caption(f"Prices updated {datetime.now():%b %d, %I:%M %p} and may be delayed. "
           f"{APP_NAME} is an educational tool. Nothing here is a recommendation to buy or sell "
           "anything. Data from Yahoo Finance, SEC EDGAR, ClinicalTrials.gov and openFDA may be "
           "delayed or wrong. Investing involves risk, including losing money.")
