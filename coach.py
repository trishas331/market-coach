"""Guardrail features: crash-mode banner, Before You Buy checklist, Practice Trades."""

from datetime import date

import pandas as pd
import streamlit as st
import yfinance as yf

import style

BENCH = "VTI"  # "the whole market" for comparisons


# --------------------------- Before You Buy -----------------------------------

def before_you_buy():
    st.header("Check a trade before you make it")
    st.write("Answer honestly before buying anything risky. It takes 30 seconds and catches the "
             "mistakes that cost regular investors the most.")
    with st.form("checklist"):
        ticker = st.text_input("What are you buying?", placeholder="e.g. NVDA, BTC-USD")
        amount = st.number_input("How much ($)?", min_value=0.0, step=50.0)
        play_total = st.number_input("Total in your play/risky account ($), including this buy",
                                     min_value=0.0, step=100.0)
        reason = st.text_area("In one sentence, why are you buying it?")
        sell_rule = st.text_area("What would make you sell it?")
        st.markdown("**Check every statement that's true:**")
        q_lose = st.checkbox("I'd be okay if this money went to zero.")
        q_years = st.checkbox("I won't need this money for at least a year.")
        q_match = st.checkbox("I'm already getting my full employer match and have savings for emergencies.")
        q_fomo = st.checkbox("I'm buying mainly because it went up a lot recently or everyone is talking about it.")
        q_borrow = st.checkbox("I'm using borrowed money, margin or options.")
        q_down = st.checkbox("I'm trying to win back money I recently lost.")
        go = st.form_submit_button("Check my trade", type="primary")

    if not go:
        return
    stops, cautions, goods = [], [], []
    if q_borrow:
        stops.append("Borrowed money, margin or options can lose more than you put in. Skip this until you're experienced.")
    if not q_lose:
        stops.append("Only risk money you'd be okay losing. Lower the amount until you would be.")
    if q_down:
        stops.append("Trying to win back losses is the classic trap. Take a 48-hour break first.")
    if q_fomo:
        cautions.append("Buying after a big run-up often means buying after the move already happened. Wait 24 hours, then decide.")
    if not q_years:
        cautions.append("Money you need within a year shouldn't be in stocks or crypto.")
    if not q_match:
        cautions.append("The employer match and an emergency cushion usually come before risky bets.")
    if len(reason.strip()) < 15:
        cautions.append("Write a real reason. If you can't explain why in a sentence, you're guessing.")
    else:
        goods.append("You have a written reason.")
    if len(sell_rule.strip()) < 10:
        cautions.append("Decide your exit before you buy, for example: 'sell if it drops 30%' or 'sell when it's up 50%'.")
    else:
        goods.append("You have an exit plan.")
    if play_total > 0 and amount / play_total > 0.25:
        cautions.append(f"This is {amount / play_total:.0%} of your play account. Keep any one bet under ~25%.")

    if stops:
        st.error("**Don't make this trade yet.**")
        for s in stops:
            st.markdown(f"- {s}")
    elif cautions:
        st.warning("**Pause. Wait 24 hours, then check again.**")
    else:
        st.success(f"**This looks like a thought-through trade{f' in {ticker.upper()}' if ticker else ''}.**")
        st.caption("Thought-through doesn't mean it'll make money. It means you're deciding with a plan.")
    for c in cautions:
        st.markdown(f"- **Watch out:** {c}")
    for g in goods:
        st.markdown(f"- **Good:** {g}")
    if not stops:
        style.note("Try it in <b>Practice trades</b> first to see how your idea does without risking money.")


# --------------------------- Practice Trades ----------------------------------

JOURNAL_COLS = ["date", "ticker", "amount", "entry_price", "bench_entry", "reason"]


@st.cache_data(ttl=900)
def last_price(ticker):
    data = yf.download(ticker, period="5d", progress=False, auto_adjust=True)
    if data.empty:
        return None
    close = data["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    return float(close.dropna().iloc[-1])


def practice_trades():
    st.header("Practice with fake money")
    st.write("Make fake trades and see if your picks would have beaten just buying the whole "
             f"market ({BENCH}). If you can't beat it on paper, don't try with real money.")

    if "journal" not in st.session_state:
        st.session_state.journal = pd.DataFrame(columns=JOURNAL_COLS)

    up = st.file_uploader("Load your saved practice trades (CSV)", type="csv")
    if up is not None and st.session_state.get("loaded_name") != up.name:
        st.session_state.journal = pd.read_csv(up)
        st.session_state.loaded_name = up.name

    with st.form("new_trade", clear_on_submit=True):
        c1, c2 = st.columns(2)
        ticker = c1.text_input("Ticker", placeholder="NVDA").strip().upper()
        amount = c2.number_input("Fake $ amount", min_value=1.0, value=500.0, step=50.0)
        reason = st.text_input("Why? (you'll thank yourself later)")
        add = st.form_submit_button("Add practice buy", type="primary")
    if add and ticker:
        price, bench = last_price(ticker), last_price(BENCH)
        if price is None or bench is None:
            st.error(f"Couldn't find a price for {ticker}. Check the ticker.")
        else:
            row = pd.DataFrame([{"date": str(date.today()), "ticker": ticker, "amount": amount,
                                 "entry_price": price, "bench_entry": bench, "reason": reason}])
            st.session_state.journal = pd.concat([st.session_state.journal, row], ignore_index=True)
            st.success(f"Added: ${amount:,.0f} of {ticker} at ${price:,.2f}")

    j = st.session_state.journal
    if j.empty:
        st.info("No practice trades yet. Add your first one above. Pick something you've been curious about.")
        return

    bench_now = last_price(BENCH)
    rows = []
    for _, r in j.iterrows():
        now = last_price(r["ticker"])
        if now is None or bench_now is None:
            continue
        mine = now / r["entry_price"] - 1
        mkt = bench_now / r["bench_entry"] - 1
        rows.append({"Date": r["date"], "Ticker": r["ticker"], "Amount": r["amount"],
                     "Value now": r["amount"] * (1 + mine), "Your return": mine,
                     "Market return": mkt, "Beat market?": "Yes" if mine > mkt else "No",
                     "Why": r["reason"]})
    res = pd.DataFrame(rows)
    if res.empty:
        st.warning("Couldn't load current prices right now.")
        return

    invested, value = res["Amount"].sum(), res["Value now"].sum()
    market_value = (res["Amount"] * (1 + res["Market return"])).sum()
    a, b, c = st.columns(3)
    a.metric("Your picks", f"${value:,.0f}", f"{value / invested - 1:+.1%}")
    b.metric(f"If you'd bought {BENCH} instead", f"${market_value:,.0f}", f"{market_value / invested - 1:+.1%}")
    c.metric("Picks that beat the market", f"{(res['Beat market?'] == 'Yes').mean():.0%}")
    st.dataframe(res.style.format({"Amount": "${:,.0f}", "Value now": "${:,.0f}",
                                   "Your return": "{:+.1%}", "Market return": "{:+.1%}"}),
                 width="stretch", hide_index=True)
    st.download_button("Save my practice trades", j.to_csv(index=False),
                       "practice_trades.csv", "text/csv")
    st.caption("Practice trades are only kept while this page is open. Save them, then load "
               "the file next time.")
