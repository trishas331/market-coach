"""Learn tab: short lessons, a growth calculator, and a quiz."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import style

LESSONS = [
    ("Start here: how to use this app", """
This app helps you **learn investing with real data and guardrails**. It doesn't tell you what to buy.

Suggested order:
1. Read the lessons below and try the **growth calculator**.
2. Use **Before you buy** any time you're tempted to buy something.
3. Make fake trades in **Practice trades** for a few months before using real money.
4. Explore **Watchlist**, **News mood**, **Predictions** and **Health catalysts** to learn how markets react to information.

Nothing here is financial advice. It's a learning tool.
"""),
    ("1. The boring way is the main way", """
**Index funds** (like a total stock market fund) own a tiny piece of thousands of companies. You don't have to pick winners because you own all of them.

- Most professional stock pickers fail to beat index funds over long periods.
- Fees matter. A good index fund costs about 0.03% a year. Some funds charge 1% or more, which can eat a third of your growth over decades.
- **Time in the market beats timing the market.** Investing money as soon as you have it has historically beaten waiting for a "better" moment about two-thirds of the time.

Most of your money should go here. Picking stocks is for a small "play money" slice.
"""),
    ("2. Compounding: why starting early matters", """
Your returns earn returns. At a 7% average yearly return, money roughly **doubles every 10 years**.

- $10,000 invested at 23 could be worth about $150,000 at 63, without adding another dollar.
- The same $10,000 invested at 43 grows to about $40,000 by 63.

Try the **growth calculator** below with your own numbers.
"""),
    ("3. Which account? (US)", """
- **Workplace plan (401k / TSP):** always contribute enough to get the full employer match. It's free money.
- **Roth IRA:** you pay tax now and growth comes out **tax-free** in retirement. Great when you're young. Check irs.gov for this year's limit.
- **Regular brokerage account:** no limits and no tax breaks. You pay tax on gains when you sell.
- **HSA** (if you have a high-deductible health plan): the only account where money goes in, grows and comes out (for medical costs) with no tax at all.

A common order: get the match → max the Roth IRA → max the workplace plan → regular brokerage.
"""),
    ("4. Risk: crashes are normal", """
- The stock market has a 10%+ drop roughly every year or two, and a 20%+ drop every several years.
- Bitcoin has fallen **50% or more several times**.
- **Selling during a crash locks in the loss.** Most regular investors lose money by panic-selling at the bottom and buying back after prices recover.

Rule of thumb: only put money in stocks that you won't need for 5+ years, and only put money in crypto that you'd be okay losing.
"""),
    ("5. The skim rule (for play money)", """
A simple system for a risky "play" account:
1. Put in a fixed amount once. That's your **base**.
2. Only take profits when the account is **20%+ above base**. Sell just the extra.
3. **Never sell below base, and never top it up after a loss.** If it crashes, you wait.
4. Set aside part of every skim for taxes.

The **Skim check** tab does the math for you.
"""),
    ("6. Reading the signals (and their limits)", """
- **Momentum:** stocks that have gone up recently tend to keep going up for a while, until they don't.
- **News mood:** this app scores headlines from −1 (negative) to +1 (positive). By the time you read a headline, the price has usually already moved, so treat mood as context, not a signal to trade.
- **Insider buying:** when a company's executives buy shares with their own money, that has historically been a meaningful sign, especially when several of them buy at once. Insider *selling* tells you much less, because people sell for many reasons, like taxes or buying a house.
"""),
    ("7. How the prediction model works (and why to doubt it)", """
The model estimates the **chance a stock beats the overall market next month**. It does not predict prices.

How it's kept honest:
- **Walk-forward testing:** it only learns from the past and is graded on the future, the same way it would work in real life.
- **AUC score:** 0.50 means coin-flip skill. In finance, 0.53+ is interesting and anything above 0.60 is suspicious.
- **The app shows a warning** when the model has no real skill.

Traps to know about:
- **Overfitting:** tweaking a model until it fits the past perfectly usually makes it fail on new data.
- **Survivorship bias:** testing only on companies that exist today ignores the ones that failed, which makes results look better than reality.
- **Costs and taxes** reduce every backtest result.
"""),
    ("8. Healthcare catalysts", """
Drug companies often move sharply on **Phase 3 trial results** and **FDA decisions**, sometimes 30%+ in either direction.

- **Phase 1:** is it safe? **Phase 2:** does it seem to work? **Phase 3:** large trial to prove it works. Results here move stocks the most.
- Completion dates on ClinicalTrials.gov are often estimates and frequently slip.
- Knowing *when* news is coming doesn't tell you *whether* it'll be good. Practice calling trial outcomes in **Practice trades** before betting real money.
"""),
    ("9. The 7 most common mistakes", """
1. Buying something *because* it went up today.
2. Panic-selling during a crash.
3. Putting too much money into one stock or one coin.
4. Trading too often (taxes and mistakes add up).
5. Using borrowed money (margin) or options before you understand them.
6. Following hype from social media without checking anything.
7. Leaving cash uninvested in a retirement account.
"""),
]

GLOSSARY = {
    "ETF": "A fund that trades like a stock. Many track an index.",
    "Index fund": "A fund that owns everything in a market index, like the S&P 500.",
    "Expense ratio": "A fund's yearly fee as a % of your money.",
    "Drawdown": "How far something has fallen from its peak.",
    "Dividend": "Cash a company pays shareholders, often reinvested automatically.",
    "Capital gain": "Profit when you sell for more than you paid. Taxed if held outside retirement accounts.",
    "Short-term gain": "A gain on something held under a year, taxed like regular income in the US.",
    "Wash sale": "Rebuying the same investment within 30 days of selling at a loss, which cancels the tax loss.",
    "Margin": "Borrowing from your broker to invest. Losses can exceed what you put in.",
    "PDUFA date": "The FDA's target date to decide on a drug.",
    "AUC": "A model score: 0.5 = random guessing, 1.0 = perfect.",
    "Backtest": "Testing a strategy on historical data.",
}

QUIZ = [
    ("A stock jumped 15% today on great news. What's the smartest move?",
     ["Buy now before it goes higher", "Read why it moved and decide later with a plan",
      "Sell everything else and buy it"], 1,
     "By the time news is public, the price has usually already reacted. Decide with a plan, not a feeling."),
    ("Your play account drops 40% in a crypto crash. Following the skim rule, you:",
     ["Sell to stop the bleeding", "Add more from your paycheck to average down",
      "Leave it alone and wait"], 2,
     "Never sell below base and never top it up from your paycheck. Wait."),
    ("A prediction model has an AUC of 0.50 on unseen data. That means:",
     ["It's 50% accurate, which is pretty good", "It has no real skill, like a coin flip",
      "It's broken and should be deleted"], 1,
     "0.50 is coin-flip level. It isn't broken, it just hasn't found an edge."),
    ("What's usually the first place your money should go?",
     ["Enough in your workplace plan to get the full match", "Individual stocks", "Crypto"], 0,
     "An employer match is an instant return, which is hard to beat."),
    ("Why is insider *buying* more meaningful than insider *selling*?",
     ["It isn't, both mean the same thing",
      "Insiders sell for many personal reasons, but they buy mainly because they expect the stock to rise",
      "Selling is illegal"], 1,
     "People sell for taxes, houses, diversification and more. Buying with your own money is a clearer signal."),
]


def growth_calculator():
    st.subheader("Growth calculator")
    st.write("See how regular investing adds up. Change the numbers to match your life.")
    c1, c2, c3, c4 = st.columns(4)
    start = c1.number_input("Starting amount ($)", 0, 10_000_000, 1000, step=500)
    monthly = c2.number_input("Added each month ($)", 0, 100_000, 300, step=50)
    rate = c3.slider("Yearly return (%)", 0.0, 12.0, 7.0, 0.5,
                     help="~7% is a common long-run assumption for stocks. Not guaranteed.")
    years = c4.slider("Years", 1, 50, 30)

    m = rate / 100 / 12
    bal, contrib, rows = float(start), float(start), []
    for month in range(years * 12 + 1):
        if month % 12 == 0:
            rows.append({"Year": month // 12, "You put in": contrib, "Total value": bal})
        bal = bal * (1 + m) + monthly
        contrib += monthly
    df = pd.DataFrame(rows)
    final = df.iloc[-1]
    a, b, c = st.columns(3)
    a.metric("Final value", f"${final['Total value']:,.0f}")
    b.metric("You put in", f"${final['You put in']:,.0f}")
    c.metric("Growth from compounding", f"${final['Total value'] - final['You put in']:,.0f}")
    fig = go.Figure()
    fig.add_scatter(x=df["Year"], y=df["Total value"], name="Total value", fill="tozeroy",
                    line=dict(color=style.BLUE, width=2), fillcolor="rgba(37,99,166,0.12)",
                    hovertemplate="$%{y:,.0f}")
    fig.add_scatter(x=df["Year"], y=df["You put in"], name="You put in", fill="tozeroy",
                    line=dict(color=style.OCHRE, width=2), fillcolor="rgba(184,116,42,0.14)",
                    hovertemplate="$%{y:,.0f}")
    fig.update_layout(xaxis_title="Years from now", yaxis_title="Value ($)",
                      yaxis_tickprefix="$", yaxis_tickformat=",.0f")
    st.plotly_chart(fig, width="stretch", theme=None)
    style.note("The gap between the two lines is money your money made. It grows faster "
               "every year, which is why starting early matters more than starting big.")


def quiz():
    st.subheader("Quick quiz")
    score = 0
    answered = 0
    for i, (q, options, correct, why) in enumerate(QUIZ):
        pick = st.radio(f"**{i + 1}. {q}**", options, index=None, key=f"quiz_{i}")
        if pick is not None:
            answered += 1
            if options.index(pick) == correct:
                score += 1
                st.success(f"Right! {why}")
            else:
                st.error(f"Not quite. {why}")
    if answered == len(QUIZ):
        st.info(f"You got **{score}/{len(QUIZ)}**." +
                (" Nice work." if score == len(QUIZ) else " Re-read the lessons above and try again."))


def render():
    st.header("Learn the basics in ten minutes")
    st.write("Short lessons on investing and how this app works. Start with the first one.")
    for title, body in LESSONS:
        with st.expander(title, expanded=(title == LESSONS[0][0])):
            st.markdown(body)
    st.divider()
    growth_calculator()
    st.divider()
    quiz()
    st.divider()
    with st.expander("Glossary"):
        for term, meaning in GLOSSARY.items():
            st.markdown(f"**{term}:** {meaning}")
