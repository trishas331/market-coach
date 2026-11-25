# Market Coach

An educational investing app: learn the basics, check trades before you make them,
practice with fake money, and explore real market data with guardrails.

**For learning only. Not financial advice.**

## Tabs
- **Learn**: 10 short lessons, a growth calculator, a quiz and a glossary
- **Before you buy**: a 30-second checklist that catches emotional trades
- **Practice trades**: fake trades scored against just buying the whole market (VTI)
- **Watchlist**: prices, % changes and charts
- **Skim check**: a profit-taking rule for a risky "play money" account
- **News mood**: latest headlines scored positive/negative
- **Predictions**: a model's chance each stock beats the market next month, with an honest skill score
- **Health catalysts**: upcoming Phase 3 trial results and recent FDA approvals

The sentence at the top tells you how the market is doing today and how to think about it. When the market is 10%+ below its high, it switches to a calm "stick to your plan" message.

## Run it
```
pip install -r requirements.txt
python edge_lab.py      # optional, about once a month: trains the prediction model
streamlit run app.py
```

## Files
| File | What it does |
|---|---|
| app.py | The app |
| learn.py | Lessons, calculator, quiz |
| coach.py | Before You Buy, Practice Trades, crash banner |
| catalysts.py | ClinicalTrials.gov + openFDA data |
| style.py | Colors, fonts, chart style and the top-of-page market sentence |
| .streamlit/config.toml | Theme settings (keep this folder next to app.py) |
| edge_lab.py | SEC insider scanner, prediction model, backtest |

Data: Yahoo Finance (via yfinance), SEC EDGAR, ClinicalTrials.gov, openFDA.
