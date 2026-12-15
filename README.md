# Market Coach

An educational investing app with a research pipeline that measures whether its own
signals actually work. The app teaches investing basics with guardrails; the pipeline
backtests the app's stock-prediction model against simple baselines (walk-forward, no
look-ahead, after trading costs) and runs an event study of FDA approvals on drug stocks.

**For learning only. Not financial advice.**

**Stack:** Python, DuckDB (SQL window functions, ASOF joins, regression aggregates), scikit-learn,
pandas, SciPy, Streamlit, Plotly, pytest.

## The research question
Market Coach's Predictions tab gives each stock a "chance to beat the market next month."
Does that signal hold up when tested honestly?

1. **Backtest:** walk-forward evaluation against a random walk, the historical mean, always-up,
   a 200-day moving-average rule, equal-weight and SPY buy-and-hold, scored on directional accuracy,
   MAE, and the net-of-cost return and Sharpe ratio of a strategy that follows the signal.
2. **Event study:** do FDA approvals move the stocks we track, relative to SPY and the XBI biotech ETF?

<!-- RESULTS:START -->
## Results

> **Not financial advice.** This is a learning and research project. Past results, especially backtests,
> do not predict future returns.

_Generated 2026-12-15 by `python run_research.py` from Yahoo Finance (yfinance) prices
(2014-01-02 to 2026-12-15). Full-precision numbers are in `results/*.csv`._

### Key findings
- After 10 bps one-way costs, the model portfolio's Sharpe ratio was 0.71 (CAGR 20.70%). The best baseline by Sharpe was **200-day moving-average rule** at 1.16 (CAGR 18.74%). **The model did not beat the best baseline.**
- Model minus Equal-weight all, monthly rebalance: 0.34% per month on average; the 95% interval includes zero, so the difference is not statistically distinguishable from zero (p = 0.533, 119 months).
- Model minus Equal-weight buy-and-hold: 0.32% per month on average; the 95% interval includes zero, so the difference is not statistically distinguishable from zero (p = 0.576, 119 months).
- Model minus 200-day moving-average rule: 0.39% per month on average; the 95% interval includes zero, so the difference is not statistically distinguishable from zero (p = 0.555, 119 months).
- Model minus SPY buy-and-hold: 0.74% per month on average; the 95% interval includes zero, so the difference is not statistically distinguishable from zero (p = 0.187, 119 months).
- Direction of the next 21-day return: the model was right 56.33% of the time; simply predicting "up" every time was right 58.80%.
- Forecast error (MAE): model 6.409% vs random walk 6.365%; average monthly difference 0.043%: the 95% interval includes zero, so the model does not beat the random walk.
- Beat-the-market classifier: AUC 0.498 (0.500 = no skill); accuracy 49.92% vs 50.95% for always guessing the more common outcome.
- FDA approvals, days 0 to +1 vs SPY: mean abnormal return 0.10% (95% CI -0.31% to 0.51%, N = 110); the 95% interval includes zero, so the difference is not statistically distinguishable from zero.
- FDA approvals, days 0 to +1 vs XBI: mean abnormal return 0.02% (95% CI -0.41% to 0.45%, N = 110); the 95% interval includes zero, so the difference is not statistically distinguishable from zero.

### 1. Does the prediction model beat simple baselines?
Out-of-sample sample: **4,722 stock-months** (40 stocks, 119 months,
2017-01-03 to 2026-12-14).

**Forecast accuracy** (next 21 trading days; same rows for every method)

| Method | Forecasts | Directional accuracy | 95% CI (by month) | MAE (21-day return) |
|---|---|---|---|---|
| Model (gradient boosting) | 4722 | 56.33% | 53.48% to 59.19% | 6.409% |
| 200-day moving average | 4722 | 53.76% | 51.15% to 56.41% | n/a |
| Always up (buy-and-hold view) | 4722 | 58.80% | 54.96% to 62.67% | n/a |
| Historical mean | 4722 | 58.66% | 55.11% to 62.24% | 6.281% |
| Random walk (price stays the same) | 4722 | n/a | n/a | 6.365% |

**Portfolios** (monthly rebalance, 10 bps one-way cost, Sharpe uses the 13-week T-bill as the risk-free rate)

| Strategy | CAGR | Volatility | Sharpe | Max drawdown | Avg turnover / month | Months |
|---|---|---|---|---|---|---|
| 200-day moving-average rule | 18.74% | 13.54% | 1.16 | -16.14% | 38% | 119 |
| Equal-weight all, monthly rebalance | 19.19% | 14.46% | 1.12 | -18.72% | 6% | 119 |
| Equal-weight buy-and-hold | 19.20% | 16.02% | 1.03 | -18.49% | 1% | 119 |
| SPY buy-and-hold | 13.72% | 14.67% | 0.79 | -20.15% | 1% | 119 |
| Model top-5 | 20.70% | 28.87% | 0.71 | -34.04% | 126% | 119 |

![Equity curves](results/figures/equity_curves.png)

**Is the model's edge statistically real?** (paired monthly differences, model minus baseline)

| Model minus | Mean monthly diff | 95% CI | p-value | Months |
|---|---|---|---|---|
| Equal-weight all, monthly rebalance | 0.34% | -0.75% to 1.43% | 0.533 | 119 |
| Equal-weight buy-and-hold | 0.32% | -0.82% to 1.46% | 0.576 | 119 |
| 200-day moving-average rule | 0.39% | -0.91% to 1.68% | 0.555 | 119 |
| SPY buy-and-hold | 0.74% | -0.36% to 1.84% | 0.187 | 119 |

**Sharpe ratio at different trading costs**

| Cost (bps, one-way) | Equal-weight all, monthly rebalance | Model top-5 | SPY buy-and-hold |
|---|---|---|---|
| 0 | 1.13 | 0.76 | 0.79 |
| 5 | 1.13 | 0.73 | 0.79 |
| 10 | 1.12 | 0.71 | 0.79 |
| 25 | 1.12 | 0.63 | 0.79 |
| 50 | 1.10 | 0.50 | 0.79 |

### 2. Event study: FDA approvals
openFDA returned 595 original NDA/BLA approvals for these companies (all years);
121 fall inside the price history and became 120 events after
merging same-day approvals; 6 overlapping events were dropped and
110 had enough price history to estimate a market model.

| Benchmark | Window | N events | Mean CAR | 95% CI (t) | 95% CI (bootstrap) | p-value | Share positive |
|---|---|---|---|---|---|---|---|
| SPY | [-20, -2] | 110 | -0.39% | -1.37% to 0.60% | -1.38% to 0.56% | 0.435 | 52% |
| SPY | [-5, +5] | 110 | 0.60% | -0.21% to 1.40% | -0.21% to 1.37% | 0.144 | 58% |
| SPY | [-1, +1] | 110 | 0.07% | -0.40% to 0.54% | -0.40% to 0.53% | 0.776 | 55% |
| SPY | [0, +1] | 110 | 0.10% | -0.31% to 0.51% | -0.29% to 0.52% | 0.624 | 54% |
| SPY | [0, +5] | 110 | 0.38% | -0.24% to 0.99% | -0.24% to 1.00% | 0.230 | 50% |
| XBI | [-20, -2] | 110 | -0.74% | -1.77% to 0.30% | -1.76% to 0.26% | 0.161 | 50% |
| XBI | [-5, +5] | 110 | 0.49% | -0.22% to 1.20% | -0.20% to 1.19% | 0.172 | 58% |
| XBI | [-1, +1] | 110 | 0.00% | -0.47% to 0.48% | -0.45% to 0.47% | 0.985 | 53% |
| XBI | [0, +1] | 110 | 0.02% | -0.41% to 0.45% | -0.40% to 0.46% | 0.915 | 51% |
| XBI | [0, +5] | 110 | 0.48% | -0.12% to 1.09% | -0.11% to 1.09% | 0.117 | 54% |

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
- **Baselines:** random walk (no change), historical mean, always-up, a 200-day moving-average rule,
  equal-weight (monthly rebalanced and buy-and-hold) and SPY buy-and-hold.
- **Costs:** 10 bps per dollar traded (one-way), charged on turnover computed from drifted weights;
  sensitivity from 0 to 50 bps.
- **Event study:** market model estimated on days -250 to -31 (at least
  120 days) against SPY and XBI; day 0 is the first trading day on or after the FDA
  action date; t-based and bootstrap (10,000 resamples) 95% confidence intervals.
- **Tests:** `pytest` checks the portfolio math against hand calculations and checks for look-ahead, and confirms the
  pipeline finds effects planted in synthetic data and finds nothing in pure noise.

### Limitations
- **Survivorship bias:** the 40 stocks were chosen in 2026, so the list favours companies that did well. This
  flatters every stock-based strategy, the model included.
- **Small sample:** 119 out-of-sample months is short; confidence intervals are wide.
- **Overlapping stocks within a month are correlated:** accuracy intervals treat each month as one observation.
- **Data quality:** Yahoo Finance data is free but unofficial; openFDA approval dates are FDA action dates, which
  are often anticipated by the market, and big-pharma approvals are small relative to company size. CBER products
  (most vaccines) are not in drugs@FDA, so Moderna has no events, and some newer biologics (BLAs), for example
  many recent Janssen/J&J drugs, are missing from openFDA's Drugs@FDA data. See results/fda_sponsor_matches.csv.
- **Insider data lag:** the SEC publishes its insider-transaction data sets quarterly with a delay, so the most
  recent months have no insider-buying data. The model sees zero insider buys there.
- **Costs are simplified:** a flat cost per trade, no market impact, no taxes, no cost to exit at the end.
<!-- RESULTS:END -->

## Run the research pipeline
```bash
pip install -r requirements-research.txt
export SEC_USER_AGENT="Your Name you@example.com"   # the SEC requires a contact; keep it out of code
python run_research.py                              # first run downloads several hundred MB of SEC files, then caches
pytest -q                                           # correctness tests on synthetic data
```
Outputs: `results/*.csv` (full precision), `results/figures/*.png`, `results/summary.json`, and this README's Results section.

### How it's built
| Step | Where | What |
|---|---|---|
| Ingest | `research/ingest.py` | Yahoo Finance prices, SEC quarterly Form 4 bulk files, openFDA approvals → DuckDB |
| Features | `research/sql/01_panel.sql` | Trading calendar, returns, momentum, volatility, 200-day MA, insider-buy windows, forward returns (window functions, range joins, ASOF join for the risk-free rate) |
| Model | `research/backtest.py` | Gradient-boosted trees, retrained yearly on an expanding window; asserts no training label overlaps the test period |
| Baselines + scoring | `research/sql/02_forecast_eval.sql` | Every forecaster scored on identical rows: accuracy, MAE, per-month confidence intervals |
| Portfolios | `research/sql/03_portfolio.sql` | Target weights, drifted weights, turnover, costs, wealth curves, drawdowns, Sharpe, paired tests, all in SQL |
| Event study | `research/sql/04_event_study.sql` | Event-day mapping, market model via `REGR_SLOPE`/`REGR_INTERCEPT`, abnormal and cumulative abnormal returns |
| Report | `research/report.py` | Tables, charts and plain-English findings generated from the numbers |
| Tests | `tests/` | Hand-checked cost math, look-ahead checks (scrambling future prices must not change past features), planted-signal and pure-noise checks, secret-scanner checks |

## The app
```bash
pip install -r requirements.txt
streamlit run app.py
```
| Tab | What it does |
|---|---|
| Learn | 10 short lessons, a growth calculator, a quiz and a glossary |
| Before you buy | A 30-second checklist that catches emotional trades |
| Practice trades | Fake trades scored against just buying the whole market |
| Watchlist | Prices, % changes and charts |
| Skim check | A profit-taking rule for a risky "play money" account |
| News mood | Latest headlines scored positive/negative |
| Predictions | The model's chance each stock beats the market next month (run `python edge_lab.py` monthly) |
| Health catalysts | Upcoming Phase 3 trial readouts and recent FDA approvals |
| Results | What the research pipeline measured, including where the model doesn't work |

## Files
| File | What it does |
|---|---|
| app.py | The Streamlit app |
| results_page.py | The Results tab (reads `results/`) |
| learn.py, coach.py, style.py | Lessons, guardrails, look and feel |
| catalysts.py | ClinicalTrials.gov + openFDA data for the app |
| edge_lab.py | Live monthly predictions for the app |
| run_research.py, research/ | The research pipeline |
| scripts/scan_secrets.py | Scans the working tree and full git history for leaked credentials |

## Configuration and secrets
No keys are stored in this repo. Settings are read from environment variables (or Streamlit secrets
on Streamlit Cloud). See `.env.example`.
- `SEC_USER_AGENT` (required for the pipeline): your name and email, which the SEC asks for.
- `OPENFDA_API_KEY` (optional): higher openFDA rate limits.

Data: Yahoo Finance (via yfinance), SEC EDGAR insider transaction data sets, ClinicalTrials.gov, openFDA.
