"""Settings for the research pipeline. No secrets live in this file.

Anything sensitive (your SEC contact email, an optional openFDA key) is read from
environment variables or Streamlit secrets via get_setting().
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"            # git-ignored: raw downloads + the DuckDB file
RAW_DIR = DATA_DIR / "raw"
DB_PATH = DATA_DIR / "market_coach.duckdb"
RESULTS_DIR = ROOT / "results"      # committed: tables + charts the app and README show
SQL_DIR = Path(__file__).resolve().parent / "sql"

# ---------------------------------------------------------------- universe
# The same 40 stocks the original Edge Lab model trained on.
UNIVERSE = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "ORCL", "IBM", "CSCO", "INTC",
    "LLY", "UNH", "JNJ", "PFE", "MRK", "ABBV", "ISRG", "SYK", "MDT", "MRNA",
    "JPM", "BAC", "V", "MA", "BRK-B", "TRV", "COST", "WMT", "ROST", "MDLZ",
    "XOM", "CVX", "CAT", "GE", "LMT", "NOC", "GD", "F", "AAL", "WM",
]
MARKET = "SPY"        # market benchmark for the backtest and event study
BIOTECH = "XBI"       # sector benchmark for the event study
RF_TICKER = "^IRX"    # 13-week T-bill yield, used as the risk-free rate

START = "2014-01-01"  # first price date (gives a year of history before 2015)

# ---------------------------------------------------------------- backtest
HORIZON = 21          # trading days per holding period (~1 month)
PERIODS_PER_YEAR = 12
TOP_K = 5             # model strategy holds the K stocks with the highest forecast
MA_DAYS = 200         # moving-average rule: hold a stock only when price > 200-day average
COST_BPS = 10         # one-way transaction cost, in basis points of value traded
COST_SENSITIVITY_BPS = [0, 5, 10, 25, 50]
MIN_TRAIN_YEARS = 2   # first test year = first data year + this

# ---------------------------------------------------------------- event study
# Which Drugs@FDA sponsor names belong to which ticker. SQL ILIKE patterns
# (% = anything), with the first date the sponsor belonged to the company (or None).
# Check results/fda_sponsor_matches.csv after a run to confirm what matched.
FDA_SPONSORS = {
    "LLY":  [("%LILLY%", None)],
    "PFE":  [("%PFIZER%", None), ("WYETH%", None)],
    "MRK":  [("MERCK SHARP%", None), ("MERCK AND CO%", None)],
    "ABBV": [("ABBVIE%", None), ("ALLERGAN%", "2020-05-08")],
    "JNJ":  [("JANSSEN%", None), ("JOHNSON AND JOHNSON%", None)],
    "MRNA": [("MODERNA%", None)],
}
EST_WINDOW = (-250, -31)   # estimation window for the market model, in trading days
EST_MIN_OBS = 120
EVENT_SPAN = 20            # abnormal returns are kept for days -20..+20
CAR_WINDOWS = [(-1, 1), (0, 1), (0, 5), (-5, 5), (-20, -2)]
OVERLAP_DAYS = 10          # drop a ticker's events that start within 10 trading days of its previous event
BOOTSTRAP_REPS = 10_000
SEED = 7


def get_setting(name, default=None):
    """Read a setting from the environment first, then Streamlit secrets."""
    value = os.environ.get(name)
    if value:
        return value
    try:
        import streamlit as st
        return st.secrets.get(name, default)
    except Exception:
        return default
