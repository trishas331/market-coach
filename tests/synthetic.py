"""Synthetic market data with KNOWN properties, used only by the tests.

Nothing here is real. It exists so the pipeline can be checked against answers
we planted ourselves (a momentum effect, an FDA-day jump, known betas).
"""

import numpy as np
import pandas as pd

from research import config as C

EVENT_TICKERS = list(C.FDA_SPONSORS)


def make(seed=0, momentum=0.0, event_effect=0.0, years=8, events_per_ticker=25):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2014-01-02", periods=252 * years)
    n = len(dates)

    mkt = rng.normal(0.0004, 0.010, n)
    xbi = 0.8 * mkt + rng.normal(0.0002, 0.012, n)
    rets = {C.MARKET: mkt, C.BIOTECH: xbi}
    betas = {}
    for t in C.UNIVERSE:
        beta = rng.uniform(0.7, 1.3)
        betas[t] = beta
        # Persistent drift that changes every ~6 months: past returns predict future ones.
        regimes = np.repeat(rng.normal(0, momentum, n // 126 + 1), 126)[:n]
        rets[t] = beta * mkt + regimes + rng.normal(0, 0.015, n)

    # FDA approval dates (some on weekends, to test the "next trading day" mapping).
    fda_rows, day0 = [], {}
    all_days = pd.date_range("2015-03-01", dates[-60], freq="D")
    for t in EVENT_TICKERS:
        picks = sorted(rng.choice(all_days, events_per_ticker, replace=False))
        for d in picks:
            d = pd.Timestamp(d)
            td = int(dates.searchsorted(d))       # first trading day on/after d
            day0.setdefault(t, []).append(td)
            fda_rows.append({"ticker": t, "sponsor_name": "SYNTHETIC", "application_number": f"NDA{len(fda_rows):06d}",
                             "brand_names": f"DRUG{len(fda_rows)}", "approval_date": d.date(),
                             "submission_class": "Type 1 - New Molecular Entity" if len(fda_rows) % 2 else "Type 3",
                             "is_nme": bool(len(fda_rows) % 2)})
    for t, tds in day0.items():
        for td in sorted(set(tds)):
            rets[t][td] += event_effect

    frames = []
    for t, r in rets.items():
        frames.append(pd.DataFrame({"ticker": t, "date": dates, "adj_close": 100 * np.cumprod(1 + r)}))
    prices = pd.concat(frames, ignore_index=True)
    rf = pd.DataFrame({"date": dates, "rf_annual_pct": 2.0})
    ciks = pd.DataFrame({"ticker": C.UNIVERSE, "cik": range(1, len(C.UNIVERSE) + 1)})
    fda = pd.DataFrame(fda_rows)

    ins_rows = []
    for t in C.UNIVERSE:
        for d in rng.choice(dates[30:], 6, replace=False):
            ins_rows.append({"ticker": t, "filing_date": pd.Timestamp(d).date(),
                             "trans_date": (pd.Timestamp(d) - pd.Timedelta(days=2)).date(),
                             "owner": f"OWNER {rng.integers(3)}", "trans_code": "P",
                             "shares": 1000.0, "price": 50.0})
    insider = pd.DataFrame(ins_rows)
    return {"prices": prices, "rf": rf, "ciks": ciks, "fda": fda, "insider": insider, "betas": betas}


def load(con, data):
    from research.ingest import load_frames
    load_frames(con, data["prices"], data["rf"], data["ciks"], data["fda"], insider_df=data["insider"])
