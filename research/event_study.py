"""FDA-approval event study. The heavy lifting is in research/sql/04_event_study.sql."""

import numpy as np
import pandas as pd

from . import config as C
from .backtest import t_interval
from .sqlutil import run_file


def run(con):
    windows = pd.DataFrame(C.CAR_WINDOWS, columns=["lo", "hi"])
    con.register("win_df", windows)
    con.execute("CREATE OR REPLACE TABLE car_windows AS SELECT * FROM win_df")
    run_file(con, "04_event_study.sql", market=C.MARKET, biotech=C.BIOTECH,
             est_lo=C.EST_WINDOW[0], est_hi=C.EST_WINDOW[1], est_min=C.EST_MIN_OBS,
             span=C.EVENT_SPAN, overlap=C.OVERLAP_DAYS)

    summary = con.execute("SELECT * FROM event_car_summary ORDER BY subset, benchmark, lo, hi").df()
    cars = con.execute("SELECT * FROM event_car").df()
    rng = np.random.default_rng(C.SEED)
    rows = []
    for _, r in summary.iterrows():
        a, b, t, p = t_interval(r["mean_car"], r["sd_car"], r["n_events"])
        sub = cars[(cars["benchmark"] == r["benchmark"]) & (cars["lo"] == r["lo"]) & (cars["hi"] == r["hi"])]
        if r["subset"] != "All approvals":
            sub = sub[sub["any_new_molecular_entity"]]
        vals = sub["car"].to_numpy()
        if len(vals) >= 5:
            boots = rng.choice(vals, size=(C.BOOTSTRAP_REPS, len(vals)), replace=True).mean(axis=1)
            blo, bhi = np.percentile(boots, [2.5, 97.5])
        else:
            blo = bhi = np.nan
        rows.append({**r.to_dict(), "ci_low": a, "ci_high": b, "t_stat": t, "p_value": p,
                     "boot_ci_low": blo, "boot_ci_high": bhi})
    summary = pd.DataFrame(rows)

    path = con.execute("SELECT * FROM event_caar_path ORDER BY benchmark, rel_day").df()
    lo, hi = [], []
    for _, r in path.iterrows():
        a, b, _, _ = t_interval(r["caar"], r["sd"], r["n_events"])
        lo.append(a); hi.append(b)
    path["ci_low"], path["ci_high"] = lo, hi

    counts = con.execute("""
        SELECT (SELECT COUNT(*) FROM fda_approvals) AS approvals_raw,
               (SELECT COUNT(*) FROM fda_approvals
                 WHERE approval_date >  (SELECT MIN(date) FROM calendar)
                   AND approval_date <= (SELECT MAX(date) FROM calendar)) AS approvals_in_price_window,
               (SELECT COUNT(*) FROM fda_events_all) AS events_after_merging_same_day,
               (SELECT COUNT(*) FROM fda_events_all WHERE overlaps_previous) AS dropped_overlapping,
               (SELECT COUNT(*) FROM fda_events) AS events_clean,
               (SELECT COUNT(DISTINCT event_id) FROM event_car) AS events_with_enough_history,
               (SELECT MIN(event_date) FROM fda_events) AS first_event,
               (SELECT MAX(event_date) FROM fda_events) AS last_event
    """).df().iloc[0].to_dict()
    by_ticker = con.execute("""
        SELECT e.ticker, COUNT(*) AS events,
               COUNT(DISTINCT c.event_id) AS events_used
        FROM fda_events e LEFT JOIN (SELECT DISTINCT event_id FROM event_car) c USING (event_id)
        GROUP BY e.ticker ORDER BY events DESC""").df()
    events = con.execute("""SELECT event_id, ticker, approval_date, event_date, n_approvals, drugs,
                                   any_new_molecular_entity FROM fda_events ORDER BY event_date""").df()
    betas = con.execute("""SELECT benchmark, COUNT(*) AS n, AVG(beta) AS mean_beta,
                                  MEDIAN(beta) AS median_beta, AVG(r2) AS mean_r2
                           FROM event_params WHERE n_est >= ? GROUP BY benchmark""",
                        [C.EST_MIN_OBS]).df()
    matches = con.execute("SELECT * FROM fda_sponsor_matches").df()
    in_window = con.execute("""
        SELECT ticker, COUNT(*) AS approvals_in_price_window
        FROM fda_approvals
        WHERE approval_date > (SELECT MIN(date) FROM calendar) AND approval_date <= (SELECT MAX(date) FROM calendar)
        GROUP BY ticker ORDER BY ticker""").df()
    return {"summary": summary, "path": path, "counts": counts, "sponsor_matches": matches,
            "approvals_by_ticker": in_window,
            "by_ticker": by_ticker, "events": events, "betas": betas}
