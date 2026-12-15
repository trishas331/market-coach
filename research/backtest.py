"""Walk-forward forecasting + portfolio backtest.

Feature engineering, baselines, portfolio accounting and metrics run in SQL
(research/sql/01-03). Python only fits the models, because that needs scikit-learn.
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

from . import config as C
from .sqlutil import run_file

FEATURES = ["ret_1m", "ret_3m", "ret_6m", "vol_1m", "from_high",
            "ins_count_30d", "ins_people_30d", "ins_count_90d", "ins_people_90d", "ins_value_90d"]

# Fixed in advance and never tuned on test data.
MODEL_PARAMS = dict(max_depth=3, learning_rate=0.05, max_iter=200, random_state=0)


def build_panel(con):
    run_file(con, "01_panel.sql", market=C.MARKET, h=C.HORIZON, h1=C.HORIZON + 1,
             ma=C.MA_DAYS, ma_m1=C.MA_DAYS - 1)


def walk_forward(con):
    """Expanding-window walk-forward, retrained once per calendar year.

    For each test year, the model trains only on rows whose holding period ENDED
    before the first trade of that year, so no training label overlaps the test period.
    """
    panel = con.execute("SELECT * FROM panel ORDER BY period, ticker").df()
    for col in ("signal_date", "entry_date", "exit_date"):
        panel[col] = pd.to_datetime(panel[col])
    labeled = panel.dropna(subset=["fwd_ret", "mkt_fwd_ret"])
    years = sorted(labeled["signal_date"].dt.year.unique())
    first_test_year = years[0] + C.MIN_TRAIN_YEARS

    preds, folds = [], []
    for year in [y for y in years if y >= first_test_year]:
        test = labeled[labeled["signal_date"].dt.year == year]
        first_entry = test["entry_date"].min()
        train = labeled[labeled["exit_date"] < first_entry]
        if len(train) < 200 or test.empty:
            continue
        reg = HistGradientBoostingRegressor(**MODEL_PARAMS).fit(train[FEATURES], train["fwd_ret"])
        clf = HistGradientBoostingClassifier(**MODEL_PARAMS).fit(
            train[FEATURES], (train["fwd_ret"] > train["mkt_fwd_ret"]).astype(int))
        out = test[["ticker", "period"]].copy()
        out["fold"] = year
        out["pred_model"] = reg.predict(test[FEATURES])
        out["prob_model"] = clf.predict_proba(test[FEATURES])[:, 1]
        preds.append(out)
        folds.append({
            "test_year": year, "train_rows": len(train), "test_rows": len(test),
            "train_first_signal": train["signal_date"].min().date(),
            "train_last_exit": train["exit_date"].max().date(),
            "test_first_entry": first_entry.date(),
            "test_last_exit": test["exit_date"].max().date(),
        })

    folds = pd.DataFrame(folds)
    # Hard guarantee: every training label is known before the test period starts.
    assert (pd.to_datetime(folds["train_last_exit"]) < pd.to_datetime(folds["test_first_entry"])).all(), \
        "look-ahead: a training label overlaps its test period"
    pred_df = pd.concat(preds, ignore_index=True)
    con.register("pred_df", pred_df)
    con.execute("CREATE OR REPLACE TABLE predictions AS SELECT * FROM pred_df")
    con.register("folds_df", folds)
    con.execute("CREATE OR REPLACE TABLE wf_folds AS SELECT * FROM folds_df")
    return folds


def t_interval(mean, sd, n, level=0.95):
    if n is None or n < 2 or sd is None or np.isnan(sd):
        return (np.nan, np.nan, np.nan, np.nan)
    se = sd / np.sqrt(n)
    tcrit = stats.t.ppf(0.5 + level / 2, n - 1)
    t_stat = mean / se if se > 0 else np.nan
    p = 2 * stats.t.sf(abs(t_stat), n - 1) if se > 0 else np.nan
    return (mean - tcrit * se, mean + tcrit * se, t_stat, p)


def evaluate(con):
    """Score forecasts and portfolios. Returns a dict of DataFrames."""
    run_file(con, "02_forecast_eval.sql", ma=C.MA_DAYS)
    run_file(con, "03_portfolio.sql", k=C.TOP_K, ma=C.MA_DAYS, market=C.MARKET,
             costs=str(C.COST_SENSITIVITY_BPS), ppy=C.PERIODS_PER_YEAR)

    # --- forecast accuracy (pooled numbers from SQL, CIs over periods)
    fm = con.execute("""
        SELECT f.*, s.n_periods, s.mean_acc, s.sd_acc
        FROM forecast_metrics f JOIN forecast_period_stats s USING (method)
        ORDER BY CASE WHEN f.method LIKE 'Model%' THEN 0 ELSE 1 END, f.method""").df()
    lo, hi = [], []
    for _, r in fm.iterrows():
        a, b, _, _ = t_interval(r["mean_acc"], r["sd_acc"], r["n_periods"])
        lo.append(a); hi.append(b)
    fm["acc_ci_low"], fm["acc_ci_high"] = lo, hi

    mae = con.execute("SELECT * FROM mae_vs_random_walk").df()
    rows = []
    for _, r in mae.iterrows():
        a, b, t, p = t_interval(r["mean_diff"], r["sd_diff"], r["n_periods"])
        rows.append({**r.to_dict(), "ci_low": a, "ci_high": b, "t_stat": t, "p_value": p})
    mae = pd.DataFrame(rows)

    # --- classifier skill (beat-the-market probability), out of sample
    cls = con.execute("SELECT prob_model, (fwd_ret > mkt_fwd_ret)::INT AS beat FROM eval_base").df()
    auc = float(roc_auc_score(cls["beat"], cls["prob_model"])) if cls["beat"].nunique() == 2 else np.nan
    # Same question, as a yes/no call: does the stock beat the market next period?
    beat = con.execute("""
        SELECT COUNT(*) AS n,
               AVG(((prob_model > 0.5) = (fwd_ret > mkt_fwd_ret))::INT) AS model_accuracy,
               GREATEST(AVG((fwd_ret > mkt_fwd_ret)::INT), 1 - AVG((fwd_ret > mkt_fwd_ret)::INT)) AS majority_baseline,
               AVG((above_ma = (fwd_ret > mkt_fwd_ret))::INT) AS ma_rule_accuracy
        FROM eval_base""").df().iloc[0].to_dict()
    beat["auc"] = auc

    # --- portfolios
    sm = con.execute("SELECT * FROM strategy_metrics ORDER BY cost_bps, sharpe DESC").df()
    paired = con.execute(f"SELECT * FROM paired_vs_model WHERE cost_bps = {C.COST_BPS}").df()
    prow = []
    for _, r in paired.iterrows():
        a, b, t, p = t_interval(r["mean_diff"], r["sd_diff"], r["n_periods"])
        prow.append({**r.to_dict(), "ci_low": a, "ci_high": b, "t_stat": t, "p_value": p})
    paired = pd.DataFrame(prow)

    curves = con.execute(f"""SELECT strategy, period, signal_date, exit_date, wealth, drawdown
                             FROM equity_curves WHERE cost_bps = {C.COST_BPS}
                             ORDER BY strategy, period""").df()
    folds = con.execute("SELECT * FROM wf_folds ORDER BY test_year").df()
    sample = con.execute("""SELECT COUNT(*) AS n_rows, COUNT(DISTINCT ticker) AS n_stocks,
                                   COUNT(DISTINCT period) AS n_periods,
                                   MIN(signal_date) AS first_signal, MAX(exit_date) AS last_exit,
                                   AVG((fwd_ret > 0)::INT) AS share_up
                            FROM eval_base""").df().iloc[0].to_dict()
    insider = con.execute("""SELECT COUNT(*) AS n_purchases, MIN(filing_date) AS first_filing,
                                    MAX(filing_date) AS last_filing
                             FROM insider_tx WHERE trans_code = 'P'""").df().iloc[0].to_dict()
    return {"forecast_metrics": fm, "mae_vs_random_walk": mae, "auc": auc, "beat_market": beat,
            "strategy_metrics": sm, "paired": paired, "curves": curves,
            "folds": folds, "sample": sample, "insider": insider}
