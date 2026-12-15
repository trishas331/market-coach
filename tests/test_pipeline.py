"""Correctness tests on synthetic data with planted answers.  Run:  pytest -q"""

import duckdb
import numpy as np
import pandas as pd
import pytest

from research import backtest, config as C, event_study
from research.sqlutil import run_file
from tests import synthetic


def _db(**kw):
    con = duckdb.connect()
    synthetic.load(con, synthetic.make(**kw))
    return con


# ----------------------------------------------------------- portfolio math

def test_turnover_costs_and_returns_by_hand():
    """2 stocks, 3 periods, hand-computed turnover and net returns."""
    con = duckdb.connect()
    con.execute("""CREATE TABLE eval_base AS SELECT * FROM (VALUES
        ('A', 1, 0.10, 0.9, TRUE), ('B', 1, 0.00, 0.1, TRUE),
        ('A', 2, 0.00, 0.1, TRUE), ('B', 2, 0.20, 0.9, TRUE),
        ('A', 3, 0.05, 0.1, TRUE), ('B', 3, -0.10, 0.9, TRUE)
        ) t(ticker, period, fwd_ret, pred_model, above_ma)""")
    con.execute("""CREATE TABLE period_market AS SELECT * FROM (VALUES
        (1, DATE '2020-01-01', DATE '2020-02-01', 0.01, 0.0),
        (2, DATE '2020-02-01', DATE '2020-03-01', 0.01, 0.0),
        (3, DATE '2020-03-01', DATE '2020-04-01', 0.01, 0.0)
        ) t(period, signal_date, exit_date, mkt_ret, rf_ret)""")
    run_file(con, "03_portfolio.sql", k=1, ma=200, market="SPY", costs="[0, 10]", ppy=12)
    m = con.execute("""SELECT period, turnover, net FROM port_net
                       WHERE strategy = 'Model top-1' AND cost_bps = 10 ORDER BY period""").df()
    assert np.allclose(m["turnover"], [1.0, 2.0, 0.0])
    assert np.allclose(m["net"], [0.10 - 0.001, 0.20 - 0.002, -0.10])
    ew = con.execute("""SELECT turnover FROM port_net WHERE strategy LIKE 'Equal-weight all%'
                        AND cost_bps = 0 ORDER BY period""").df()["turnover"]
    # After period 1, A drifted to .5*1.1/1.05 and B to .5/1.05; rebalancing back to 50/50:
    expected_p2 = abs(0.5 - 0.5 * 1.1 / 1.05) + abs(0.5 - 0.5 / 1.05)
    assert ew.iloc[0] == pytest.approx(1.0) and ew.iloc[1] == pytest.approx(expected_p2)
    bh = con.execute("""SELECT turnover FROM port_net WHERE strategy = 'Equal-weight buy-and-hold'
                        AND cost_bps = 0 ORDER BY period""").df()["turnover"]
    assert np.allclose(bh, [1.0, 0.0, 0.0])          # buy once, never trade again
    spy = con.execute("""SELECT net FROM port_net WHERE strategy = 'SPY buy-and-hold'
                         AND cost_bps = 10 ORDER BY period""").df()["net"]
    assert np.allclose(spy, [0.01 - 0.001, 0.01, 0.01])


# ------------------------------------------------------------- look-ahead

def test_features_do_not_change_when_the_future_changes():
    data = synthetic.make(seed=1)
    con_a = duckdb.connect(); synthetic.load(con_a, data); backtest.build_panel(con_a)
    cut = pd.Timestamp("2018-06-01")
    future = data["prices"].copy()
    mask = future["date"] > cut
    future.loc[mask, "adj_close"] *= np.random.default_rng(9).uniform(0.5, 2.0, mask.sum())
    data2 = {**data, "prices": future}
    con_b = duckdb.connect(); synthetic.load(con_b, data2); backtest.build_panel(con_b)
    cols = backtest.FEATURES + ["above_ma", "pred_hist_mean"]
    q = f"SELECT ticker, period, {', '.join(cols)} FROM panel WHERE signal_date <= DATE '2018-05-25' ORDER BY 1, 2"
    a, b = con_a.execute(q).df(), con_b.execute(q).df()
    assert len(a) > 1000
    pd.testing.assert_frame_equal(a, b)


def test_historical_mean_only_uses_finished_periods():
    con = _db(seed=2)
    backtest.build_panel(con)
    p = con.execute("SELECT ticker, signal_date, exit_date, fwd_ret, pred_hist_mean FROM panel").df()
    for t in ["AAPL", "LLY"]:
        s = p[p.ticker == t].sort_values("signal_date").reset_index(drop=True)
        for i in range(5, len(s) - 1, 17):
            known = s[(s.exit_date <= s.signal_date[i])]
            assert s.pred_hist_mean[i] == pytest.approx(known.fwd_ret.mean())


def test_walk_forward_folds_never_overlap():
    con = _db(seed=3)
    backtest.build_panel(con)
    folds = backtest.walk_forward(con)
    assert len(folds) >= 4
    assert (pd.to_datetime(folds.train_last_exit) < pd.to_datetime(folds.test_first_entry)).all()


# ------------------------------------------------------------- backtest

def _run_backtest(**kw):
    con = _db(**kw)
    backtest.build_panel(con)
    backtest.walk_forward(con)
    return backtest.evaluate(con)


def test_no_edge_on_pure_noise():
    res = _run_backtest(seed=4, momentum=0.0)
    ew = res["paired"].set_index("baseline").loc["Equal-weight all, monthly rebalance"]
    assert ew.ci_low < 0 < ew.ci_high, "model 'beat' a baseline on pure noise"
    assert 0.40 < res["auc"] < 0.60


def test_planted_momentum_is_found():
    res = _run_backtest(seed=5, momentum=0.002)
    ew = res["paired"].set_index("baseline").loc["Equal-weight all, monthly rebalance"]
    assert ew.ci_low > 0, "model failed to find a strong planted signal"
    # The planted effect is about which stocks beat the others, so it shows up in
    # beat-the-market accuracy, not in raw up/down calls (those follow the whole market).
    assert res["beat_market"]["model_accuracy"] > res["beat_market"]["majority_baseline"]
    assert res["auc"] > 0.55
    # MAE on raw returns is dominated by market noise; even a strong cross-sectional
    # signal ties the random walk here. We only check it is computed.
    mae = res["mae_vs_random_walk"].set_index("method")
    assert np.isfinite(mae.loc["Model (gradient boosting)", "mean_diff"])


# ------------------------------------------------------------- event study

def test_event_study_recovers_planted_jump_and_betas():
    data = synthetic.make(seed=6, event_effect=0.03)
    con = duckdb.connect(); synthetic.load(con, data); backtest.build_panel(con)
    res = event_study.run(con)
    s = res["summary"].set_index(["subset", "benchmark", "lo", "hi"])
    row = s.loc[("All approvals", C.MARKET, 0, 1)]
    assert row.ci_low < 0.03 < row.ci_high and row.ci_low > 0
    assert row.n_events >= 100
    # Betas vs the market should match the planted ones on average.
    true = np.mean([data["betas"][t] for t in synthetic.EVENT_TICKERS])
    est = res["betas"].set_index("benchmark").loc[C.MARKET, "mean_beta"]
    assert abs(est - true) < 0.1
    # The pre-event window should show nothing.
    pre = s.loc[("All approvals", C.MARKET, -20, -2)]
    assert pre.ci_low < 0 < pre.ci_high


def test_event_study_null_effect():
    con = _db(seed=8, event_effect=0.0)
    backtest.build_panel(con)
    res = event_study.run(con)
    row = res["summary"].set_index(["subset", "benchmark", "lo", "hi"]).loc[("All approvals", C.MARKET, -1, 1)]
    assert row.ci_low < 0 < row.ci_high


# ------------------------------------------------------------- report

def test_full_report_writes_into_a_temp_folder(tmp_path, monkeypatch):
    """End-to-end on synthetic data, written to a TEMP folder (never the real results/)."""
    from research import report
    monkeypatch.setattr(C, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(C, "ROOT", tmp_path)
    (tmp_path / "README.md").write_text("# Demo\n\nIntro text.\n")
    con = _db(seed=11, momentum=0.0005, event_effect=0.01)
    backtest.build_panel(con); backtest.walk_forward(con)
    bt, ev = backtest.evaluate(con), event_study.run(con)
    summary = report.write(bt, ev, {"price_source": "SYNTHETIC", "price_start": "x", "price_end": "y"})
    readme = (tmp_path / "README.md").read_text()
    assert readme.startswith("# Demo") and "## Results" in readme and "Not financial advice" in readme
    assert (tmp_path / "results/figures/equity_curves.png").stat().st_size > 10_000
    assert (tmp_path / "results/figures/fda_caar.png").stat().st_size > 10_000
    # Running twice replaces the section instead of appending a second copy.
    report.write(bt, ev, {"price_source": "SYNTHETIC", "price_start": "x", "price_end": "y"})
    assert (tmp_path / "README.md").read_text().count("## Results") == 1
    assert len(summary["findings"]) >= 6


def test_old_approvals_are_ignored_not_piled_onto_day_one():
    data = synthetic.make(seed=12)
    old = data["fda"].iloc[:3].copy()
    old["approval_date"] = [pd.Timestamp("1999-05-01").date()] * 3
    old["application_number"] = ["NDA900001", "NDA900002", "NDA900003"]
    data["fda"] = pd.concat([data["fda"], old], ignore_index=True)
    con = duckdb.connect(); synthetic.load(con, data); backtest.build_panel(con)
    res = event_study.run(con)
    first_price_day = data["prices"]["date"].min().date()
    assert (pd.to_datetime(res["events"]["event_date"]).dt.date > first_price_day).all()
    assert res["counts"]["approvals_raw"] - res["counts"]["approvals_in_price_window"] == 3
