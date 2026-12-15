-- =====================================================================
-- 03_portfolio.sql: turn forecasts into portfolios, charge trading costs,
--                   and compute performance, all in SQL
-- Inputs : eval_base, period_market
-- Params : $k (stocks the model holds), $market, $costs (list of bps), $ppy
-- =====================================================================

-- Target weights at each signal date, per strategy. Leftover weight sits in CASH.
CREATE OR REPLACE TABLE weights AS
WITH ranked AS (
    SELECT *, ROW_NUMBER() OVER (PARTITION BY period ORDER BY pred_model DESC, ticker) AS rk
    FROM eval_base
),
first_period AS (SELECT MIN(period) AS p0 FROM eval_base),
bh_growth AS (
    -- Buy-and-hold: equal dollars in every stock at the start, then never rebalance.
    -- Weight now = starting weight x growth so far, renormalised.
    SELECT e.ticker, e.period,
           EXP(COALESCE(SUM(LN(1 + e.fwd_ret)) OVER (PARTITION BY e.ticker ORDER BY e.period
               ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), 0)) AS growth
    FROM eval_base e
    WHERE e.ticker IN (SELECT ticker FROM eval_base, first_period WHERE period = p0)
),
stock_weights AS (
    SELECT 'Model top-$k' AS strategy, period, ticker,
           1.0 / COUNT(*) OVER (PARTITION BY period) AS w
    FROM ranked WHERE rk <= $k
    UNION ALL
    SELECT 'Equal-weight all, monthly rebalance', period, ticker,
           1.0 / COUNT(*) OVER (PARTITION BY period)
    FROM eval_base
    UNION ALL
    SELECT '$ma-day moving-average rule', period, ticker,
           1.0 / COUNT(*) OVER (PARTITION BY period)
    FROM eval_base WHERE above_ma
    UNION ALL
    SELECT 'Equal-weight buy-and-hold', period, ticker,
           growth / SUM(growth) OVER (PARTITION BY period)
    FROM bh_growth
    UNION ALL
    SELECT '$market buy-and-hold', period, '$market', 1.0
    FROM (SELECT DISTINCT period FROM eval_base)
),
strategy_periods AS (
    SELECT s.strategy, p.period
    FROM (SELECT DISTINCT strategy FROM stock_weights) s
    CROSS JOIN (SELECT DISTINCT period FROM eval_base) p
)
SELECT * FROM stock_weights
UNION ALL
SELECT sp.strategy, sp.period, 'CASH', 1.0 - COALESCE(SUM(sw.w), 0)
FROM strategy_periods sp
LEFT JOIN stock_weights sw USING (strategy, period)
GROUP BY sp.strategy, sp.period
HAVING 1.0 - COALESCE(SUM(sw.w), 0) > 1e-12;

-- What each asset returned over each holding period.
CREATE OR REPLACE TABLE asset_returns AS
SELECT ticker, period, fwd_ret AS r FROM eval_base
UNION ALL
SELECT '$market', period, mkt_ret FROM period_market WHERE mkt_ret IS NOT NULL
UNION ALL
SELECT 'CASH', period, rf_ret FROM period_market;

-- Gross portfolio return per period.
CREATE OR REPLACE TABLE port_gross AS
SELECT w.strategy, w.period, SUM(w.w * a.r) AS gross
FROM weights w
JOIN asset_returns a USING (ticker, period)
GROUP BY w.strategy, w.period;

-- Weights at the END of each period after prices move ("drift").
CREATE OR REPLACE TABLE drifted AS
SELECT w.strategy, w.period, w.ticker, w.w * (1 + a.r) / (1 + g.gross) AS w_end
FROM weights w
JOIN asset_returns a USING (ticker, period)
JOIN port_gross g USING (strategy, period);

-- Turnover = value of stock trades needed to go from last period's drifted weights
-- to this period's targets. The first period buys in from all cash (turnover = 1).
CREATE OR REPLACE TABLE turnover AS
WITH target AS (
    SELECT strategy, period, ticker, w FROM weights WHERE ticker <> 'CASH'
),
before AS (
    SELECT strategy, period + 1 AS period, ticker, w_end FROM drifted WHERE ticker <> 'CASH'
),
keys AS (
    SELECT strategy, period, ticker FROM target
    UNION
    SELECT b.strategy, b.period, b.ticker
    FROM before b
    JOIN (SELECT DISTINCT strategy, period FROM weights) sp USING (strategy, period)
)
SELECT sp.strategy, sp.period,
       COALESCE(SUM(ABS(COALESCE(t.w, 0) - COALESCE(b.w_end, 0))), 0) AS turnover
FROM (SELECT DISTINCT strategy, period FROM weights) sp
LEFT JOIN keys k USING (strategy, period)
LEFT JOIN target t USING (strategy, period, ticker)
LEFT JOIN before b USING (strategy, period, ticker)
GROUP BY sp.strategy, sp.period;

-- Net returns at each cost level: cost = turnover x one-way cost.
CREATE OR REPLACE TABLE port_net AS
SELECT g.strategy, g.period, c.cost_bps, m.signal_date, m.exit_date,
       g.gross, t.turnover,
       g.gross - t.turnover * c.cost_bps / 10000.0 AS net,
       m.rf_ret, m.mkt_ret
FROM port_gross g
JOIN turnover t USING (strategy, period)
JOIN period_market m USING (period)
CROSS JOIN (SELECT UNNEST($costs) AS cost_bps) c;

-- Wealth path and drawdown.
CREATE OR REPLACE TABLE equity_curves AS
SELECT *,
       wealth / GREATEST(1.0, MAX(wealth) OVER (PARTITION BY strategy, cost_bps ORDER BY period
                                                ROWS UNBOUNDED PRECEDING)) - 1 AS drawdown
FROM (
    SELECT strategy, cost_bps, period, signal_date, exit_date, net, rf_ret, mkt_ret, turnover,
           EXP(SUM(LN(1 + net)) OVER (PARTITION BY strategy, cost_bps ORDER BY period)) AS wealth
    FROM port_net
);

-- Headline performance table.
CREATE OR REPLACE TABLE strategy_metrics AS
SELECT strategy, cost_bps,
       COUNT(*) AS n_periods,
       MIN(signal_date) AS first_signal, MAX(exit_date) AS last_exit,
       POWER(EXP(SUM(LN(1 + net))), $ppy * 1.0 / COUNT(*)) - 1 AS cagr,
       STDDEV_SAMP(net) * SQRT($ppy) AS ann_vol,
       AVG(net - rf_ret) / NULLIF(STDDEV_SAMP(net - rf_ret), 0) * SQRT($ppy) AS sharpe,
       MIN(drawdown) AS max_drawdown,
       AVG(turnover) AS avg_turnover,
       AVG(CASE WHEN net > mkt_ret THEN 1.0 ELSE 0.0 END) AS share_periods_beat_market,
       EXP(SUM(LN(1 + net))) AS growth_of_1
FROM equity_curves
GROUP BY strategy, cost_bps;

-- Paired comparison: model minus each baseline, period by period (main cost level).
CREATE OR REPLACE TABLE paired_vs_model AS
SELECT b.strategy AS baseline, a.cost_bps,
       COUNT(*) AS n_periods,
       AVG(a.net - b.net) AS mean_diff,
       STDDEV_SAMP(a.net - b.net) AS sd_diff
FROM port_net a
JOIN port_net b USING (period, cost_bps)
WHERE a.strategy = 'Model top-$k' AND b.strategy <> a.strategy
GROUP BY b.strategy, a.cost_bps;
