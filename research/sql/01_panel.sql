-- =====================================================================
-- 01_panel.sql: trading calendar, daily returns, features, forward returns
-- Inputs : prices(ticker, date, adj_close), rf(date, rf_annual_pct),
--          insider_tx(...), universe(ticker, role)
-- Params : $market, $h (holding days), $h1 (= h + 1), $ma, $ma_m1
-- Rule   : every feature for a signal date uses data at or before that
--          date's close. Trades happen at the NEXT day's close.
-- =====================================================================

-- Trading calendar = the days the market ETF traded.
CREATE OR REPLACE TABLE calendar AS
SELECT date, ROW_NUMBER() OVER (ORDER BY date) AS td
FROM prices
WHERE ticker = '$market';

-- Daily simple returns on the trading calendar.
CREATE OR REPLACE TABLE daily AS
SELECT p.ticker, p.date, c.td, p.adj_close,
       p.adj_close / LAG(p.adj_close) OVER (PARTITION BY p.ticker ORDER BY c.td) - 1 AS ret
FROM prices p
JOIN calendar c USING (date);

-- Rolling features, all computed with backward-looking windows.
CREATE OR REPLACE TABLE features_daily AS
SELECT
    ticker, date, td, adj_close, ret,
    adj_close / LAG(adj_close, 21)  OVER (PARTITION BY ticker ORDER BY td) - 1 AS ret_1m,
    adj_close / LAG(adj_close, 63)  OVER (PARTITION BY ticker ORDER BY td) - 1 AS ret_3m,
    adj_close / LAG(adj_close, 126) OVER (PARTITION BY ticker ORDER BY td) - 1 AS ret_6m,
    STDDEV_SAMP(ret) OVER (PARTITION BY ticker ORDER BY td
                           ROWS BETWEEN 20 PRECEDING AND CURRENT ROW) * SQRT(252) AS vol_1m,
    adj_close / MAX(adj_close) OVER (PARTITION BY ticker ORDER BY td
                                     ROWS BETWEEN 251 PRECEDING AND CURRENT ROW) - 1 AS from_high,
    COUNT(adj_close) OVER (PARTITION BY ticker ORDER BY td
                           ROWS BETWEEN 251 PRECEDING AND CURRENT ROW) AS n_hist,
    AVG(adj_close) OVER (PARTITION BY ticker ORDER BY td
                         ROWS BETWEEN $ma_m1 PRECEDING AND CURRENT ROW) AS sma,
    COUNT(adj_close) OVER (PARTITION BY ticker ORDER BY td
                           ROWS BETWEEN $ma_m1 PRECEDING AND CURRENT ROW) AS n_sma,
    -- Execution: enter at the next close (t+1), exit h days later (t+1+h).
    LEAD(date, 1)         OVER (PARTITION BY ticker ORDER BY td) AS entry_date,
    LEAD(adj_close, 1)    OVER (PARTITION BY ticker ORDER BY td) AS px_entry,
    LEAD(date, $h1)       OVER (PARTITION BY ticker ORDER BY td) AS exit_date,
    LEAD(adj_close, $h1)  OVER (PARTITION BY ticker ORDER BY td) AS px_exit
FROM daily;

-- Signal dates: every h trading days once a full year of history exists.
-- Consecutive periods chain exactly: period p exits on period p+1's entry day.
CREATE OR REPLACE TABLE rebalance AS
SELECT td, date AS signal_date, ROW_NUMBER() OVER (ORDER BY td) AS period
FROM calendar
WHERE td >= 253 AND (td - 253) % $h = 0;

-- Market return and risk-free return for each holding period.
-- The T-bill yield is the latest one published on or before the signal date (ASOF join).
CREATE OR REPLACE TABLE period_market AS
SELECT r.period, r.td, r.signal_date, f.entry_date, f.exit_date,
       f.px_exit / f.px_entry - 1 AS mkt_ret,
       COALESCE(POWER(1 + rf.rf_annual_pct / 100.0, $h / 252.0) - 1, 0) AS rf_ret
FROM rebalance r
JOIN features_daily f ON f.td = r.td AND f.ticker = '$market'
ASOF LEFT JOIN rf ON r.signal_date >= rf.date;

-- Insider open-market purchases (SEC Form 4, code P) known BEFORE the signal date.
-- Filings dated on the signal date itself are excluded (they may arrive after the close).
CREATE OR REPLACE TABLE insider_features AS
SELECT u.ticker, r.period,
       COUNT(t.filing_date) FILTER (WHERE t.filing_date >= r.signal_date - INTERVAL 30 DAY) AS ins_count_30d,
       COUNT(DISTINCT t.owner) FILTER (WHERE t.filing_date >= r.signal_date - INTERVAL 30 DAY) AS ins_people_30d,
       COUNT(t.filing_date)    AS ins_count_90d,
       COUNT(DISTINCT t.owner) AS ins_people_90d,
       LN(1 + COALESCE(SUM(t.shares * t.price), 0)) AS ins_value_90d
FROM rebalance r
CROSS JOIN (SELECT ticker FROM universe WHERE role = 'stock') u
LEFT JOIN insider_tx t
       ON t.ticker = u.ticker
      AND t.trans_code = 'P'
      AND t.filing_date <  r.signal_date
      AND t.filing_date >= r.signal_date - INTERVAL 90 DAY
GROUP BY u.ticker, r.period;

-- One row per (stock, signal date): features, the realised forward return (the label),
-- and two simple forecasters that need no model.
CREATE OR REPLACE TABLE panel AS
WITH base AS (
    SELECT f.ticker, r.period, r.signal_date, f.entry_date, f.exit_date,
           f.ret_1m, f.ret_3m, f.ret_6m, f.vol_1m, f.from_high,
           CASE WHEN f.n_sma = $ma THEN f.adj_close > f.sma END AS above_ma,
           i.ins_count_30d, i.ins_people_30d, i.ins_count_90d, i.ins_people_90d, i.ins_value_90d,
           f.px_exit / f.px_entry - 1 AS fwd_ret,
           m.mkt_ret AS mkt_fwd_ret,
           m.rf_ret
    FROM rebalance r
    JOIN features_daily f   ON f.td = r.td
    JOIN universe u         ON u.ticker = f.ticker AND u.role = 'stock'
    JOIN period_market m    ON m.period = r.period
    LEFT JOIN insider_features i ON i.ticker = f.ticker AND i.period = r.period
    WHERE f.n_hist = 252 AND f.ret_6m IS NOT NULL
)
SELECT *,
       -- Historical-mean forecast: average of this stock's PAST realised period returns.
       -- Stops 2 periods back: the previous period ends on the next trading day,
       -- after the signal date, so it is not known yet.
       AVG(fwd_ret) OVER (PARTITION BY ticker ORDER BY period
                          ROWS BETWEEN UNBOUNDED PRECEDING AND 2 PRECEDING) AS pred_hist_mean
FROM base;
