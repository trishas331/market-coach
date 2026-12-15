-- =====================================================================
-- 02_forecast_eval.sql: score every forecaster on the SAME out-of-sample rows
-- Inputs : panel, predictions(ticker, period, fold, pred_model, prob_model)
-- =====================================================================

-- Common evaluation sample: rows the walk-forward model predicted, with a realised
-- label, where every baseline is also defined.
CREATE OR REPLACE TABLE eval_base AS
SELECT p.*, x.fold, x.pred_model, x.prob_model
FROM panel p
JOIN predictions x USING (ticker, period)
WHERE p.fwd_ret IS NOT NULL
  AND p.pred_hist_mean IS NOT NULL
  AND p.above_ma IS NOT NULL;

-- Long format: one row per (method, stock, period).
-- pred_ret = forecast return (for MAE); pred_dir = +1 up / -1 down (for direction).
CREATE OR REPLACE TABLE forecasts_long AS
SELECT 'Model (gradient boosting)' AS method, ticker, period, fwd_ret,
       pred_model AS pred_ret, SIGN(pred_model) AS pred_dir FROM eval_base
UNION ALL
SELECT 'Historical mean', ticker, period, fwd_ret,
       pred_hist_mean, SIGN(pred_hist_mean) FROM eval_base
UNION ALL
SELECT 'Random walk (price stays the same)', ticker, period, fwd_ret,
       0.0, NULL FROM eval_base
UNION ALL
SELECT 'Always up (buy-and-hold view)', ticker, period, fwd_ret,
       NULL, 1 FROM eval_base
UNION ALL
SELECT '$ma-day moving average', ticker, period, fwd_ret,
       NULL, CASE WHEN above_ma THEN 1 ELSE -1 END FROM eval_base;

-- Pooled accuracy and error.
CREATE OR REPLACE TABLE forecast_metrics AS
SELECT method,
       COUNT(*) AS n_forecasts,
       AVG(ABS(pred_ret - fwd_ret)) AS mae,
       COUNT(*) FILTER (WHERE pred_dir IS NOT NULL AND fwd_ret <> 0) AS n_directional,
       AVG(CASE WHEN pred_dir = SIGN(fwd_ret) THEN 1.0 ELSE 0.0 END)
           FILTER (WHERE pred_dir IS NOT NULL AND fwd_ret <> 0) AS directional_accuracy
FROM forecasts_long
GROUP BY method;

-- Accuracy per period. The 40 stocks in one month move together, so the honest
-- confidence interval treats each month as one observation, not each stock.
CREATE OR REPLACE TABLE forecast_by_period AS
SELECT method, period,
       AVG(CASE WHEN pred_dir IS NULL OR fwd_ret = 0 THEN NULL
                WHEN pred_dir = SIGN(fwd_ret) THEN 1.0 ELSE 0.0 END) AS acc,
       AVG(ABS(pred_ret - fwd_ret)) AS mae
FROM forecasts_long
GROUP BY method, period;

CREATE OR REPLACE TABLE forecast_period_stats AS
SELECT method,
       COUNT(acc) AS n_periods,
       AVG(acc) AS mean_acc, STDDEV_SAMP(acc) AS sd_acc,
       AVG(mae) AS mean_mae, STDDEV_SAMP(mae) AS sd_mae
FROM forecast_by_period
GROUP BY method;

-- Paired MAE difference vs the random walk, per period (negative = model better).
CREATE OR REPLACE TABLE mae_vs_random_walk AS
SELECT a.method, COUNT(*) AS n_periods,
       AVG(a.mae - b.mae) AS mean_diff, STDDEV_SAMP(a.mae - b.mae) AS sd_diff
FROM forecast_by_period a
JOIN forecast_by_period b
  ON a.period = b.period AND b.method = 'Random walk (price stays the same)'
WHERE a.mae IS NOT NULL AND a.method <> b.method
GROUP BY a.method;
