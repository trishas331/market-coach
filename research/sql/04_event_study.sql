-- =====================================================================
-- 04_event_study.sql: FDA approvals vs abnormal stock returns
-- Inputs : fda_approvals(ticker, approval_date, application_number,
--          brand_names, is_nme), daily, calendar, car_windows(lo, hi)
-- Params : $market, $biotech, $est_lo, $est_hi, $est_min, $span, $overlap
-- Method : market model. Estimate alpha and beta on days $est_lo..$est_hi
--          before the event, then abnormal return = actual - (alpha + beta x benchmark).
-- =====================================================================

-- Day 0 = first trading day ON or AFTER the FDA action date (approvals are often
-- announced after the close). Several approvals on the same day become one event.
CREATE OR REPLACE TABLE fda_events_all AS
WITH in_range AS (
    -- openFDA returns approvals going back decades. Keep only those inside the price
    -- history; otherwise the ASOF join would pile every older approval onto day 1.
    SELECT * FROM fda_approvals
    WHERE approval_date >  (SELECT MIN(date) FROM calendar)
      AND approval_date <= (SELECT MAX(date) FROM calendar)
),
mapped AS (
    SELECT a.*, c.td AS event_td, c.date AS event_date
    FROM in_range a
    ASOF JOIN calendar c ON c.date >= a.approval_date
),
grouped AS (
    SELECT ticker, event_td, event_date,
           MIN(approval_date) AS approval_date,
           COUNT(*) AS n_approvals,
           STRING_AGG(DISTINCT brand_names, '; ') AS drugs,
           BOOL_OR(is_nme) AS any_new_molecular_entity
    FROM mapped
    GROUP BY ticker, event_td, event_date
)
SELECT *,
       LAG(event_td) OVER (PARTITION BY ticker ORDER BY event_td) AS prev_event_td,
       COALESCE(event_td - LAG(event_td) OVER (PARTITION BY ticker ORDER BY event_td) < $overlap,
                FALSE) AS overlaps_previous
FROM grouped;

-- Clean sample: drop events that start inside the previous event's window.
CREATE OR REPLACE TABLE fda_events AS
SELECT ROW_NUMBER() OVER (ORDER BY event_date, ticker) AS event_id, *
FROM fda_events_all
WHERE NOT overlaps_previous;

CREATE OR REPLACE TABLE benchmarks AS
SELECT * FROM (VALUES ('$market'), ('$biotech')) t(benchmark);

-- Market-model parameters per (event, benchmark), from the estimation window only.
CREATE OR REPLACE TABLE event_params AS
SELECT e.event_id, b.benchmark,
       REGR_INTERCEPT(s.ret, m.ret) AS alpha,
       REGR_SLOPE(s.ret, m.ret)     AS beta,
       REGR_R2(s.ret, m.ret)        AS r2,
       REGR_COUNT(s.ret, m.ret)     AS n_est
FROM fda_events e
CROSS JOIN benchmarks b
JOIN daily s ON s.ticker = e.ticker
            AND s.td BETWEEN e.event_td + ($est_lo) AND e.event_td + ($est_hi)
JOIN daily m ON m.ticker = b.benchmark AND m.td = s.td
GROUP BY e.event_id, b.benchmark;

-- Abnormal returns for days -$span..+$span around each event.
CREATE OR REPLACE TABLE event_ar AS
SELECT e.event_id, e.ticker, e.event_date, e.any_new_molecular_entity, p.benchmark,
       s.td - e.event_td AS rel_day,
       s.ret AS stock_ret, m.ret AS bench_ret,
       p.alpha, p.beta, p.n_est,
       s.ret - (p.alpha + p.beta * m.ret) AS ar
FROM fda_events e
JOIN event_params p ON p.event_id = e.event_id AND p.n_est >= $est_min
JOIN daily s ON s.ticker = e.ticker
            AND s.td BETWEEN e.event_td - $span AND e.event_td + $span
JOIN daily m ON m.ticker = p.benchmark AND m.td = s.td;

-- Cumulative abnormal return (CAR) per event and window. Only complete windows count.
CREATE OR REPLACE TABLE event_car AS
SELECT a.event_id, a.ticker, a.event_date, a.any_new_molecular_entity, a.benchmark,
       w.lo, w.hi, SUM(a.ar) AS car, COUNT(*) AS n_days
FROM event_ar a
JOIN car_windows w ON a.rel_day BETWEEN w.lo AND w.hi
GROUP BY ALL
HAVING COUNT(*) = w.hi - w.lo + 1;

-- Cross-sectional summary: mean CAR, spread, and how often it was positive.
CREATE OR REPLACE TABLE event_car_summary AS
SELECT benchmark, lo, hi, 'All approvals' AS subset,
       COUNT(*) AS n_events, AVG(car) AS mean_car, MEDIAN(car) AS median_car,
       STDDEV_SAMP(car) AS sd_car, AVG(CASE WHEN car > 0 THEN 1.0 ELSE 0.0 END) AS share_positive
FROM event_car GROUP BY benchmark, lo, hi
UNION ALL
SELECT benchmark, lo, hi, 'New molecular entities only',
       COUNT(*), AVG(car), MEDIAN(car), STDDEV_SAMP(car),
       AVG(CASE WHEN car > 0 THEN 1.0 ELSE 0.0 END)
FROM event_car WHERE any_new_molecular_entity GROUP BY benchmark, lo, hi;

-- Average cumulative abnormal return path (CAAR), using only events with
-- the full -$span..+$span window so the curve uses the same events every day.
CREATE OR REPLACE TABLE event_caar_path AS
WITH complete AS (
    SELECT event_id, benchmark FROM event_ar
    GROUP BY event_id, benchmark
    HAVING COUNT(*) = 2 * $span + 1
),
cum AS (
    SELECT a.event_id, a.benchmark, a.rel_day,
           SUM(a.ar) OVER (PARTITION BY a.event_id, a.benchmark ORDER BY a.rel_day) AS cum_ar
    FROM event_ar a
    JOIN complete USING (event_id, benchmark)
)
SELECT benchmark, rel_day, COUNT(*) AS n_events,
       AVG(cum_ar) AS caar, STDDEV_SAMP(cum_ar) AS sd
FROM cum
GROUP BY benchmark, rel_day;
