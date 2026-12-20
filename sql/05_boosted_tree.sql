-- Step 5: a feature-based model, after ARIMA_PLUS lost to the seasonal-naive baseline
-- (holdout WAPE 0.304 vs 0.16). Likely cause: the Jan-Mar 2022 recovery after Omicron;
-- ARIMA forecasts a week ahead from one origin and lags the rising level, while
-- "same hour last week" tracks it automatically.
--
-- Design: a DIRECT multi-horizon model. Every feature is at least 168 hours old, so the
-- whole holdout week (25-31 Mar) can be forecast from data available on 24 Mar: no leakage,
-- no recursive forecasting. The model sees "last week" as a feature, so it should at least
-- match the baseline and can learn when to deviate from it.
--
-- Splits (all by time):
--   train        29 Jan - 17 Mar   (starts once 4 weeks of lags exist)
--   calibration  18 - 24 Mar       (used only to size the 80% ranges)
--   holdout      25 - 31 Mar       (evaluation + demo week; never seen)
-- Takes a few minutes.

-- 5a. Keep the ARIMA forecast for comparison (regenerated from the model, so this
-- script is safe to rerun after zone_forecast has been replaced).
CREATE OR REPLACE TABLE copilot.zone_forecast_arima AS
SELECT
  zone_id,
  forecast_timestamp                           AS hour_ts,
  GREATEST(forecast_value, 0)                  AS forecast,
  GREATEST(prediction_interval_lower_bound, 0) AS lower_80,
  GREATEST(prediction_interval_upper_bound, 0) AS upper_80
FROM ML.FORECAST(MODEL copilot.demand_arima, STRUCT(168 AS horizon, 0.8 AS confidence_level));

-- 5b. Features (lags >= 1 week only).
CREATE OR REPLACE TABLE copilot.features AS
WITH lags AS (
  SELECT
    zone_id, hour_ts, pickups,
    LAG(pickups, 168) OVER w AS lag_1w,
    LAG(pickups, 336) OVER w AS lag_2w,
    LAG(pickups, 504) OVER w AS lag_3w,
    LAG(pickups, 672) OVER w AS lag_4w,
    -- average hourly level of the week that ended one week ago (captures the trend)
    AVG(pickups) OVER (PARTITION BY zone_id ORDER BY hour_ts
                       ROWS BETWEEN 335 PRECEDING AND 168 PRECEDING) AS level_prev_week
  FROM copilot.zone_hour_demand
  WINDOW w AS (PARTITION BY zone_id ORDER BY hour_ts)
)
SELECT
  zone_id, hour_ts, pickups,
  CAST(zone_id AS STRING)          AS zone,         -- categorical: per-zone behaviour
  EXTRACT(HOUR FROM hour_ts)       AS hour_of_day,
  EXTRACT(DAYOFWEEK FROM hour_ts)  AS day_of_week,
  lag_1w, lag_2w, lag_3w, lag_4w,
  (lag_1w + lag_2w + lag_3w + lag_4w) / 4 AS avg_4w,
  level_prev_week
FROM lags
WHERE lag_4w IS NOT NULL;

-- 5c. Train.
CREATE OR REPLACE MODEL copilot.demand_gbt
OPTIONS (
  model_type        = 'BOOSTED_TREE_REGRESSOR',
  input_label_cols  = ['pickups'],
  data_split_method = 'NO_SPLIT',   -- we split by time ourselves; a random split would leak
  max_iterations    = 100,
  max_tree_depth    = 6,
  learn_rate        = 0.1
) AS
SELECT zone, hour_of_day, day_of_week, lag_1w, lag_2w, lag_3w, lag_4w, avg_4w, level_prev_week, pickups
FROM copilot.features
WHERE hour_ts < TIMESTAMP '2022-03-18';

-- 5d. 80% ranges by split conformal prediction: on the calibration week, take each zone's
-- 10th and 90th percentile of (actual - predicted) and add them to future predictions.
CREATE OR REPLACE TABLE copilot.gbt_residual_quantiles AS
SELECT zone_id, q[OFFSET(1)] AS r10, q[OFFSET(9)] AS r90
FROM (
  SELECT zone_id, APPROX_QUANTILES(pickups - predicted_pickups, 10) AS q
  FROM ML.PREDICT(MODEL copilot.demand_gbt,
    (SELECT * FROM copilot.features
     WHERE hour_ts >= TIMESTAMP '2022-03-18' AND hour_ts < TIMESTAMP '2022-03-25'))
  GROUP BY zone_id
);

-- 5e. Forecast the holdout week into zone_forecast: same columns as before, so the app is unchanged.
CREATE OR REPLACE TABLE copilot.zone_forecast AS
SELECT
  p.zone_id,
  p.hour_ts,
  GREATEST(p.predicted_pickups, 0)          AS forecast,
  GREATEST(p.predicted_pickups + r.r10, 0)  AS lower_80,
  GREATEST(p.predicted_pickups + r.r90, 0)  AS upper_80
FROM ML.PREDICT(MODEL copilot.demand_gbt,
  (SELECT * FROM copilot.features WHERE hour_ts >= TIMESTAMP '2022-03-25')) p
JOIN copilot.gbt_residual_quantiles r USING (zone_id);
