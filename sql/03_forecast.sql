-- Step 3: precompute the forecast into a table.
-- The agent's tools read this table instead of calling ML.FORECAST on every question:
-- faster, cheaper and predictable. The forecast doesn't change per question.

CREATE OR REPLACE TABLE copilot.zone_forecast AS
SELECT
  zone_id,
  forecast_timestamp                                  AS hour_ts,
  GREATEST(forecast_value, 0)                         AS forecast,
  GREATEST(prediction_interval_lower_bound, 0)        AS lower_80,
  GREATEST(prediction_interval_upper_bound, 0)        AS upper_80
FROM ML.FORECAST(MODEL copilot.demand_arima,
                 STRUCT(168 AS horizon, 0.8 AS confidence_level));
