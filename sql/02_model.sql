-- Step 2: train one ARIMA_PLUS model over all zones (one series per zone).
-- Training data ends 2022-03-25; the last week (25-31 Mar) is the holdout.
-- The demo clock is set inside that holdout week, so we can compare forecasts with what actually happened.
-- Takes ~10-20 minutes.

CREATE OR REPLACE MODEL copilot.demand_arima
OPTIONS (
  model_type                = 'ARIMA_PLUS',
  time_series_timestamp_col = 'hour_ts',
  time_series_data_col      = 'pickups',
  time_series_id_col        = 'zone_id',
  data_frequency            = 'HOURLY',
  horizon                   = 168,     -- forecast one week ahead
  holiday_region            = 'US'
) AS
SELECT hour_ts, zone_id, pickups
FROM copilot.zone_hour_demand
WHERE hour_ts < TIMESTAMP '2022-03-25';
