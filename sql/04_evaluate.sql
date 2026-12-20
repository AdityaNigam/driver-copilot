-- Step 4: evaluate the forecast on the holdout week (25-31 Mar 2022)
-- against a seasonal-naive baseline: "same hour last week".
-- A forecast is only useful if it beats the rule a driver already uses.
--
-- WAPE = sum(|error|) / sum(actual): robust to the many low-demand hours where % errors explode.
-- Coverage = share of actuals inside the 80% prediction interval (should be close to 0.80).

WITH actual AS (
  SELECT zone_id, hour_ts, pickups
  FROM copilot.zone_hour_demand
  WHERE hour_ts >= TIMESTAMP '2022-03-25'
),
naive AS (
  SELECT zone_id, TIMESTAMP_ADD(hour_ts, INTERVAL 7 DAY) AS hour_ts, pickups AS naive
  FROM copilot.zone_hour_demand
),
joined AS (
  SELECT a.zone_id, a.hour_ts, a.pickups, f.forecast, f.lower_80, f.upper_80, n.naive
  FROM actual a
  JOIN copilot.zone_forecast f USING (zone_id, hour_ts)
  JOIN naive n USING (zone_id, hour_ts)
)
SELECT
  COUNT(*)                                                         AS n_zone_hours,
  ROUND(SUM(ABS(pickups - forecast)) / SUM(pickups), 3)            AS wape_arima,
  ROUND(SUM(ABS(pickups - naive))    / SUM(pickups), 3)            AS wape_naive,
  ROUND(AVG(ABS(pickups - forecast)), 2)                           AS mae_arima,
  ROUND(AVG(ABS(pickups - naive)), 2)                              AS mae_naive,
  ROUND(COUNTIF(pickups BETWEEN lower_80 AND upper_80) / COUNT(*), 3) AS coverage_80
FROM joined;
