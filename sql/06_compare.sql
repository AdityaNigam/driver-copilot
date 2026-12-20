-- Step 6: compare all three on the holdout week (25-31 Mar 2022).
-- WAPE = sum|error| / sum(actual): robust to low-demand hours where % errors explode.
-- Bias = mean(forecast - actual): negative means under-forecasting (e.g. lagging a recovery).
-- Coverage = share of actuals inside the 80% range (target ~0.80).

WITH actual AS (
  SELECT zone_id, hour_ts, pickups FROM copilot.zone_hour_demand
  WHERE hour_ts >= TIMESTAMP '2022-03-25'
),
naive AS (
  SELECT zone_id, TIMESTAMP_ADD(hour_ts, INTERVAL 7 DAY) AS hour_ts, pickups AS forecast
  FROM copilot.zone_hour_demand
),
scored AS (
  SELECT 'seasonal naive (last week)' AS model, a.pickups, n.forecast,
         CAST(NULL AS FLOAT64) AS lower_80, CAST(NULL AS FLOAT64) AS upper_80
  FROM actual a JOIN naive n USING (zone_id, hour_ts)
  UNION ALL
  SELECT 'ARIMA_PLUS', a.pickups, f.forecast, f.lower_80, f.upper_80
  FROM actual a JOIN copilot.zone_forecast_arima f USING (zone_id, hour_ts)
  UNION ALL
  SELECT 'boosted trees + conformal', a.pickups, f.forecast, f.lower_80, f.upper_80
  FROM actual a JOIN copilot.zone_forecast f USING (zone_id, hour_ts)
)
SELECT
  model,
  COUNT(*)                                              AS n,
  ROUND(SUM(ABS(pickups - forecast)) / SUM(pickups), 3) AS wape,
  ROUND(AVG(ABS(pickups - forecast)), 2)                AS mae,
  ROUND(AVG(forecast - pickups), 2)                     AS bias,
  ROUND(COUNTIF(pickups BETWEEN lower_80 AND upper_80) / NULLIF(COUNTIF(lower_80 IS NOT NULL), 0), 3) AS coverage_80
FROM scored
GROUP BY model
ORDER BY wape;
