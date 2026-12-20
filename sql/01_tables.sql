-- Step 1: zone lookup + zone x hour demand table.
-- Run with:  bq query --use_legacy_sql=false --location=US < sql/01_tables.sql
-- The public dataset lives in the US multi-region, so our dataset `copilot` must too.

-- 1a. Zones: id, name, borough and centroid (for "nearby" distance calculations).
CREATE OR REPLACE TABLE copilot.zones AS
SELECT
  SAFE_CAST(zone_id AS INT64) AS zone_id,
  zone_name,
  borough,
  ST_CENTROID(zone_geom)      AS centroid
FROM `bigquery-public-data.new_york_taxi_trips.taxi_zone_geom`
WHERE SAFE_CAST(zone_id AS INT64) IS NOT NULL;

-- 1b. Pickups per zone per hour, Jan-Mar 2022.
-- Zero-filled: an hour with no pickups is a real 0, not a missing value,
-- so the forecasting model must see it as 0 (otherwise it would interpolate).
CREATE OR REPLACE TABLE copilot.zone_hour_demand AS
WITH raw AS (
  SELECT
    TIMESTAMP_TRUNC(CAST(pickup_datetime AS TIMESTAMP), HOUR) AS hour_ts,
    SAFE_CAST(pickup_location_id AS INT64)                     AS zone_id,
    COUNT(*)                                                   AS pickups
  FROM `bigquery-public-data.new_york_taxi_trips.tlc_yellow_trips_2022`
  WHERE CAST(pickup_datetime AS TIMESTAMP) >= TIMESTAMP '2022-01-01'
    AND CAST(pickup_datetime AS TIMESTAMP) <  TIMESTAMP '2022-04-01'
  GROUP BY 1, 2
),
-- Keep zones with meaningful demand (>= ~1 pickup/hour on average).
-- Fewer, denser series = faster training and more useful recommendations.
active_zones AS (
  SELECT zone_id FROM raw
  WHERE zone_id IN (SELECT zone_id FROM copilot.zones)
  GROUP BY zone_id
  HAVING SUM(pickups) >= 2160
),
hours AS (
  SELECT hour_ts
  FROM UNNEST(GENERATE_TIMESTAMP_ARRAY(
    TIMESTAMP '2022-01-01', TIMESTAMP '2022-03-31 23:00:00', INTERVAL 1 HOUR)) AS hour_ts
)
SELECT h.hour_ts, z.zone_id, COALESCE(r.pickups, 0) AS pickups
FROM hours h
CROSS JOIN active_zones z
LEFT JOIN raw r USING (hour_ts, zone_id);
