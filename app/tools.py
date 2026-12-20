"""The agent's typed tools.

Design choice: the model never writes SQL. It picks a tool and fills in typed arguments;
our code runs fixed, parameterised SQL. This works like a semantic layer: safe (no injection,
read-only), consistent and testable, at the cost of only answering what the tools cover.
"""
import difflib
from datetime import timedelta
from functools import lru_cache

from google.cloud import bigquery
from google.genai import types

from app import config, rag
from app.clients import bq

DS = config.BQ_DATASET  # trusted config value, never user input


def _run(sql: str, params: list) -> list[dict]:
    job = bq().query(sql, job_config=bigquery.QueryJobConfig(query_parameters=params))
    return [dict(row) for row in job.result(timeout=config.TOOL_TIMEOUT_S)]


def _current_hour():
    return config.DEMO_NOW.replace(minute=0, second=0, microsecond=0)


@lru_cache
def _zones() -> dict[str, dict]:
    """Zones we have forecasts for, keyed by lower-case name. ~200 rows, loaded once."""
    rows = _run(f"""
        SELECT zone_id, zone_name, borough,
               ST_Y(centroid) AS lat, ST_X(centroid) AS lng
        FROM `{DS}.zones`
        WHERE zone_id IN (SELECT DISTINCT zone_id FROM `{DS}.zone_forecast`)""", [])
    return {r["zone_name"].lower(): r for r in rows}


def _resolve_zone(name: str) -> dict:
    """Match what the driver said to a zone. Speech-to-text and casual speech rarely match exactly."""
    zones = _zones()
    key = name.lower().strip()
    if key in zones:
        return zones[key]
    contains = [z for k, z in zones.items() if key in k]
    if len(contains) == 1:
        return contains[0]
    close = difflib.get_close_matches(key, zones.keys(), n=3, cutoff=0.6)
    if len(close) == 1 or (close and not contains):
        return zones[close[0]]
    options = [z["zone_name"] for z in contains[:5]] or [zones[k]["zone_name"] for k in close]
    # Raised errors go back to the model as tool results, so it can ask the driver or retry.
    raise ValueError(f"Zone '{name}' not found or ambiguous. Possible matches: {options or 'none'}")


# ---------------------------------------------------------------- tools

def forecast_demand(zone_name: str, hours_ahead: int = 3) -> dict:
    zone = _resolve_zone(zone_name)
    hours_ahead = max(1, min(int(hours_ahead), 12))
    start = _current_hour()
    rows = _run(f"""
        SELECT hour_ts, forecast, lower_80, upper_80
        FROM `{DS}.zone_forecast`
        WHERE zone_id = @zone_id AND hour_ts >= @start AND hour_ts < @end
        ORDER BY hour_ts""", [
        bigquery.ScalarQueryParameter("zone_id", "INT64", zone["zone_id"]),
        bigquery.ScalarQueryParameter("start", "TIMESTAMP", start),
        bigquery.ScalarQueryParameter("end", "TIMESTAMP", start + timedelta(hours=hours_ahead)),
    ])
    return {
        "zone": zone["zone_name"],
        "borough": zone["borough"],
        "unit": "expected pickups per hour",
        "hours": [{"hour": r["hour_ts"].strftime("%H:00"),
                   "forecast": round(r["forecast"]),
                   "range_80": [round(r["lower_80"]), round(r["upper_80"])]} for r in rows],
    }


def best_zones_near(lat: float, lng: float, radius_km: float = 3.0, limit: int = 3) -> dict:
    # Rank by demand in the NEXT hour (driving there takes time), discounted by distance.
    # score = forecast / (1 + km): simple, explainable, and tunable once outcome data exists.
    next_hour = _current_hour() + timedelta(hours=1)
    radius_km = max(0.5, min(float(radius_km), 10.0))
    rows = _run(f"""
        SELECT z.zone_name, z.borough,
               ST_DISTANCE(z.centroid, ST_GEOGPOINT(@lng, @lat)) / 1000 AS km,
               f.forecast, f.lower_80, f.upper_80
        FROM `{DS}.zones` z
        JOIN `{DS}.zone_forecast` f USING (zone_id)
        WHERE f.hour_ts = @next_hour
          AND ST_DWITHIN(z.centroid, ST_GEOGPOINT(@lng, @lat), @radius_m)
        ORDER BY f.forecast / (1 + ST_DISTANCE(z.centroid, ST_GEOGPOINT(@lng, @lat)) / 1000) DESC
        LIMIT @limit""", [
        bigquery.ScalarQueryParameter("lat", "FLOAT64", float(lat)),
        bigquery.ScalarQueryParameter("lng", "FLOAT64", float(lng)),
        bigquery.ScalarQueryParameter("radius_m", "FLOAT64", radius_km * 1000),
        bigquery.ScalarQueryParameter("next_hour", "TIMESTAMP", next_hour),
        bigquery.ScalarQueryParameter("limit", "INT64", max(1, min(int(limit), 5))),
    ])
    return {
        "for_hour": next_hour.strftime("%H:00"),
        "unit": "expected pickups per hour",
        "zones": [{"zone": r["zone_name"], "borough": r["borough"],
                   "distance_km": round(r["km"], 1),
                   "forecast": round(r["forecast"]),
                   "range_80": [round(r["lower_80"]), round(r["upper_80"])]} for r in rows],
    }


def search_rules(query: str) -> dict:
    return {"passages": rag.search(query, k=config.RAG_TOP_K)}


TOOLS = {
    "forecast_demand": forecast_demand,
    "best_zones_near": best_zones_near,
    "search_rules": search_rules,
}

DECLARATIONS = [
    types.FunctionDeclaration(
        name="forecast_demand",
        description="Forecast hourly taxi pickups for one named NYC zone, starting from the current hour. "
                    "Use when the driver asks how busy a specific place will be.",
        parameters={"type": "OBJECT", "properties": {
            "zone_name": {"type": "STRING", "description": "Zone name, e.g. 'JFK Airport', 'Midtown Center'."},
            "hours_ahead": {"type": "INTEGER", "description": "How many hours to forecast, 1-12. Default 3."},
        }, "required": ["zone_name"]},
    ),
    types.FunctionDeclaration(
        name="best_zones_near",
        description="Rank nearby zones by expected demand next hour, discounted by distance. "
                    "Use when the driver asks where to go or where it will be busy near them.",
        parameters={"type": "OBJECT", "properties": {
            "lat": {"type": "NUMBER"}, "lng": {"type": "NUMBER"},
            "radius_km": {"type": "NUMBER", "description": "Search radius in km, 0.5-10. Default 3."},
            "limit": {"type": "INTEGER", "description": "Number of zones, 1-5. Default 3."},
        }, "required": ["lat", "lng"]},
    ),
    types.FunctionDeclaration(
        name="search_rules",
        description="Search official NYC TLC driver rules. Use for questions about regulations, "
                    "airport pickups, refusing fares, licensing, or what a driver is allowed to do.",
        parameters={"type": "OBJECT", "properties": {
            "query": {"type": "STRING", "description": "A focused search query."},
        }, "required": ["query"]},
    ),
]
