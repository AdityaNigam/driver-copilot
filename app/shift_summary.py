"""End-of-shift summary: a fixed workflow, not an agent.

1. Code computes every figure (deterministic).
2. One Gemini call chooses what matters and phrases it, constrained by a JSON schema.
3. A rule-based validator checks every number in the text exists in the computed figures.
   If it fails, a templated fallback is used: never show a driver an invented number.
"""
import json
import re
from datetime import datetime

from google.genai import types
from pydantic import BaseModel, Field

from app import config
from app.clients import gemini, model


class ShiftSummary(BaseModel):
    spoken: str = Field(description="At most 2 short sentences to read aloud to the driver.")
    highlights: list[str] = Field(description="Up to 3 very short on-screen highlights.")
    tip: str = Field(description="One practical suggestion for the next hour or next shift.")


def compute_stats(shift: dict) -> dict:
    trips = shift["trips"]
    start = datetime.fromisoformat(shift["shift_start"])
    end = datetime.fromisoformat(shift["shift_end"])
    earnings = sum(t["fare"] + t["tip"] for t in trips)
    hours = (end - start).total_seconds() / 3600
    busy_min = sum((datetime.fromisoformat(t["end"]) - datetime.fromisoformat(t["start"])).total_seconds() / 60
                   for t in trips)
    gaps = [(datetime.fromisoformat(b["start"]) - datetime.fromisoformat(a["end"])).total_seconds() / 60
            for a, b in zip(trips, trips[1:])]
    best = max(trips, key=lambda t: t["fare"] + t["tip"])
    pickup_counts: dict[str, int] = {}
    for t in trips:
        pickup_counts[t["pickup_zone"]] = pickup_counts.get(t["pickup_zone"], 0) + 1
    return {
        "trips": len(trips),
        "earnings_usd": round(earnings, 2),
        "hours_online": round(hours, 1),
        "earnings_per_hour": round(earnings / hours, 2),
        "utilisation_pct": round(100 * busy_min / (hours * 60)),
        "goal": shift["earnings_goal"],
        "gap_to_goal": round(max(shift["earnings_goal"] - earnings, 0), 2),
        "longest_idle_minutes": round(max(gaps)) if gaps else 0,
        "best_trip_value": round(best["fare"] + best["tip"], 2),
        "best_trip_route": f"{best['pickup_zone']} to {best['dropoff_zone']}",
        "most_common_pickup": max(pickup_counts, key=pickup_counts.get),
    }


_NUM = re.compile(r"\d+(?:[.,]\d+)?")


def validate(summary: ShiftSummary, stats: dict) -> list[str]:
    """Return the numbers in the text that don't match any computed figure (empty list = OK)."""
    allowed = set()
    for v in stats.values():
        if isinstance(v, (int, float)):
            for x in (v, round(v), round(v, 1), round(v, 2)):
                allowed.add(float(x))
    text = " ".join([summary.spoken, summary.tip, *summary.highlights])
    bad = []
    for n in _NUM.findall(text):
        value = float(n.replace(",", ""))
        if value <= 3 and value == int(value):  # small counting words ("2 sentences", "1 more trip") are fine
            continue
        if value not in allowed:
            bad.append(n)
    return bad


def fallback(stats: dict) -> ShiftSummary:
    return ShiftSummary(
        spoken=f"You did {stats['trips']} trips and made ${stats['earnings_usd']:.0f} "
               f"in {stats['hours_online']} hours.",
        highlights=[f"${stats['earnings_per_hour']:.2f} per hour",
                    f"${stats['gap_to_goal']:.0f} to goal"],
        tip=f"Your best trip was {stats['best_trip_route']}.",
    )


def summarise(shift: dict | None = None) -> dict:
    shift = shift or json.load(open(config.SHIFT_PATH))
    stats = compute_stats(shift)
    # Data minimisation: the model sees aggregates only, never raw trip records.
    prompt = ("Summarise this ride-hail driver's shift for them. Money is in US dollars. "
              "Be encouraging but honest; not patronising. Use ONLY these figures, copied exactly:\n"
              + json.dumps(stats, indent=2))
    resp = gemini().models.generate_content(
        model=model(), contents=prompt,
        config=types.GenerateContentConfig(temperature=0.3, response_mime_type="application/json",
                                           response_schema=ShiftSummary))
    try:
        summary = ShiftSummary.model_validate_json(resp.text)
        unsupported = validate(summary, stats)
    except Exception:  # noqa: BLE001 - malformed output is handled like a failed check
        summary, unsupported = None, ["unparseable"]
    used_fallback = bool(unsupported)
    if used_fallback:
        summary = fallback(stats)
    return {"summary": summary.model_dump(), "stats": stats,
            "validated": not used_fallback, "rejected_numbers": unsupported}
