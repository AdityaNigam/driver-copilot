"""Hand-written ReAct-style agent loop on Gemini function calling.

reason -> act (call tools) -> observe (tool results) -> repeat, until the model answers in text.

Why no framework (ADK / LangGraph)? With three tools, ~60 lines are fully transparent and easy
to debug. A framework earns its place with many agents, persistent state or human approval steps.
"""
import json
from concurrent.futures import ThreadPoolExecutor

from google.genai import types

from app import config
from app.clients import gemini, model
from app.tools import DECLARATIONS, TOOLS

SYSTEM_PROMPT = """You are a voice copilot for a ride-hail driver in New York City.
The driver drives a For-Hire Vehicle booked through an app (not a yellow taxi or street-hail livery).
The driver is DRIVING: answer in at most 2 short sentences, plain speech, no lists or markdown.
Current time: {now} ({weekday}). Driver location: lat {lat}, lng {lng}.

Rules:
- Every number you say must come from a tool result. Never estimate or invent figures.
- Demand numbers are expected pickups per hour; round them and mention uncertainty only if the range is wide.
- For questions about regulations, use search_rules and base the answer only on the passages; name the source.
  Apply only rules that cover For-Hire Vehicle drivers; ignore ones limited to taxicabs or street-hail liveries.
  Give the one or two points that matter most, then say the full rule is on screen. Never read out a long list.
- If a tool returns an error, fix the arguments and retry, or briefly ask the driver to clarify.
"""

FALLBACK = "Sorry, I couldn't work that out. Try asking again in a moment."


def _call_tool(call) -> dict:
    """Run one tool. Errors are returned to the model as results, so it can recover."""
    fn = TOOLS.get(call.name)
    if fn is None:
        return {"error": f"Unknown tool {call.name}"}
    try:
        return fn(**(call.args or {}))
    except Exception as e:  # noqa: BLE001 - every failure becomes an observation for the model
        return {"error": f"{type(e).__name__}: {e}"}


def run(question: str, lat: float, lng: float) -> dict:
    now = config.DEMO_NOW
    gen_config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT.format(
            now=now.strftime("%H:%M"), weekday=now.strftime("%A"), lat=lat, lng=lng),
        tools=[types.Tool(function_declarations=DECLARATIONS)],
        temperature=0,  # repeatable tool choices
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )
    contents = [types.Content(role="user", parts=[types.Part.from_text(text=question)])]
    trace = []

    for turn in range(config.MAX_AGENT_TURNS):
        resp = gemini().models.generate_content(model=model(), contents=contents, config=gen_config)
        contents.append(resp.candidates[0].content)  # keep the model's turn (incl. thought signatures)
        calls = resp.function_calls or []
        if not calls:
            return {"answer": (resp.text or FALLBACK).strip(), "trace": trace, "turns": turn + 1}

        # Independent tool calls run in parallel.
        with ThreadPoolExecutor(max_workers=len(calls)) as pool:
            results = list(pool.map(_call_tool, calls))

        parts = []
        for call, result in zip(calls, results):
            trace.append({"tool": call.name, "args": dict(call.args or {}), "result": result})
            parts.append(types.Part.from_function_response(name=call.name, response={"result": result}))
        contents.append(types.Content(role="user", parts=parts))

    # Turn cap reached: guard against loops and runaway cost.
    return {"answer": FALLBACK, "trace": trace, "turns": config.MAX_AGENT_TURNS}


def glance_card(trace: list[dict]) -> dict | None:
    """Build the on-screen card from the LAST successful tool result, in code, not by the LLM,
    so the numbers on screen are always exactly what the data said."""
    for step in reversed(trace):
        r = step["result"]
        if "error" in r:
            continue
        if step["tool"] == "best_zones_near" and r.get("zones"):
            top = r["zones"][0]
            return {"title": top["zone"], "subtitle": f"{top['distance_km']} km · for {r['for_hour']}",
                    "value": f"~{top['forecast']} pickups/hr",
                    "detail": f"80% range {top['range_80'][0]}-{top['range_80'][1]}"}
        if step["tool"] == "forecast_demand" and r.get("hours"):
            h = r["hours"][0]
            return {"title": r["zone"], "subtitle": f"from {h['hour']}",
                    "value": f"~{h['forecast']} pickups/hr",
                    "detail": f"80% range {h['range_80'][0]}-{h['range_80'][1]}"}
        if step["tool"] == "search_rules" and r.get("passages"):
            p = r["passages"][0]
            return {"title": "Rule source", "subtitle": f"{p['source']} p.{p['page']}",
                    "value": "", "detail": p["text"][:160] + "..."}
    return None


if __name__ == "__main__":  # quick manual test:  python -m app.agent "Where should I go now?"
    import sys
    out = run(" ".join(sys.argv[1:]) or "Where should I head now?", 40.7549, -73.9840)
    print(json.dumps(out, indent=2, default=str))
