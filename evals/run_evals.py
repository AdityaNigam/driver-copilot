"""Agent evals with deterministic checks (no LLM judge).

For each reference question:
  1. tool_ok      - did the agent call the expected tool?
  2. args_ok      - were the key arguments right (where specified)?
  3. grounded     - does every number in the spoken answer appear in a tool result?
                    This is the check that catches invented figures.
  4. latency      - end-to-end seconds (voice budget: aim for < 3 s)

Forecast accuracy is evaluated separately in SQL (sql/04_evaluate.sql), so that when
something fails we know which layer failed: the model, or the agent.

Run:  python -m evals.run_evals
"""
import json
import os
import re
import statistics
import time

from app import agent

HERE = os.path.dirname(__file__)
_NUM = re.compile(r"\d+(?:\.\d+)?")


def numbers_in(obj) -> set[float]:
    text = json.dumps(obj, default=str)
    found = set()
    for n in _NUM.findall(text):
        v = float(n)
        found |= {v, float(round(v))}
        if v >= 50:  # spoken answers round naturally: 367 -> "about 370"
            found |= {float(round(v, -1)), float(round(v / 5) * 5)}
    # Spoken times: "18:00" in a tool result may be said as "6pm".
    for h in re.findall(r"\b(\d{2}):00\b", text):
        found.add(float(int(h) % 12 or 12))
    return found


def grounded(answer: str, trace: list[dict]) -> tuple[bool, list[str]]:
    allowed = numbers_in([s["result"] for s in trace])
    bad = [n for n in _NUM.findall(answer)
           if float(n) not in allowed and not float(n) <= 3]  # ignore tiny counting words
    return not bad, bad


def args_ok(case: dict, trace: list[dict]) -> bool:
    exp = case.get("expected_args")
    if not exp:
        return True
    calls = [s["args"] for s in trace if s["tool"] == case["expected_tool"]]
    for a in calls:
        ok = True
        if "zone_name_contains" in exp:
            ok &= exp["zone_name_contains"] in str(a.get("zone_name", "")).lower()
        if "radius_km" in exp:
            ok &= float(a.get("radius_km", 0)) == float(exp["radius_km"])
        if ok:
            return True
    return False


def main():
    cases = [json.loads(line) for line in open(os.path.join(HERE, "golden.jsonl")) if line.strip()]
    rows = []
    for case in cases:
        t0 = time.perf_counter()
        out = agent.run(case["question"], 40.7549, -73.9840)
        secs = time.perf_counter() - t0
        tools = [s["tool"] for s in out["trace"]]
        g, bad = grounded(out["answer"], out["trace"])
        rows.append({"id": case["id"], "tool_ok": case["expected_tool"] in tools,
                     "args_ok": args_ok(case, out["trace"]), "grounded": g,
                     "latency_s": round(secs, 2), "tools": tools, "ungrounded": bad,
                     "answer": out["answer"]})
        r = rows[-1]
        print(f"{r['id']:<9} tool={'✓' if r['tool_ok'] else '✗'} args={'✓' if r['args_ok'] else '✗'} "
              f"grounded={'✓' if r['grounded'] else '✗'} {r['latency_s']:>5}s  {tools}  {bad or ''}")

    n = len(rows)
    print("\n--- summary ---")
    for key in ("tool_ok", "args_ok", "grounded"):
        print(f"{key:<9} {sum(r[key] for r in rows)}/{n}")
    lat = sorted(r["latency_s"] for r in rows)
    print(f"latency   median {statistics.median(lat)}s, max {lat[-1]}s")
    json.dump(rows, open(os.path.join(HERE, "results.json"), "w"), indent=2)
    print("Details saved to evals/results.json")


if __name__ == "__main__":
    main()
