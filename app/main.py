"""FastAPI service: one Cloud Run service serving the API and the voice page."""
import os
import time

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app import agent, shift_summary

app = FastAPI(title="Driver Copilot")
STATIC = os.path.join(os.path.dirname(__file__), "static")


class AskRequest(BaseModel):
    question: str
    lat: float = 40.7549   # demo default: Midtown Manhattan
    lng: float = -73.9840


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC, "index.html"))


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/ask")
def ask(req: AskRequest):
    t0 = time.perf_counter()
    out = agent.run(req.question, req.lat, req.lng)
    return {"answer": out["answer"], "card": agent.glance_card(out["trace"]),
            "tools_used": [s["tool"] for s in out["trace"]], "turns": out["turns"],
            "latency_ms": round((time.perf_counter() - t0) * 1000)}


@app.post("/shift-summary")
def summary():
    return shift_summary.summarise()
