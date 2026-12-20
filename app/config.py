"""All settings in one place, read from environment variables."""
import os
from datetime import datetime

PROJECT_ID = os.environ.get("PROJECT_ID", "")
# Vertex AI location for Gemini. "global" routes to available capacity;
# set e.g. "europe-west2" if you need regional processing.
VERTEX_LOCATION = os.environ.get("VERTEX_LOCATION", "global")
# Gemini model ID. Check Vertex AI Model Garden for the current Flash model and set it here.
MODEL = os.environ.get("MODEL", "")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "gemini-embedding-001")
# Embedding models are served from specific regions, not the global endpoint.
EMBEDDING_LOCATION = os.environ.get("EMBEDDING_LOCATION", "us-central1")

BQ_DATASET = os.environ.get("BQ_DATASET", "copilot")
BQ_LOCATION = "US"  # must match the public NYC dataset's location

# The data is from 2022, so the app runs on a simulated clock set inside the holdout week:
# the model never saw this week, so we can compare forecasts with what really happened.
DEMO_NOW = datetime.fromisoformat(os.environ.get("DEMO_NOW", "2022-03-25T17:00:00"))

MAX_AGENT_TURNS = 8
TOOL_TIMEOUT_S = 30
RAG_TOP_K = 3
INDEX_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "rules_index.npz")
SHIFT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "sample_shift.json")


def require(name: str, value: str) -> str:
    if not value:
        raise RuntimeError(f"Set the {name} environment variable.")
    return value
