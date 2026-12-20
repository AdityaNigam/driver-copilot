"""Shared, lazily created clients (one per process)."""
from functools import lru_cache

from google import genai
from google.cloud import bigquery

from app import config


@lru_cache
def gemini(location: str | None = None) -> genai.Client:
    """One client per Vertex AI location. Gemini defaults to the global endpoint;
    embeddings pass config.EMBEDDING_LOCATION because they're regional."""
    return genai.Client(
        vertexai=True,
        project=config.require("PROJECT_ID", config.PROJECT_ID),
        location=location or config.VERTEX_LOCATION,
    )


@lru_cache
def bq() -> bigquery.Client:
    return bigquery.Client(project=config.require("PROJECT_ID", config.PROJECT_ID),
                           location=config.BQ_LOCATION)


def model() -> str:
    return config.require("MODEL", config.MODEL)
