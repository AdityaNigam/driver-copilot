"""Retrieval over public NYC TLC driver-rules PDFs.

Design choices:
- Embeddings are built once, offline (scripts/build_index.py), and shipped with the app.
- Search is exact cosine similarity in memory. With ~hundreds of chunks this takes microseconds;
  a vector database would be infrastructure for nothing. Move to BigQuery VECTOR_SEARCH or
  Vertex AI Vector Search once the corpus reaches thousands of chunks or changes often.
- Chunks follow paragraph boundaries, because rules are written in clauses and splitting
  a clause mid-way hurts faithful answers.
"""
import json
import re
from functools import lru_cache

import numpy as np
from google.genai import types

from app import config

EMBED_DIM = 768  # smaller than the model's default; plenty for a small corpus, cheaper to store


def chunk_text(text: str, max_chars: int = 1200, overlap_paras: int = 1) -> list[str]:
    """Group paragraphs into chunks of up to max_chars, repeating the last paragraph
    of each chunk at the start of the next one so context isn't lost at boundaries."""
    paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
    paras = [p for p in paras if len(p) > 40]  # drop headers, page numbers, fragments
    chunks, current = [], []
    for p in paras:
        if current and sum(len(x) for x in current) + len(p) > max_chars:
            chunks.append(" ".join(current))
            current = current[-overlap_paras:] if overlap_paras else []
        current.append(p[: max_chars * 2])  # guard against one giant paragraph
    if current:
        chunks.append(" ".join(current))
    return chunks


def embed(texts: list[str], task_type: str) -> np.ndarray:
    """Embed texts with Vertex AI. One request per text keeps this compatible with
    models that accept a single input per call; fine for a few hundred chunks."""
    from app.clients import gemini
    vectors = []
    for t in texts:
        resp = gemini(config.EMBEDDING_LOCATION).models.embed_content(
            model=config.EMBEDDING_MODEL, contents=t,
            config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=EMBED_DIM))
        vectors.append(resp.embeddings[0].values)
    m = np.asarray(vectors, dtype=np.float32)
    return m / np.linalg.norm(m, axis=1, keepdims=True)  # normalise once, so dot product = cosine


@lru_cache
def _index():
    data = np.load(config.INDEX_PATH, allow_pickle=False)
    return data["vectors"], json.loads(str(data["meta"]))


def top_k(query_vec: np.ndarray, vectors: np.ndarray, k: int) -> list[tuple[int, float]]:
    scores = vectors @ query_vec
    idx = np.argsort(-scores)[:k]
    return [(int(i), float(scores[i])) for i in idx]


def search(query: str, k: int = 3) -> list[dict]:
    vectors, meta = _index()
    q = embed([query], task_type="RETRIEVAL_QUERY")[0]
    return [{**meta[i], "score": round(s, 3)} for i, s in top_k(q, vectors, k)]
