"""Check Gemini, embeddings and BigQuery access before building anything else.

Run:  python -m scripts.smoke_test
"""
from google.genai import types

from app import config
from app.clients import bq, gemini, model

print("Gemini:", gemini().models.generate_content(model=model(), contents="Reply with the word OK.").text)
emb = gemini(config.EMBEDDING_LOCATION).models.embed_content(model=config.EMBEDDING_MODEL, contents="test",
                                    config=types.EmbedContentConfig(output_dimensionality=768))
print("Embedding dims:", len(emb.embeddings[0].values))
rows = list(bq().query("SELECT COUNT(*) AS n FROM `bigquery-public-data.new_york_taxi_trips.taxi_zone_geom`").result())
print("BigQuery zones:", rows[0]["n"])
