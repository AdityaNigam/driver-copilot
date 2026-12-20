"""Build the rules index: PDFs in data/rules/ -> chunks -> embeddings -> data/rules_index.npz.

Run once (and again whenever the PDFs change):  python -m scripts.build_index
"""
import glob
import json
import os

import numpy as np
from pypdf import PdfReader

from app import config
from app.rag import chunk_text, embed

RULES_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "rules")


def main():
    texts, meta = [], []
    for path in sorted(glob.glob(os.path.join(RULES_DIR, "*.pdf"))):
        source = os.path.basename(path)
        for page_no, page in enumerate(PdfReader(path).pages, start=1):
            for chunk in chunk_text(page.extract_text() or ""):
                texts.append(chunk)
                meta.append({"source": source, "page": page_no, "text": chunk})
    if not texts:
        raise SystemExit(f"No text found. Put PDFs in {RULES_DIR}")
    print(f"Embedding {len(texts)} chunks from {len({m['source'] for m in meta})} PDFs...")
    vectors = embed(texts, task_type="RETRIEVAL_DOCUMENT")
    np.savez(config.INDEX_PATH, vectors=vectors, meta=np.array(json.dumps(meta)))
    print(f"Saved {config.INDEX_PATH}  shape={vectors.shape}")


if __name__ == "__main__":
    main()
