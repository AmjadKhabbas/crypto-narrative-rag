"""Build the search index from data/articles.json.

Each article is one document (title + summary); they are short, so no chunking.
Writes:
    data/index.json       document metadata, text and BM25 tokens (same order as embeddings)
    data/embeddings.npy   one normalized all-MiniLM-L6-v2 vector per document

Usage:
    python index.py
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).parent / "data"
ARTICLES_PATH = DATA_DIR / "articles.json"
INDEX_PATH = DATA_DIR / "index.json"
EMBEDDINGS_PATH = DATA_DIR / "embeddings.npy"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

STOPWORDS = set(
    "a an and are as at be but by did do does for from has have how in into is it its "
    "of on or so than that the their this to was were what when where which who why will "
    "with you your".split()
)

_model = None


def get_model():
    """Load the embedding model once (it takes a few seconds)."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        from transformers.utils import logging as hf_logging

        hf_logging.disable_progress_bar()  # hide the "Loading weights" bar
        try:  # use the cached copy without contacting the Hugging Face Hub
            _model = SentenceTransformer(MODEL_NAME, local_files_only=True)
        except OSError:  # first run: download it
            _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed(texts: list[str]) -> np.ndarray:
    """Unit-length vectors, so a dot product is cosine similarity."""
    return get_model().encode(texts, normalize_embeddings=True, convert_to_numpy=True)


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens for BM25, without stopwords. Keeps tickers like 'btc'."""
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


def document_text(article: dict) -> str:
    summary = article.get("text") or article.get("summary") or ""
    return f"{article['title']}. {summary}".strip()


def build_index() -> int:
    articles = json.loads(ARTICLES_PATH.read_text(encoding="utf-8"))
    docs = []
    for a in articles:
        text = document_text(a)
        docs.append({
            "title": a["title"],
            "source": a["source"],
            "url": a["url"],
            "published": a["published"],
            "text": text,
            "tokens": tokenize(text),
        })

    vectors = embed([d["text"] for d in docs]) if docs else np.zeros((0, 384), dtype=np.float32)
    np.save(EMBEDDINGS_PATH, vectors.astype(np.float32))
    INDEX_PATH.write_text(
        json.dumps({
            "built_at": datetime.now(timezone.utc).isoformat(),
            "model": MODEL_NAME,
            "documents": docs,
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return len(docs)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    n = build_index()
    print(f"Indexed {n} articles -> data/index.json, data/embeddings.npy")


if __name__ == "__main__":
    main()
