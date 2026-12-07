"""Embed articles in data/news.db that have no embedding yet.

Each article is one document (title + text); they are short, so no chunking. Vectors
are stored with the article; BM25 tokens are rebuilt from the text when the index
loads (retrieve.py), so only new articles cost anything here.

Usage:
    python index.py             # embed new articles only
    python index.py --rebuild   # re-embed everything (also automatic if the model changed)
"""

from __future__ import annotations

import argparse
import re
import sys

import numpy as np

import store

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


def embed_new(conn, rebuild: bool = False) -> int:
    """Embed every article without a vector; returns how many were embedded."""
    stored_model = store.get_meta(conn, "embedding_model")
    if rebuild or (stored_model and stored_model != MODEL_NAME):
        store.clear_embeddings(conn)
    rows = store.articles_without_embedding(conn)
    if not rows:
        return 0
    vectors = embed([document_text(dict(r)) for r in rows])
    store.set_embeddings(conn, [r["id"] for r in rows], np.asarray(vectors), MODEL_NAME)
    return len(rows)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rebuild", action="store_true", help="re-embed every article")
    args = parser.parse_args()
    conn = store.connect()
    n = embed_new(conn, rebuild=args.rebuild)
    print(f"Embedded {n} new articles; {store.article_count(conn)} in {store.DB_PATH.name}")


if __name__ == "__main__":
    main()
