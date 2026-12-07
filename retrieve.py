"""Search the article index, with a small recency boost.

Methods (date filter always runs first):
    rrf     (default) reciprocal rank fusion of the vector and BM25 rankings:
            1/(60 + vector_rank) + 1/(60 + bm25_rank)
    minmax  0.5 * vector + 0.5 * bm25, each min-max scaled to 0..1 over the candidates
    vector  cosine similarity only

recency = RECENCY_WEIGHT * best_possible_score * 0.5 ** (age_days / RECENCY_HALF_LIFE_DAYS)
so the boost is at most 10% of the method's top score, whatever its scale.

Every result also carries raw_sim, the unnormalized cosine similarity (-1..1).

Usage:
    python retrieve.py "why is bitcoin down"
    python retrieve.py --method minmax -k 10 --from 2026-12-03 --to 2026-12-05 "ethereum ETF"
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, date, datetime, time
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

import store
from index import document_text, embed, tokenize

VECTOR_WEIGHT = 0.5
BM25_WEIGHT = 0.5
RRF_K = 60
RECENCY_WEIGHT = 0.1          # boost of up to 10% of the best possible score
RECENCY_HALF_LIFE_DAYS = 3.0  # a 3-day-old article gets half the boost
METHODS = ("rrf", "minmax", "vector")

# Set to (index.json, embeddings.npy) to search a frozen JSON snapshot instead of
# the database (the evals use evals/fixtures/ this way). None: data/news.db.
INDEX_JSON: tuple[Path, Path] | None = None

_index = None      # (docs, vectors)
_index_key = None  # what _index was loaded from; None means it was set directly (tests)


def _source_key():
    paths = INDEX_JSON or (store.DB_PATH,)
    return tuple((str(p), p.stat().st_mtime_ns if p.exists() else None) for p in paths)


def _load_json(index_path: Path, embeddings_path: Path):
    if not index_path.exists():
        raise SystemExit(f"No index at {index_path}.")
    docs = json.loads(index_path.read_text(encoding="utf-8"))["documents"]
    for d in docs:  # the JSON snapshot predates coin tags
        d.setdefault("coins", store.coins_mentioned(d["text"]))
    return docs, np.load(embeddings_path)


def _load_db():
    if not store.DB_PATH.exists():
        raise SystemExit("No database found. Run `python ingest.py` then `python index.py` "
                         "(or `python migrate_json.py` once, to import the old JSON files).")
    conn = store.connect()
    try:
        docs, vectors = store.load_articles(conn)
    finally:
        conn.close()
    for d in docs:
        d["text"] = document_text(d)
        d["tokens"] = tokenize(d["text"])
    return docs, vectors


def load_index():
    """Documents and embeddings, loaded once and reloaded when the database changes
    (ingest runs while the app is open). BM25 is rebuilt from the tokens per query."""
    global _index, _index_key
    if _index is not None and (_index_key is None or _index_key == _source_key()):
        return _index
    key = _source_key()
    docs, vectors = _load_json(*INDEX_JSON) if INDEX_JSON else _load_db()
    if len(docs) != len(vectors):
        raise SystemExit("Documents and embeddings disagree. Run `python index.py --rebuild`.")
    for d in docs:
        d["published_dt"] = datetime.fromisoformat(d["published"])
    _index, _index_key = (docs, vectors), key
    return _index


def _to_datetime(value, end_of_day: bool) -> datetime | None:
    """Accept None, 'YYYY-MM-DD', an ISO datetime string, a date or a datetime (UTC assumed)."""
    if value is None:
        return None
    if isinstance(value, str):
        value = date.fromisoformat(value) if len(value) == 10 else datetime.fromisoformat(value)
    if not isinstance(value, datetime):  # a plain date covers that whole day
        value = datetime.combine(value, time.max if end_of_day else time.min)
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def _min_max(scores: np.ndarray) -> np.ndarray:
    span = scores.max() - scores.min()
    return (scores - scores.min()) / span if span > 0 else np.zeros_like(scores)


def _ranks(scores: np.ndarray) -> np.ndarray:
    """1-based rank of each score, best first."""
    ranks = np.empty(len(scores), dtype=int)
    ranks[np.argsort(-scores, kind="stable")] = np.arange(1, len(scores) + 1)
    return ranks


def rrf_fuse(*score_lists: np.ndarray, k: int = RRF_K) -> np.ndarray:
    """Reciprocal rank fusion: sum of 1 / (k + rank) over each score list (rank 1 = best).

    Uses ranks only, so lists on different scales (cosine, BM25) need no normalizing.
    """
    return sum(1 / (k + _ranks(np.asarray(s))) for s in score_lists)


def filter_by_date(docs: list[dict], start: datetime | None, end: datetime | None,
                   coin: str | None = None) -> list[int]:
    """Indices of docs published within [start, end] (None means unbounded), and if a
    coin is given, only articles that mention it."""
    return [
        i for i, d in enumerate(docs)
        if (start is None or d["published_dt"] >= start)
        and (end is None or d["published_dt"] <= end)
        and (coin is None or coin in d.get("coins", ()))
    ]


def retrieve(
    query: str, k: int = 6, date_from=None, date_to=None, method: str = "rrf", coin: str | None = None
) -> list[dict]:
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, not {method!r}")
    docs, vectors = load_index()
    start = _to_datetime(date_from, end_of_day=False)
    end = _to_datetime(date_to, end_of_day=True)

    # 1. Date filter first, so normalization and ranking only see eligible articles.
    keep = filter_by_date(docs, start, end, coin)
    if not keep:
        return []

    # 2. Raw vector (cosine) and BM25 scores over the candidates.
    query_vec = embed([query])[0]
    vector_scores = vectors[keep] @ query_vec
    bm25 = BM25Okapi([docs[i]["tokens"] for i in keep])
    bm25_scores = np.asarray(bm25.get_scores(tokenize(query)))

    # 3. Recency boost, measured from the end of the window (or now).
    reference = min(end, datetime.now(UTC)) if end else datetime.now(UTC)
    ages = np.array([max((reference - docs[i]["published_dt"]).total_seconds() / 86400, 0) for i in keep])
    decay = 0.5 ** (ages / RECENCY_HALF_LIFE_DAYS)

    # 4. Combine according to the method.
    if method == "rrf":
        base = rrf_fuse(vector_scores, bm25_scores)
        best_possible = 2 / (RRF_K + 1)
    elif method == "minmax":
        base = VECTOR_WEIGHT * _min_max(vector_scores) + BM25_WEIGHT * _min_max(bm25_scores)
        best_possible = VECTOR_WEIGHT + BM25_WEIGHT
    else:  # vector
        base = vector_scores
        best_possible = 1.0
    scores = base + RECENCY_WEIGHT * best_possible * decay

    results = []
    for j in np.argsort(-scores)[:k]:
        d = docs[keep[j]]
        results.append({
            "title": d["title"],
            "source": d["source"],
            "url": d["url"],
            "date": d["published"],
            "score": round(float(scores[j]), 5),
            "raw_sim": round(float(vector_scores[j]), 4),
            "text": d["text"],
        })
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Search recent crypto news.")
    parser.add_argument("query")
    parser.add_argument("-k", type=int, default=6)
    parser.add_argument("--from", dest="date_from", help="YYYY-MM-DD, inclusive")
    parser.add_argument("--to", dest="date_to", help="YYYY-MM-DD, inclusive")
    parser.add_argument("--method", choices=METHODS, default="rrf")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # titles contain curly quotes and emoji

    results = retrieve(
        args.query, k=args.k, date_from=args.date_from, date_to=args.date_to, method=args.method
    )
    if not results:
        print("No articles in that date range.")
    for i, r in enumerate(results, 1):
        print(f"{i}. [score {r['score']:.4f} | sim {r['raw_sim']:.3f}] {r['title']}")
        print(f"   {r['source']} | {r['date'][:16].replace('T', ' ')} UTC | {r['url']}")


if __name__ == "__main__":
    main()
