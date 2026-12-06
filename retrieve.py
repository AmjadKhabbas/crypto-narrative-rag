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
from datetime import date, datetime, time, timezone

import numpy as np
from rank_bm25 import BM25Okapi

from index import EMBEDDINGS_PATH, INDEX_PATH, embed, tokenize

VECTOR_WEIGHT = 0.5
BM25_WEIGHT = 0.5
RRF_K = 60
RECENCY_WEIGHT = 0.1          # boost of up to 10% of the best possible score
RECENCY_HALF_LIFE_DAYS = 3.0  # a 3-day-old article gets half the boost
METHODS = ("rrf", "minmax", "vector")

_index = None


def load_index():
    """Load documents and embeddings once; rebuild BM25 from the saved tokens."""
    global _index
    if _index is None:
        if not INDEX_PATH.exists():
            raise SystemExit("No index found. Run `python ingest.py` then `python index.py`.")
        data = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
        docs = data["documents"]
        vectors = np.load(EMBEDDINGS_PATH)
        if len(docs) != len(vectors):
            raise SystemExit("index.json and embeddings.npy disagree. Run `python index.py` again.")
        for d in docs:
            d["published_dt"] = datetime.fromisoformat(d["published"])
        _index = (docs, vectors)
    return _index


def _to_datetime(value, end_of_day: bool) -> datetime | None:
    """Accept None, 'YYYY-MM-DD', an ISO datetime string, a date or a datetime (UTC assumed)."""
    if value is None:
        return None
    if isinstance(value, str):
        value = date.fromisoformat(value) if len(value) == 10 else datetime.fromisoformat(value)
    if not isinstance(value, datetime):  # a plain date covers that whole day
        value = datetime.combine(value, time.max if end_of_day else time.min)
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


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


def filter_by_date(docs: list[dict], start: datetime | None, end: datetime | None) -> list[int]:
    """Indices of docs published within [start, end]; None means unbounded."""
    return [
        i for i, d in enumerate(docs)
        if (start is None or d["published_dt"] >= start)
        and (end is None or d["published_dt"] <= end)
    ]


def retrieve(
    query: str, k: int = 6, date_from=None, date_to=None, method: str = "rrf"
) -> list[dict]:
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, not {method!r}")
    docs, vectors = load_index()
    start = _to_datetime(date_from, end_of_day=False)
    end = _to_datetime(date_to, end_of_day=True)

    # 1. Date filter first, so normalization and ranking only see eligible articles.
    keep = filter_by_date(docs, start, end)
    if not keep:
        return []

    # 2. Raw vector (cosine) and BM25 scores over the candidates.
    query_vec = embed([query])[0]
    vector_scores = vectors[keep] @ query_vec
    bm25 = BM25Okapi([docs[i]["tokens"] for i in keep])
    bm25_scores = np.asarray(bm25.get_scores(tokenize(query)))

    # 3. Recency boost, measured from the end of the window (or now).
    reference = min(end, datetime.now(timezone.utc)) if end else datetime.now(timezone.utc)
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
