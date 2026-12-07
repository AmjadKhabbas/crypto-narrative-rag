"""One-time import of the old JSON files into data/news.db.

Reads articles.json and prices.json, and reuses the vectors in index.json +
embeddings.npy (matched by URL) so nothing has to be re-embedded. Safe to run
again: articles and prices already stored are skipped or overwritten with the
same values. The JSON files are left in place.

Usage:
    python migrate_json.py                 # from data/
    python migrate_json.py --from some/dir
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

import store
from index import MODEL_NAME


def migrate(conn, src: Path) -> dict[str, int]:
    """Import articles, embeddings and prices from the JSON files in src."""
    counts = {"articles": 0, "embeddings": 0, "prices": 0}

    articles_path = src / "articles.json"
    if articles_path.exists():
        articles = json.loads(articles_path.read_text(encoding="utf-8"))
        counts["articles"] = store.add_articles(conn, articles)

    index_path, vectors_path = src / "index.json", src / "embeddings.npy"
    if index_path.exists() and vectors_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        if index.get("model", MODEL_NAME) == MODEL_NAME:
            by_key = {store.normalize_url(d["url"]): v
                      for d, v in zip(index["documents"], np.load(vectors_path), strict=True)}
            missing = conn.execute("SELECT id, url_key FROM articles WHERE embedding IS NULL").fetchall()
            found = [(r["id"], by_key[r["url_key"]]) for r in missing if r["url_key"] in by_key]
            if found:
                ids, vectors = zip(*found, strict=True)
                store.set_embeddings(conn, list(ids), np.vstack(vectors), MODEL_NAME)
            counts["embeddings"] = len(found)

    prices_path = src / "prices.json"
    if prices_path.exists():
        prices = json.loads(prices_path.read_text(encoding="utf-8"))
        for coin, rows in prices.get("coins", {}).items():
            points = [(datetime.fromisoformat(r["time"]), r["price_usd"]) for r in rows if "time" in r]
            daily = [(t.date().isoformat(), p) for t, p in points if (t.hour, t.minute) == (0, 0)]
            counts["prices"] += store.upsert_prices(conn, coin, daily)
            if points and (points[-1][0].hour, points[-1][0].minute) != (0, 0):
                store.set_latest_price(conn, coin, *points[-1])
        if prices.get("fetched_at") and not store.get_meta(conn, "prices_fetched_at"):
            with conn:
                store.set_meta(conn, "prices_fetched_at", prices["fetched_at"])
    return counts


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--from", dest="src", type=Path, default=store.DB_PATH.parent,
                        help="folder with articles.json, prices.json, index.json, embeddings.npy")
    args = parser.parse_args()
    conn = store.connect()
    counts = migrate(conn, args.src)
    print(f"Imported {counts['articles']} new articles, {counts['embeddings']} embeddings, "
          f"{counts['prices']} daily prices into {store.DB_PATH}")
    print(f"{store.article_count(conn)} articles stored; "
          f"{len(store.articles_without_embedding(conn))} still need `python index.py`.")


if __name__ == "__main__":
    main()
