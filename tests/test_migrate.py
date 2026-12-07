"""migrate_json.py imports the old JSON files; the database then searches exactly like
the JSON index did. Uses the frozen eval fixtures as the "old" data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import answer
import index
import retrieve
import store
from migrate_json import migrate

FIXTURES = Path(__file__).resolve().parent.parent / "evals" / "fixtures"


def test_migration_imports_everything_and_reuses_embeddings(db, monkeypatch):
    def no_model(texts):
        raise AssertionError("migration must reuse the stored vectors")
    monkeypatch.setattr(index, "embed", no_model)

    counts = migrate(db, FIXTURES)
    assert counts["articles"] == store.article_count(db) > 0
    assert counts["embeddings"] == counts["articles"]
    assert store.articles_without_embedding(db) == []
    assert index.embed_new(db) == 0
    assert counts["prices"] > 0

    again = migrate(db, FIXTURES)
    assert again["articles"] == 0 and again["embeddings"] == 0


def test_migrated_prices_match_the_json(db, monkeypatch):
    migrate(db, FIXTURES)
    from_db = answer.load_prices()
    monkeypatch.setattr(answer, "PRICES_JSON", FIXTURES / "prices.json")
    from_json = answer.load_prices()
    for coin, rows in from_json["coins"].items():
        assert [(r["time"], r["price_usd"]) for r in from_db["coins"][coin]] == \
               [(r["time"], r["price_usd"]) for r in rows]
    assert from_db["fetched_at"] == from_json["fetched_at"]


@pytest.mark.parametrize("method", retrieve.METHODS)
def test_database_and_json_index_give_the_same_results(db, monkeypatch, method):
    migrate(db, FIXTURES)
    db_docs, db_vectors = retrieve.load_index()

    monkeypatch.setattr(retrieve, "INDEX_JSON", (FIXTURES / "index.json", FIXTURES / "embeddings.npy"))
    json_docs, json_vectors = retrieve.load_index()
    assert retrieve._index_key[0][0].endswith("index.json")  # really reloaded from JSON

    by_url = {d["url"]: (d, v) for d, v in zip(json_docs, json_vectors, strict=True)}
    assert len(db_docs) == len(json_docs)
    for d, v in zip(db_docs, db_vectors, strict=True):
        jd, jv = by_url[d["url"]]
        assert (d["title"], d["text"], d["tokens"], d["published"]) == \
               (jd["title"], jd["text"], jd["tokens"], jd["published"])
        assert np.array_equal(v, jv)

    query = json_vectors[3]  # any fixed query vector: no embedding model in the tests
    monkeypatch.setattr(retrieve, "embed", lambda texts: np.array([query]))
    window = {"date_from": "2026-12-03", "date_to": "2026-12-05"}
    from_json = retrieve.retrieve("bitcoin ETF outflows", k=8, method=method, **window)
    monkeypatch.setattr(retrieve, "INDEX_JSON", None)
    from_db = retrieve.retrieve("bitcoin ETF outflows", k=8, method=method, **window)
    assert [r["url"] for r in from_db] == [r["url"] for r in from_json]
    assert [r["score"] for r in from_db] == [r["score"] for r in from_json]
