"""SQLite store: deduplication, coins, embeddings and prices. Uses a temporary database."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np

import index
import store


def article(url: str, title: str, published: str = "2026-12-03T10:00:00+00:00", **extra) -> dict:
    return {"url": url, "title": title, "published": published, "source": "CoinDesk",
            "text": extra.pop("text", "Some text."), **extra}


def titles(conn) -> list[str]:
    return [r["title"] for r in conn.execute("SELECT title FROM articles ORDER BY id")]


def test_adding_the_same_articles_twice_adds_nothing(db):
    items = [article("https://x.com/a", "Bitcoin falls"), article("https://x.com/b", "Ether rises")]
    assert store.add_articles(db, items) == 2
    assert store.add_articles(db, items) == 0
    assert store.article_count(db) == 2


def test_same_url_with_tracking_parameters_is_a_duplicate(db):
    store.add_articles(db, [article("https://x.com/a?utm_source=rss", "First title")])
    assert store.add_articles(db, [article("https://X.com/a/", "A completely different title")]) == 0


def test_near_identical_title_nearby_is_a_duplicate_first_copy_wins(db):
    store.add_articles(db, [article("https://coindesk.com/1", "Bitcoin falls below $45,000 as fear spikes")])
    store.add_articles(db, [article("https://decrypt.co/2", "Bitcoin Falls Below $45,000 as Fear Spikes!",
                                    published="2026-12-04T09:00:00+00:00")])
    assert titles(db) == ["Bitcoin falls below $45,000 as fear spikes"]


def test_same_title_months_apart_is_kept(db):
    store.add_articles(db, [article("https://x.com/1", "Bitcoin daily market wrap")])
    store.add_articles(db, [article("https://x.com/2", "Bitcoin daily market wrap",
                                    published="2027-03-03T10:00:00+00:00")])
    assert store.article_count(db) == 2


def test_related_but_different_stories_are_kept(db):
    store.add_articles(db, [article("https://x.com/1", "Bitcoin falls below $50,000"),
                            article("https://x.com/2", "Bitcoin adds to plunge, falling under $46,000"),
                            article("https://x.com/3", "Ether ETF sees record outflows")])
    assert store.article_count(db) == 3


def test_published_time_is_stored_in_utc(db):
    store.add_articles(db, [article("https://x.com/1", "A", published="2026-12-03T22:30:00-05:00")])
    assert db.execute("SELECT published_at FROM articles").fetchone()[0] == "2026-12-04T03:30:00+00:00"


def test_coins_mentioned():
    assert store.coins_mentioned("Bitcoin slips", "BTC and Ethereum") == ["BTC", "ETH"]
    assert store.coins_mentioned("Ether ETF outflows") == ["ETH"]
    assert store.coins_mentioned("Solana rallies", "Something else entirely") == []
    assert store.coins_mentioned("ETHZurich study on bitcoiners") == []  # whole words only


def test_coins_are_stored_with_the_article(db):
    store.add_articles(db, [article("https://x.com/1", "Bitcoin and ether slide", text="Both fell.")])
    docs, _ = store.load_articles(db)
    assert docs == []  # not embedded yet, so not searchable
    assert db.execute("SELECT coins FROM articles").fetchone()[0] == '["BTC", "ETH"]'


def test_embed_new_only_embeds_articles_without_a_vector(db, monkeypatch):
    calls = []

    def fake_embed(texts):
        calls.append(list(texts))
        return np.ones((len(texts), store.EMBEDDING_DIM), dtype=np.float32)

    monkeypatch.setattr(index, "embed", fake_embed)
    store.add_articles(db, [article("https://x.com/1", "Bitcoin falls", text="Body one.")])
    assert index.embed_new(db) == 1
    assert calls == [["Bitcoin falls. Body one."]]

    store.add_articles(db, [article("https://x.com/2", "Ether rises")])
    assert index.embed_new(db) == 1 and len(calls[-1]) == 1  # only the new one
    assert index.embed_new(db) == 0 and len(calls) == 2      # nothing new: no model call

    docs, vectors = store.load_articles(db)
    assert sorted(d["title"] for d in docs) == ["Bitcoin falls", "Ether rises"] and vectors.shape == (2, 384)


def test_embed_new_rebuilds_when_the_model_changed(db, monkeypatch):
    monkeypatch.setattr(index, "embed", lambda t: np.ones((len(t), store.EMBEDDING_DIM)))
    store.add_articles(db, [article("https://x.com/1", "A"), article("https://x.com/2", "B")])
    index.embed_new(db)
    store.set_meta(db, "embedding_model", "some-older-model")
    assert index.embed_new(db) == 2
    assert store.get_meta(db, "embedding_model") == index.MODEL_NAME


def test_prices_upsert_and_load_with_latest_point(db):
    store.upsert_prices(db, "BTC", [("2026-12-01", 100.0), ("2026-12-02", 110.0)])
    store.upsert_prices(db, "BTC", [("2026-12-02", 111.0), ("2026-12-03", 120.0)])  # re-fetch overlaps
    store.set_latest_price(db, "BTC", datetime(2026, 12, 3, 7, 30, tzinfo=UTC), 125.0)
    points = store.load_prices(db)["coins"]["BTC"]
    assert [(p["date"], p["price_usd"]) for p in points] == [
        ("2026-12-01", 100.0), ("2026-12-02", 111.0), ("2026-12-03", 120.0), ("2026-12-03", 125.0)]
    assert points[0]["time"] == "2026-12-01T00:00:00+00:00"
    assert points[-1]["time"] == "2026-12-03T07:30:00+00:00"
    assert store.last_price_date(db, "BTC").isoformat() == "2026-12-03"
    assert store.last_price_date(db, "ETH") is None


def test_stale_latest_point_is_not_appended(db):
    store.set_latest_price(db, "ETH", datetime(2026, 12, 1, 12, 0, tzinfo=UTC), 1.0)
    store.upsert_prices(db, "ETH", [("2026-12-02", 2.0)])
    assert [p["price_usd"] for p in store.load_prices(db)["coins"]["ETH"]] == [2.0]
