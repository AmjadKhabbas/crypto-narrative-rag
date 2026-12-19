"""The frozen eval data in evals/fixtures/ loads and matches the eval questions."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

import answer
import retrieve

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def run_evals(monkeypatch):
    # Remember the real settings so use_fixtures() is undone after the test.
    for module, name in ((retrieve, "INDEX_JSON"), (retrieve, "_index"), (retrieve, "_index_key"),
                         (answer, "PRICES_JSON")):
        monkeypatch.setattr(module, name, getattr(module, name))
    spec = importlib.util.spec_from_file_location("run_evals", ROOT / "evals" / "run_evals.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.use_fixtures(module.FIXTURES_DIR)
    return module


def test_fixture_files_exist():
    for name in ("articles.json", "index.json", "embeddings.npy", "prices.json"):
        assert (ROOT / "evals" / "fixtures" / name).is_file(), name


def test_fixtures_load_and_agree(run_evals):
    docs, vectors = retrieve.load_index()
    assert len(docs) == len(vectors) > 0
    assert run_evals.index_window() == ("2026-12-02", "2026-12-05")
    prices = answer.load_prices()
    assert {"BTC", "ETH"} <= set(prices["coins"])


def test_every_expected_article_is_in_the_fixtures(run_evals):
    docs, _ = retrieve.load_index()
    urls = {d["url"] for d in docs}
    questions = json.loads((ROOT / "evals" / "questions.json").read_text(encoding="utf-8"))
    expected = {u for q in questions for u in q["expected_urls"]}
    assert expected and expected <= urls


def test_agent_fixture_database_loads(monkeypatch):
    import store

    db = ROOT / "evals" / "fixtures" / "agent.db"
    monkeypatch.setattr(store, "DB_PATH", db)
    monkeypatch.setattr(retrieve, "INDEX_JSON", None)
    monkeypatch.setattr(retrieve, "_index", None)
    monkeypatch.setattr(retrieve, "_index_key", None)
    monkeypatch.setattr(answer, "PRICES_JSON", None)
    docs, vectors = retrieve.load_index()
    assert len(docs) == len(vectors) == 117
    assert min(d["published"][:10] for d in docs) == "2026-12-02"
    prices = answer.load_prices()["coins"]
    assert {c: (rows[0]["date"], len(rows) >= 365) for c, rows in prices.items()} == {
        "BTC": ("2025-12-08", True), "ETH": ("2025-12-08", True)}
    questions = json.loads((ROOT / "evals" / "agent_questions.json").read_text(encoding="utf-8"))
    urls = {d["url"] for d in docs}
    original = ["last-week", "week-so-far", "find-event", "long-range", "prices-only", "single-day",
                "causal-trap", "since", "step-cap", "no-coverage"]
    assert [q["id"] for q in questions[:10]] == original  # new cases are only ever appended
    assert all(u in urls for q in questions for u in q.get("cite_any", []))


def test_reading_the_fixture_databases_does_not_change_them(monkeypatch):
    import hashlib

    import store

    db = ROOT / "evals" / "fixtures" / "agent.db"
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    store.connect(db).close()
    monkeypatch.setattr(store, "DB_PATH", db)
    monkeypatch.setattr(retrieve, "INDEX_JSON", None)
    monkeypatch.setattr(retrieve, "_index", None)
    monkeypatch.setattr(retrieve, "_index_key", None)
    monkeypatch.setattr(answer, "PRICES_JSON", None)
    retrieve.load_index()
    answer.load_prices()
    assert hashlib.sha256(db.read_bytes()).hexdigest() == before
