"""The frozen eval data in evals/fixtures/ loads and matches the eval questions."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

import answer
import index
import retrieve

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def run_evals(monkeypatch):
    # Remember the real paths so use_data() is undone after the test.
    for module, name in ((index, "INDEX_PATH"), (index, "EMBEDDINGS_PATH"), (retrieve, "INDEX_PATH"),
                         (retrieve, "EMBEDDINGS_PATH"), (answer, "PRICES_PATH"), (retrieve, "_index")):
        monkeypatch.setattr(module, name, getattr(module, name))
    spec = importlib.util.spec_from_file_location("run_evals", ROOT / "evals" / "run_evals.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.use_data(module.FIXTURES_DIR)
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
