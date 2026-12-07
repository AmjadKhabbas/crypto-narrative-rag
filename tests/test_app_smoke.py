"""Smoke tests for the Streamlit UI: load app.py with Streamlit's AppTest and fail on any
exception shown in the page (bad widget arguments, layout errors, chart errors).

No network, no API key, no embedding model: the index and prices are small fakes, the
embedding search (answer.retrieve) and the Claude call (answer.call_claude) are stubbed.
The rest of answer() runs for real (price moves, coverage gaps, citation checks).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, time, timedelta
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

import answer as answer_mod
import retrieve

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = 60  # first run imports pandas and plotly


def _articles(today):
    out = []
    for i, (source, title) in enumerate([
        ("CoinDesk", "Bitcoin slips as ETF outflows continue"),
        ("Cointelegraph", "Ether holds $3,000 while staking deposits rise"),
        ("Decrypt", "Trump Media adds bitcoin to its treasury"),
    ]):
        published = datetime.combine(today - timedelta(days=i + 1), time(14, 30), UTC)
        out.append({
            "title": title, "source": source, "url": f"https://example.com/{i}",
            "published": published.isoformat(), "published_dt": published,
            "text": f"{title}. Body text for the test.",
        })
    return out


def _prices(today):
    coins = {}
    for coin, base in [("BTC", 90_000.0), ("ETH", 3_000.0)]:
        rows = []
        for i in range(8, -1, -1):
            day = today - timedelta(days=i)
            t = datetime.combine(day, time.min, UTC)
            rows.append({"time": t.isoformat(), "date": day.isoformat(),
                         "price_usd": base * (1 + 0.01 * ((i % 3) - 1))})
        coins[coin] = rows
    return {"fetched_at": datetime.now(UTC).isoformat(), "coins": coins}


@pytest.fixture
def fake_data(tmp_path, monkeypatch):
    today = datetime.now(UTC).date()
    docs = _articles(today)
    monkeypatch.setattr(retrieve, "_index", (docs, np.zeros((len(docs), 384), dtype=np.float32)))

    prices_path = tmp_path / "prices.json"
    prices_path.write_text(json.dumps(_prices(today)), encoding="utf-8")
    monkeypatch.setattr(answer_mod, "PRICES_PATH", prices_path)

    def fake_retrieve(question, k=8, date_from=None, date_to=None):
        return [{"title": d["title"], "source": d["source"], "url": d["url"],
                 "date": d["published"], "text": d["text"], "raw_sim": 0.62 - 0.1 * i,
                 "score": 0.03 - 0.005 * i} for i, d in enumerate(docs)]

    def fake_claude(prompt):
        return ("BTC fell over the same days as reports of ETF outflows [1]. "
                "Trump Media added bitcoin to its treasury [3].", False)

    monkeypatch.setattr(answer_mod, "retrieve", fake_retrieve)
    monkeypatch.setattr(answer_mod, "call_claude", fake_claude)
    return docs


def _assert_clean(at: AppTest) -> None:
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def test_app_loads_without_errors(fake_data):
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    _assert_clean(at)
    assert len(at.tabs) == 3
    assert at.date_input[0].value  # the date range widget rendered


def test_asking_an_example_renders_answer(fake_data):
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    example = next(b for b in at.button if b.label.startswith("What's driving crypto"))
    example.click().run()
    _assert_clean(at)

    result = at.session_state["result"]
    assert result["model"] is not None
    assert [c["n"] for c in result["citations"]] == [1, 3]
    assert result["warnings"] == []
    assert any("ETF outflows" in m.value for m in at.markdown)


def test_no_coverage_answer_renders(fake_data, monkeypatch):
    monkeypatch.setattr(answer_mod, "retrieve", lambda *a, **k: [])
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    next(b for b in at.button if b.label.startswith("What's driving crypto")).click().run()
    _assert_clean(at)
    assert at.session_state["result"]["model"] is None
