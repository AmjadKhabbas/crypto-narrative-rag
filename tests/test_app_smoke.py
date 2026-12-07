"""Smoke tests for the Streamlit UI: load app.py with Streamlit's AppTest and fail on any
exception shown in the page (bad widget arguments, layout errors, chart errors).

No network, no API key, no embedding model: the fake week in conftest.py stubs the
embedding search and both Claude calls. The rest of answer() runs for real.
"""

from __future__ import annotations

import base64
import json
import re
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from answer import FALLBACK_WARNING

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = 60  # first run imports pandas and plotly


def _assert_clean(at: AppTest) -> None:
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def _ask_example(at: AppTest) -> AppTest:
    next(b for b in at.button if b.label.startswith("What's driving crypto")).click().run()
    return at


def test_app_loads_without_errors(fake_env):
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    _assert_clean(at)
    assert len(at.tabs) == 3
    assert at.date_input[0].value  # the date range widget rendered


def test_asking_an_example_renders_answer(fake_env):
    at = _ask_example(AppTest.from_file(APP, default_timeout=TIMEOUT).run())
    _assert_clean(at)
    result = at.session_state["result"]
    assert result["structured"] is not None
    assert result["warnings"] == []


def _values(v) -> list:
    """Plotly may send numeric arrays as base64 typed arrays."""
    if isinstance(v, dict) and "bdata" in v:
        return np.frombuffer(base64.b64decode(v["bdata"]), dtype=v["dtype"]).tolist()
    return list(v)


def _html(at: AppTest) -> str:
    return "\n".join(h.value for h in at.get("html"))


def test_hero_shows_the_week_from_real_prices(fake_env):
    at = AppTest.from_file(APP, default_timeout=TIMEOUT).run()
    page = _html(at)
    assert "This week" in page and "3 articles" in page
    assert "Bitcoin" in page and "Ether" in page
    assert "Timing is shown, not proven cause." in page


def test_answer_shows_timeline_checks_and_selected_day(fake_env):
    at = _ask_example(AppTest.from_file(APP, default_timeout=TIMEOUT).run())
    _assert_clean(at)
    page = _html(at)
    assert "How this answer was checked" in page
    assert page.count('class="cnr-day') >= 4          # three answered days + the gap day
    assert "Selected on chart" in page and "Biggest BTC fall" in page
    # The default selection is the biggest BTC down day.
    rid = at.session_state["answer_id"]
    assert at.session_state[f"day_pick_{rid}"] == fake_env.day(3)


def test_day_markers_sit_on_the_btc_line(fake_env):
    at = _ask_example(AppTest.from_file(APP, default_timeout=TIMEOUT).run())
    spec = json.loads(at.get("plotly_chart")[0].proto.spec)
    traces = {t.get("name"): t for t in spec["data"]}
    btc, days = traces["BTC"], traces["Days"]

    def secs(x: str) -> float:  # Plotly writes some times without a zone; they are UTC
        t = datetime.fromisoformat(x)
        return (t if t.tzinfo else t.replace(tzinfo=UTC)).timestamp()

    bx = [secs(x) for x in _values(btc["x"])]
    by = _values(btc["y"])
    day_y = _values(days["y"])
    for x, y in zip(_values(days["x"]), day_y, strict=True):
        assert y == pytest.approx(float(np.interp(secs(x), bx, by)), abs=1e-6)
    assert len(set(day_y)) == len(day_y)  # not all clamped to one end of the line


def test_picking_another_day_moves_the_selection(fake_env):
    at = _ask_example(AppTest.from_file(APP, default_timeout=TIMEOUT).run())
    rid = at.session_state["answer_id"]
    at.session_state[f"day_pick_{rid}"] = fake_env.day(1)
    at.run()
    _assert_clean(at)
    page = _html(at)
    cards = re.findall(r'<div class="(cnr-day[^"]*)">(.*?)(?=<div class="cnr-day[ "]|$)', page, re.S)
    selected_cards = [body for classes, body in cards if "selected" in classes.split()]
    assert len(selected_cards) == 1 and "ETF outflows" in selected_cards[0]


def test_sources_link_and_other_tabs_render(fake_env):
    at = _ask_example(AppTest.from_file(APP, default_timeout=TIMEOUT).run())
    at.button(key="to_sources").click().run()
    _assert_clean(at)
    assert at.session_state["main_tab"] == "Sources"
    assert "articles retrieved for" in _html(at)

    at.session_state["main_tab"] = "Market"
    at.run()
    _assert_clean(at)
    assert "cnr-price" in _html(at)


def test_plain_text_fallback_renders(fake_env):
    fake_env.structured_replies = [fake_env.reply("not json"), fake_env.reply("still not json")]
    at = _ask_example(AppTest.from_file(APP, default_timeout=TIMEOUT).run())
    _assert_clean(at)
    result = at.session_state["result"]
    assert result["structured"] is None and FALLBACK_WARNING in result["warnings"]
    assert any("ETF outflows" in m.value for m in at.markdown)


def test_no_coverage_answer_renders(fake_env, monkeypatch):
    import answer as answer_mod

    monkeypatch.setattr(answer_mod, "retrieve", lambda *a, **k: [])
    at = _ask_example(AppTest.from_file(APP, default_timeout=TIMEOUT).run())
    _assert_clean(at)
    assert at.session_state["result"]["model"] is None
