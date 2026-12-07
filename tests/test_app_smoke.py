"""Smoke tests for the Streamlit UI: load app.py with Streamlit's AppTest and fail on any
exception shown in the page (bad widget arguments, layout errors, chart errors).

No network, no API key, no embedding model: the fake week in conftest.py stubs the
embedding search and both Claude calls. The rest of answer() runs for real.
"""

from __future__ import annotations

from pathlib import Path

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
