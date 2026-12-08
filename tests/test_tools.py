"""The agent's tools over the fake week (conftest.fake_env). No network, no model."""

from __future__ import annotations

from datetime import timedelta

import pytest

import tools
from tools import ToolContext, run_tool


@pytest.fixture
def ctx(fake_env):
    return ToolContext(today=fake_env.today,
                       default_range=(fake_env.today - timedelta(days=7), fake_env.today))


def run(ctx, name, **args):
    result, summary, ok = run_tool(ctx, name, args)
    assert ok, result
    return result, summary


def test_resolve_time_sets_the_range(ctx, fake_env):
    result, summary = run(ctx, "resolve_time", text="what happened yesterday?")
    assert result["found"] and result["date_from"] == fake_env.day(1) == result["date_to"]
    assert ctx.time_range.phrase == "yesterday" and "(yesterday)" in summary


def test_resolve_time_without_a_phrase_returns_the_default(ctx):
    result, summary = run(ctx, "resolve_time", text="what is staking?")
    assert not result["found"] and ctx.time_range is None and summary.startswith("no time phrase")


def test_search_news_numbers_articles_stably(ctx, fake_env):
    args = dict(query="bitcoin ETF outflows", date_from=fake_env.day(7), date_to=fake_env.day(0), coin="ANY")
    first, summary = run(ctx, "search_news", **args)
    assert [a["n"] for a in first["articles"]] == [1, 2, 3] and summary == "3 articles on 3 days"
    assert first["articles"][0]["title"] == "Bitcoin slips as ETF outflows continue"
    again, _ = run(ctx, "search_news", **args)
    assert [a["n"] for a in again["articles"]] == [1, 2, 3] and len(ctx.articles) == 3


def test_search_news_coin_filter(ctx, fake_env):
    result, _ = run(ctx, "search_news", query="news", date_from=fake_env.day(7), date_to=fake_env.day(0),
                    coin="ETH")
    assert [a["title"] for a in result["articles"]] == ["Ether holds $3,000 while staking deposits rise"]


def test_long_ranges_search_the_biggest_move_days_only(ctx, fake_env, monkeypatch):
    monkeypatch.setattr(tools, "LONG_RANGE_DAYS", 3)  # the fake week is short
    monkeypatch.setattr(tools, "LONG_RANGE_DAYS_SEARCHED", 2)
    result, summary = run(ctx, "search_news", query="bitcoin", date_from=fake_env.day(8),
                          date_to=fake_env.day(0), coin="BTC")
    days = [g["date"] for g in result["days"]]
    assert days == [fake_env.day(3), fake_env.day(4)]  # BTC -7.0% and -2.5%
    assert result["days"][0]["articles"] == []          # the gap day has no news
    assert [a["title"] for a in result["days"][1]["articles"]] == ["Trump Media adds bitcoin to its treasury"]
    assert all(len(g["articles"]) <= tools.PER_DAY_ARTICLES for g in result["days"])
    assert "2 biggest-move days (1 with news)" in summary


def test_get_prices_summary_and_daily_rows(ctx, fake_env, monkeypatch):
    result, summary = run(ctx, "get_prices", coin="BTC", date_from=fake_env.day(4), date_to=fake_env.day(2))
    assert [d["date"] for d in result["daily"]] == [fake_env.day(4), fake_env.day(3), fake_env.day(2)]
    assert result["lowest_close"]["date"] == fake_env.day(2)
    assert summary.startswith("BTC ") and result["change_pct"] < -9
    monkeypatch.setattr(tools, "DAILY_ROWS_MAX_DAYS", 2)
    result, _ = run(ctx, "get_prices", coin="BTC", date_from=fake_env.day(4), date_to=fake_env.day(2))
    assert "daily" not in result and "biggest_moves" in result["note"]


def test_biggest_moves(ctx, fake_env):
    result, summary = run(ctx, "biggest_moves", coin="BTC", date_from=fake_env.day(8),
                          date_to=fake_env.day(0))
    moves = result["biggest_moves"]
    assert [m["date"] for m in moves[:2]] == [fake_env.day(3), fake_env.day(4)]
    assert moves[0]["articles_that_day"] == 0 and moves[1]["articles_that_day"] == 1
    assert summary.endswith("%") and fake_env.day(3) in ctx.focus_days


def test_find_event_returns_likely_days_with_evidence(ctx, fake_env):
    result, summary = run(ctx, "find_event", description="Trump Media bitcoin treasury")
    top = result["candidates"][0]
    assert top["date"] == fake_env.day(4) and top["evidence"][0]["title"].startswith("Trump Media")
    assert top["btc_change_pct"] == fake_env.move("BTC", 4)
    assert ctx.event_days[0] == fake_env.day(4) and summary.startswith("likely ")


@pytest.mark.parametrize("name, args, message", [
    ("get_prices", {"coin": "DOGE", "date_from": "2026-12-01", "date_to": "2026-12-02"}, "coin must be"),
    ("get_prices", {"coin": "BTC", "date_from": "Dec 1", "date_to": "2026-12-02"}, "YYYY-MM-DD"),
    ("search_news", {"query": "x"}, "Bad arguments"),
    ("launch_rocket", {}, "Unknown tool"),
])
def test_bad_calls_become_error_results(ctx, name, args, message):
    result, summary, ok = run_tool(ctx, name, args)
    assert not ok and message in result["error"]


def test_future_ranges_are_rejected(ctx, fake_env):
    future = (fake_env.today + timedelta(days=3)).isoformat()
    result, _, ok = run_tool(ctx, "get_prices", {"coin": "BTC", "date_from": future, "date_to": future})
    assert not ok and "future" in result["error"]


def test_schemas_match_the_functions():
    names = {s["name"] for s in tools.TOOL_SCHEMAS}
    assert names == set(tools.TOOLS)
    for s in tools.TOOL_SCHEMAS:
        assert s["strict"] and s["input_schema"]["additionalProperties"] is False
        assert set(s["input_schema"]["required"]) == set(s["input_schema"]["properties"])


def test_short_ranges_also_cover_big_move_days_the_top_results_missed(ctx, fake_env, monkeypatch):
    # Put an unrelated-looking article on the -7% day; with k=1 the top result is elsewhere.
    from datetime import UTC, datetime, time

    from tests.conftest import fake_search
    day3 = datetime.combine(fake_env.today - timedelta(days=3), time(9, 0), UTC)
    extra = {"title": "Miners shut rigs as hashprice slides", "source": "CoinDesk",
             "url": "https://example.com/miners", "published": day3.isoformat(), "published_dt": day3,
             "text": "Miners shut rigs as hashprice slides. Bitcoin miners react."}
    monkeypatch.setattr(tools, "retrieve", fake_search(fake_env.docs + [extra]))
    monkeypatch.setattr(tools, "_articles_per_day", lambda: {fake_env.day(3): 1, fake_env.day(1): 1,
                                                              fake_env.day(2): 1, fake_env.day(4): 1})
    monkeypatch.setattr(tools, "SEARCH_K", 1)
    result, summary = run(ctx, "search_news", query="ETF outflows", date_from=fake_env.day(7),
                          date_to=fake_env.day(0), coin="ANY")
    days = {a["published"][:10] for a in result["articles"]}
    assert fake_env.day(1) in days                       # the top result
    assert fake_env.day(3) in days                       # BTC -7.0% that day: added
    assert result["added_big_move_days"] == [fake_env.day(3)]
    assert "big-move day" in summary


def test_short_ranges_skip_big_move_days_with_no_articles(ctx, fake_env, monkeypatch):
    monkeypatch.setattr(tools, "SEARCH_K", 1)
    result, _ = run(ctx, "search_news", query="ETF outflows", date_from=fake_env.day(7),
                    date_to=fake_env.day(0), coin="ANY")
    assert result.get("added_big_move_days", []) == []  # day 3 has no articles: nothing to add


def test_search_news_stays_inside_the_resolved_time_range(ctx, fake_env):
    run(ctx, "resolve_time", text="what happened yesterday?")
    result, summary = run(ctx, "search_news", query="bitcoin", date_from=fake_env.day(7),
                          date_to=fake_env.day(0), coin="ANY")
    assert (result["date_from"], result["date_to"]) == (fake_env.day(1), fake_env.day(1))
    assert {a["published"][:10] for a in result["articles"]} == {fake_env.day(1)}
    assert "narrowed to" in result["note"] and "yesterday" in result["note"]


def test_search_news_keeps_its_range_without_a_resolved_phrase(ctx, fake_env):
    result, _ = run(ctx, "search_news", query="bitcoin", date_from=fake_env.day(7), date_to=fake_env.day(0),
                    coin="ANY")
    assert (result["date_from"], result["date_to"]) == (fake_env.day(7), fake_env.day(0))
    assert "narrowed" not in result.get("note", "")
