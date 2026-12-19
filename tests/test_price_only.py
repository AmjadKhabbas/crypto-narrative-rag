"""Price-only answers: prices exist for the range but the archive has no articles in it.

The answer then reports the CoinGecko figures and says plainly that no news coverage
exists for the period, without calling Claude. A range that has articles, none of
them relevant, still gets the plain no-coverage reply.
"""

from __future__ import annotations

import answer as answer_mod


def no_hits(*args, **kwargs):
    return []


def test_range_without_articles_gets_a_price_only_answer(fake_env, monkeypatch):
    monkeypatch.setattr(answer_mod, "retrieve", no_hits)
    # Days 8..5 have prices but no articles (the first article is 4 days ago).
    r = answer_mod.answer("How did bitcoin do?", fake_env.day(8), fake_env.day(5))
    assert r["price_only"] is True and r["model"] is None
    assert fake_env.structured_calls == 0 and fake_env.text_calls == 0
    text = r["answer"]
    assert text.startswith("No news coverage exists for")
    assert f"news archive starts on {fake_env.day(4)}" in text
    btc = r["price_summary"]["BTC"]
    rows = {p["date"]: p["price_usd"] for p in fake_env.prices["coins"]["BTC"]}
    expected = round((rows[fake_env.day(4)] / rows[fake_env.day(8)] - 1) * 100, 2)  # close of day 5
    assert btc["change_pct"] == expected and f"{expected:+.1f}%" in text
    assert "Bitcoin (BTC)" in text and "Ether (ETH)" not in text  # only the coin asked about


def test_both_coins_when_the_question_names_neither(fake_env, monkeypatch):
    monkeypatch.setattr(answer_mod, "retrieve", no_hits)
    r = answer_mod.answer("What happened in crypto?", fake_env.day(8), fake_env.day(5))
    assert set(r["price_summary"]) == {"BTC", "ETH"}
    assert "Bitcoin (BTC)" in r["answer"] and "Ether (ETH)" in r["answer"]


def test_irrelevant_articles_still_get_the_plain_no_coverage_reply(fake_env, monkeypatch):
    monkeypatch.setattr(answer_mod, "retrieve", no_hits)
    r = answer_mod.answer("Cardano hard fork?", fake_env.day(4), fake_env.day(1))  # has articles
    assert r.get("price_only") is False
    assert r["answer"].startswith("No relevant coverage")


def test_no_prices_either_falls_back_to_no_coverage(fake_env, monkeypatch):
    monkeypatch.setattr(answer_mod, "retrieve", no_hits)
    r = answer_mod.answer("Bitcoin in 2019?", "2019-03-01", "2019-03-31")
    assert r.get("price_only") is False and r["answer"].startswith("No relevant coverage")


def test_price_only_uses_the_whole_range_not_the_moves_passed_in(fake_env):
    # The agent passes only its focus days for long windows; the summary must still span
    # the full range from the price table.
    from datetime import UTC, datetime, time, timedelta
    start = datetime.combine(fake_env.today - timedelta(days=8), time.min, UTC)
    end = datetime.combine(fake_env.today - timedelta(days=5), time.max, UTC)
    all_moves = answer_mod.daily_moves(answer_mod.load_prices(), start, end)
    focus = [m for m in all_moves if m["date"] == fake_env.day(6)]
    r = answer_mod.compose("How did bitcoin do?", [], focus, start, end)
    btc = r["price_summary"]["BTC"]
    assert (btc["start"], btc["end"]) == (fake_env.day(8), fake_env.day(5))
