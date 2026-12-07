"""Structured answers: validation, retry, plain-text fallback and every existing check.

Uses the fake week in conftest.py; no network and no API key.
"""

from __future__ import annotations

import answer as answer_mod
from answer import FALLBACK_WARNING, answer, biggest_down_day, shorten_note

Q = "What's driving crypto this week?"


def test_valid_answer_is_used_and_checked(fake_env):
    r = answer(Q)
    s = r["structured"]
    assert s is not None
    assert fake_env.structured_calls == 1 and fake_env.text_calls == 0
    assert r["warnings"] == []
    assert sorted(c["n"] for c in r["citations"]) == [1, 2, 3]
    assert [d["date"] for d in s["days"]] == sorted(d["date"] for d in s["days"])
    # Plain text keeps working for the CLI and evals: every day appears with its date.
    for d in s["days"]:
        assert d["date"] in r["answer"]


def test_gap_day_is_added_when_missing(fake_env):
    r = answer(Q)
    gap = next(d for d in r["structured"]["days"] if d["date"] == fake_env.day(3))
    assert gap["gap"] is True and gap["citations"] == []
    assert gap["btc_pct"] == fake_env.move("BTC", 3)
    assert any("Added" in a for a in r["adjustments"])
    assert r["biggest_down_day"] == fake_env.day(3)


def test_percentages_come_from_coingecko(fake_env):
    data = fake_env.good_answer()
    data["days"][0]["btc_pct"] = -50.0
    fake_env.structured_replies = [fake_env.reply(data)]
    r = answer(Q)
    day = next(d for d in r["structured"]["days"] if d["date"] == fake_env.day(4))
    assert day["btc_pct"] == fake_env.move("BTC", 4)
    assert any("CoinGecko used" in a for a in r["adjustments"])


def test_long_note_is_shortened_with_ellipsis(fake_env):
    data = fake_env.good_answer()
    data["days"][2]["note"] = ("CoinDesk reported that ETF outflows continued for a third "
                               "straight day this week [1]")
    fake_env.structured_replies = [fake_env.reply(data)]
    r = answer(Q)
    note = next(d for d in r["structured"]["days"] if d["date"] == fake_env.day(1))["note"]
    assert note.endswith("…")
    assert len(note.split()) == answer_mod.NOTE_MAX_WORDS
    assert "[1]" not in note
    assert any("shortened" in a for a in r["adjustments"])


def test_banned_wording_in_a_note_is_flagged(fake_env):
    data = fake_env.good_answer()
    data["days"][1]["note"] = "Ether rally driven by staking"
    fake_env.structured_replies = [fake_env.reply(data)]
    r = answer(Q)
    assert any("causal wording: driven by" in w for w in r["warnings"])


def test_banned_wording_in_closing_is_flagged(fake_env):
    closing = "The fall was caused by outflows [1]."
    fake_env.structured_replies = [fake_env.reply(fake_env.good_answer(closing=closing))]
    r = answer(Q)
    assert any("causal wording" in w for w in r["warnings"])


def test_bad_citation_is_reported_and_dropped_from_chips(fake_env):
    data = fake_env.good_answer()
    data["days"][2]["summary"] = "CoinDesk reported continued ETF outflows [1][9]."
    data["days"][2]["citations"] = [1, 9]
    fake_env.structured_replies = [fake_env.reply(data)]
    r = answer(Q)
    assert any("do not exist: [9]" in w for w in r["warnings"])
    day = next(d for d in r["structured"]["days"] if d["date"] == fake_env.day(1))
    assert day["citations"] == [1]


def test_citation_listed_but_not_in_summary_still_counts(fake_env):
    data = fake_env.good_answer()
    data["days"][0]["summary"] = "Decrypt reported Trump Media adding bitcoin to its treasury."
    fake_env.structured_replies = [fake_env.reply(data)]
    r = answer(Q)
    assert 3 in {c["n"] for c in r["citations"]}


def test_malformed_json_is_retried_once(fake_env):
    fake_env.structured_replies = [fake_env.reply('{"intro": "cut off')]
    r = answer(Q)
    assert fake_env.structured_calls == 2 and fake_env.text_calls == 0
    assert r["structured"] is not None
    assert FALLBACK_WARNING not in r["warnings"]


def test_two_bad_replies_fall_back_to_plain_text(fake_env):
    fake_env.structured_replies = [fake_env.reply("not json"), fake_env.reply({"intro": "x"})]
    r = answer(Q)
    assert fake_env.structured_calls == 2 and fake_env.text_calls == 1
    assert r["structured"] is None
    assert FALLBACK_WARNING in r["warnings"]
    assert [c["n"] for c in r["citations"]] == [1]
    # The coverage gap is still guaranteed on the plain-text path.
    assert fake_env.day(3) in r["answer"]


def test_cut_off_reply_counts_as_invalid(fake_env):
    fake_env.structured_replies = [fake_env.reply(fake_env.good_answer(), stop="max_tokens")]
    answer(Q)
    assert fake_env.structured_calls == 2


def test_date_outside_window_is_invalid(fake_env):
    data = fake_env.good_answer()
    data["days"][0]["date"] = fake_env.day(30)
    fake_env.structured_replies = [fake_env.reply(data)]
    r = answer(Q)
    assert fake_env.structured_calls == 2 and r["structured"] is not None


def test_repeated_date_and_extra_keys_are_invalid(fake_env):
    data = fake_env.good_answer()
    data["days"].append(dict(data["days"][0]))
    extra_key = {**fake_env.good_answer(), "extra": 1}
    fake_env.structured_replies = [fake_env.reply(data), fake_env.reply(extra_key)]
    r = answer(Q)
    assert fake_env.text_calls == 1 and r["structured"] is None


def test_refusal_is_declined_without_fallback(fake_env):
    fake_env.structured_replies = [("", "refusal")]
    r = answer(Q)
    assert r["declined"] is True and r["answer"] == answer_mod.DECLINED
    assert fake_env.structured_calls == 1 and fake_env.text_calls == 0


def test_no_coverage_skips_claude(fake_env, monkeypatch):
    monkeypatch.setattr(answer_mod, "retrieve", lambda *a, **k: [])
    r = answer(Q)
    assert r["model"] is None and r["structured"] is None
    assert fake_env.structured_calls == 0


def test_shorten_note_keeps_short_notes():
    assert shorten_note("ETF outflows continue [1]") == ("ETF outflows continue", False)


def test_biggest_down_day_is_none_when_nothing_fell():
    moves = [{"coin": "BTC", "date": "2026-12-01", "change_pct": 1.0}]
    assert biggest_down_day(moves) is None
