"""The claim verifier: each cited sentence checked against its articles, one revision
round at most. Claude is stubbed (conftest: fake_verifier, fake_structured)."""

from __future__ import annotations

import answer as answer_mod
import verify


def test_claims_are_cited_sentences_with_their_place(fake_env):
    s = fake_env.good_answer(intro="Prices fell. U.S. funds saw outflows [1]. Ether held up [2].")
    claims = verify.claims_of(s)
    texts = [c["text"] for c in claims]
    # An uncited fragment joins the next sentence ("U.S." is not a sentence end on its own).
    assert texts[0] == "Prices fell. U.S. funds saw outflows [1]."
    assert texts[1] == "Ether held up [2]."
    assert claims[0]["where"] == "intro" and claims[0]["cites"] == [1]
    day_claims = [c for c in claims if c["where"] == "day"]
    assert [c["date"] for c in day_claims] == [fake_env.day(4), fake_env.day(2), fake_env.day(1)]
    assert all(c["cites"] for c in claims)            # the uncited closing is not a claim
    assert [c["id"] for c in claims] == [f"c{i}" for i in range(1, len(claims) + 1)]


def test_supported_answers_pass_without_a_revision(fake_env):
    r = answer_mod.answer("What happened?", fake_env.day(7), fake_env.day(0))
    v = r["verification"]
    assert fake_env.verify_calls == 1 and fake_env.structured_calls == 1
    assert v["revised"] is False and v["counts"] == {"supported": 4, "partial": 0, "unsupported": 0}
    assert {c["verdict"] for c in v["claims"]} == {"supported"}
    assert v["by_day"][fake_env.day(4)] == "supported"


def test_unsupported_claims_get_one_revision_and_the_better_answer_is_kept(fake_env):
    bad = fake_env.good_answer(days=[{**fake_env.good_answer()["days"][0],
                                      "summary": "Decrypt reported Trump Media sold all its bitcoin [3]."}])
    fake_env.structured_replies = [fake_env.reply(bad), fake_env.reply(fake_env.good_answer())]
    fake_env.judge = lambda text: "unsupported" if "sold all" in text else "supported"
    r = answer_mod.answer("What happened?", fake_env.day(7), fake_env.day(0))
    v = r["verification"]
    assert fake_env.structured_calls == 2 and fake_env.verify_calls == 2
    assert v["revised"] is True
    assert v["before"]["unsupported"] == 1 and v["counts"]["unsupported"] == 0
    assert "sold all" not in r["answer"]
    assert any("sold all" in t for t in fake_env.verified_claims[0])      # checked first time
    assert not any("sold all" in t for t in fake_env.verified_claims[1])  # gone after revision


def test_the_revision_prompt_lists_the_failed_claims(fake_env, monkeypatch):
    prompts = []
    original = answer_mod.call_claude_structured

    def spy(prompt):
        prompts.append(prompt)
        return original(prompt)

    monkeypatch.setattr(answer_mod, "call_claude_structured", spy)
    fake_env.judge = lambda text: "partial" if "staking" in text else "supported"
    answer_mod.answer("What happened?", fake_env.day(7), fake_env.day(0))
    assert len(prompts) == 2
    assert "CHECKER FINDINGS" in prompts[1] and "staking" in prompts[1].split("CHECKER FINDINGS")[1]
    assert "PARTIAL" in prompts[1]


def test_a_revision_that_is_not_better_is_discarded(fake_env):
    fake_env.judge = lambda text: "unsupported" if "ETF" in text else "supported"
    r = answer_mod.answer("What happened?", fake_env.day(7), fake_env.day(0))
    v = r["verification"]
    # Same answer again: no better, so the first one stays, and there is no second revision.
    assert fake_env.structured_calls == 2 and fake_env.verify_calls == 2
    assert v["revised"] is False and v["revision_tried"] is True
    assert v["counts"]["unsupported"] == 2
    assert any("Claims not supported" in w for w in r["warnings"])


def test_an_invalid_revision_keeps_the_first_answer(fake_env):
    fake_env.judge = lambda text: "unsupported" if "ETF" in text else "supported"
    fake_env.structured_replies = [fake_env.reply(fake_env.good_answer()), fake_env.reply("not json")]
    r = answer_mod.answer("What happened?", fake_env.day(7), fake_env.day(0))
    assert r["verification"]["revised"] is False and fake_env.verify_calls == 1
    assert r["structured"] is not None and "ETF" in r["answer"]


def test_verifier_failure_still_returns_the_answer(fake_env):
    fake_env.verifier_error = "Anthropic API error 529: overloaded"
    r = answer_mod.answer("What happened?", fake_env.day(7), fake_env.day(0))
    assert r["structured"] is not None
    assert r["verification"]["error"].startswith("Anthropic API error")
    assert any("Claim check unavailable" in w for w in r["warnings"])


def test_plain_text_answers_are_not_verified(fake_env):
    fake_env.structured_replies = [fake_env.reply("bad"), fake_env.reply("bad")]
    r = answer_mod.answer("What happened?", fake_env.day(7), fake_env.day(0))
    assert r["structured"] is None and fake_env.verify_calls == 0
    assert r["verification"] is None


def test_verify_parses_and_fills_missing_verdicts(monkeypatch):
    claims = [{"id": "c1", "text": "A [1].", "cites": [1], "where": "intro", "date": None},
              {"id": "c2", "text": "B [2].", "cites": [2], "where": "closing", "date": None}]
    articles = [{"title": "t1", "source": "s", "date": "2026-12-01T00:00:00+00:00", "text": "A."},
                {"title": "t2", "source": "s", "date": "2026-12-01T00:00:00+00:00", "text": "B."}]
    monkeypatch.setattr(verify, "call_verifier", lambda prompt: (
        '{"verdicts": [{"id": "c1", "verdict": "partial", "reason": "only half"}]}', "end_turn"))
    out = verify.check_claims(claims, articles)
    assert [(c["id"], c["verdict"]) for c in out] == [("c1", "partial"), ("c2", "unsupported")]
    assert out[1]["reason"] == "The checker returned no verdict for this claim."
