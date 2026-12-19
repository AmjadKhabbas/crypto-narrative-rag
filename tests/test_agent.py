"""The research loop with Claude stubbed (conftest.fake_env.research_script), then the
usual answer stage (also stubbed). Checks tool use, the step cap, fallbacks, the
window, the final checks and usage/cost accounting."""

from __future__ import annotations

import json

import agent


def ask(env, question="What happened?", script=None):
    env.research_script = list(script or [])
    return agent.run_agent(question, today=env.today)


def tool(name, **args):
    return (name, args)


def test_tools_run_and_the_answer_uses_the_resolved_range(fake_env):
    r = ask(fake_env, "What happened over the last 5 days?", [
        [tool("resolve_time", text="last 5 days")],
        [tool("search_news", query="bitcoin", date_from=fake_env.day(4), date_to=fake_env.day(0),
              coin="ANY")],
        [],
    ])
    steps = r["agent"]["steps"]
    assert [s["tool"] for s in steps] == ["resolve_time", "search_news"] and all(s["ok"] for s in steps)
    assert r["agent"]["tool_calls"] == 2 and r["agent"]["auto_steps"] == 0
    assert r["window"]["start"] == fake_env.day(4) and r["window"]["end"] == fake_env.day(0)
    assert r["window"]["label"].endswith("(last 5 days) · from “last 5 days”")
    assert r["structured"] is not None and r["warnings"] == []
    assert sorted(c["n"] for c in r["citations"]) == [1, 2, 3]


def test_tool_results_are_sent_back_to_claude(fake_env):
    ask(fake_env, script=[[tool("resolve_time", text="yesterday")], []])
    second_turn = fake_env.research_messages[1]
    assert second_turn[1]["role"] == "assistant"
    result_block = second_turn[2]["content"][0]
    assert result_block["type"] == "tool_result" and result_block["is_error"] is False
    assert json.loads(result_block["content"])["date_from"] == fake_env.day(1)


def test_step_cap_refuses_extra_parallel_calls(fake_env):
    calls = [tool("biggest_moves", coin="BTC", date_from=fake_env.day(8), date_to=fake_env.day(0))] * 8
    r = ask(fake_env, script=[calls, [tool("resolve_time", text="today")]])
    assert r["agent"]["tool_calls"] == 6 and r["agent"]["refused_calls"] == 2
    assert fake_env.research_calls == 1  # research stops at the cap


def test_step_cap_across_turns(fake_env):
    four = [tool("resolve_time", text="yesterday")] * 4
    r = ask(fake_env, script=[four, four, four])
    assert r["agent"]["tool_calls"] == 6 and r["agent"]["refused_calls"] == 2
    assert fake_env.research_calls == 2


def test_no_tool_calls_falls_back_to_a_search(fake_env):
    r = ask(fake_env, "What did Trump Media do yesterday?", script=[[]])
    steps = r["agent"]["steps"]
    assert [(s["tool"], s["auto"]) for s in steps] == [("resolve_time", True), ("search_news", True)]
    assert r["agent"]["tool_calls"] == 0
    assert r["window"]["start"] == r["window"]["end"] == fake_env.day(1)


def test_tool_errors_go_back_to_claude_and_do_not_crash(fake_env):
    r = ask(fake_env, script=[[tool("get_prices", coin="DOGE", date_from="x", date_to="y"),
                               tool("no_such_tool")], []])
    steps = r["agent"]["steps"]
    assert [s["ok"] for s in steps[:2]] == [False, False]
    blocks = fake_env.research_messages[1][2]["content"]
    assert all(b["is_error"] for b in blocks)
    assert steps[-1]["tool"] == "search_news" and steps[-1]["auto"]  # it never searched, so we did


def test_refusal_during_research_declines(fake_env):
    r = ask(fake_env, script=["refuse"])
    assert r["declined"] and r["answer"] == agent.answer.DECLINED
    assert fake_env.structured_calls == 0


def test_find_event_window_is_the_event_day_and_neighbours(fake_env):
    r = ask(fake_env, "When did Trump Media buy bitcoin?",
            script=[[tool("find_event", description="Trump Media bitcoin treasury")], []])
    assert (r["window"]["start"], r["window"]["end"]) == (fake_env.day(5), fake_env.day(3))
    assert r["window"]["source"] == "from find_event"
    assert [a["title"] for a in r["articles"]] == ["Trump Media adds bitcoin to its treasury"]


def test_final_checks_still_run(fake_env):
    bad = fake_env.good_answer(closing="Outflows caused the drop.")
    fake_env.structured_replies = [fake_env.reply(bad)]
    r = ask(fake_env, script=[[tool("search_news", query="bitcoin", date_from=fake_env.day(7),
                                    date_to=fake_env.day(0), coin="ANY")], []])
    assert any("causal wording" in w for w in r["warnings"])


def test_no_coverage_when_the_tools_find_nothing_relevant(fake_env):
    r = ask(fake_env, "What happened today?", script=[[tool("resolve_time", text="today")], []])
    assert r["model"] is None and r["answer"].startswith("No relevant coverage")


def test_usage_and_cost(fake_env):
    r = ask(fake_env, script=[[tool("resolve_time", text="yesterday")], []])
    u = r["usage"]
    assert u["calls"] == 2 and u["input_tokens"] == 2000 and u["output_tokens"] == 200  # 2 research turns
    assert u["cost_usd"] == round((2000 * 2 + 200 * 10) / 1e6, 5)


def test_usage_is_broken_down_by_stage_with_call_times(monkeypatch):
    from types import SimpleNamespace

    import answer

    def resp(i, o):
        usage = SimpleNamespace(input_tokens=i, output_tokens=o, cache_read_input_tokens=0,
                                cache_creation_input_tokens=0)
        return SimpleNamespace(usage=usage)
    with answer.track_usage() as calls:
        answer.record_usage(resp(1000, 100), "research", seconds=2.0)
        answer.record_usage(resp(1000, 100), "research", seconds=3.0)
        answer.record_usage(resp(4000, 500), "answer", seconds=6.5)
        with answer.stage("revision"):
            answer.record_usage(resp(5000, 500), "answer", seconds=7.0)
    u = answer.usage_summary(calls)
    assert u["calls"] == 4 and u["seconds"] == 18.5
    assert u["by_stage"]["research"] == {"calls": 2, "seconds": 5.0, "cost_usd": 0.006}
    assert u["by_stage"]["revision"]["calls"] == 1 and u["by_stage"]["answer"]["seconds"] == 6.5


def test_messages_create_times_each_call(monkeypatch):
    from types import SimpleNamespace

    import answer

    clock = iter([10.0, 12.5])
    monkeypatch.setattr(answer, "perf_counter", lambda: next(clock))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setattr(answer.anthropic, "Anthropic", lambda: SimpleNamespace(
        messages=SimpleNamespace(create=lambda **k: SimpleNamespace(usage=SimpleNamespace(
            input_tokens=1, output_tokens=1, cache_read_input_tokens=0, cache_creation_input_tokens=0)))))
    with answer.track_usage() as calls:
        answer.record_usage(answer.messages_create(max_tokens=10, messages=[]), "verify")
    assert calls[0]["seconds"] == 2.5 and calls[0]["stage"] == "verify"


def test_research_asks_for_independent_calls_in_one_turn_at_low_effort(monkeypatch):
    from datetime import date
    from types import SimpleNamespace

    import agent
    from tools import ToolContext

    seen = {}

    def fake_create(**kwargs):
        seen.update(kwargs)
        return SimpleNamespace(usage=None)
    monkeypatch.setattr(agent.answer, "messages_create", fake_create)
    monkeypatch.setattr(agent, "data_coverage", lambda: {"news_from": "a", "news_to": "b",
                                                          "prices_from": "c", "prices_to": "d"})
    ctx = ToolContext(today=date(2026, 12, 7), default_range=(date(2026, 11, 30), date(2026, 12, 7)))
    agent.call_research(agent._system_prompt(ctx), [])
    assert seen["output_config"] == {"effort": "low"}
    assert "same turn" in seen["system"]
