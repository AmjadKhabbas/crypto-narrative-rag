"""Time-aware research agent: Claude picks tools, then the usual answer stage writes it.

Stage 1, research: Claude calls the tools in tools.py (at most MAX_TOOL_CALLS calls
in total; calls past the cap are refused and research stops). Its own text is not
the answer.
Stage 2, answer: answer.compose() writes the structured answer from the evidence the
tools returned, with every existing check (no-coverage cutoff, JSON retry and
plain-text fallback, CoinGecko %, causal words, citations).

The answer's window is the resolved time phrase if the question has one, else the
days find_event picked, else the date picker's range.

Usage:
    python agent.py "What happened to bitcoin last week?"
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import UTC, date, datetime, timedelta

import answer
from timeparse import span_label
from tools import TOOL_SCHEMAS, ToolContext, data_coverage, run_tool

log = logging.getLogger("agent")

MAX_TOOL_CALLS = 6
MAX_ROUNDS = 8               # Claude turns in the research loop, as a second guard
MAX_PROMPT_ARTICLES = 15     # evidence passed to the answer stage
RESEARCH_MAX_TOKENS = 4000
RESEARCH_EFFORT = "low"      # was "medium"; the latency eval showed no quality change
CAP_MESSAGE = (f"Step limit reached: at most {MAX_TOOL_CALLS} tool calls per question. "
               "This call was not run. Stop now; the evidence gathered so far will be used.")

SYSTEM_PROMPT = """\
You gather evidence for a question about crypto news and prices. You do not write \
the final answer: a later step writes it from the articles and prices your tools \
returned, so call the tools that find the right evidence, then stop.

Today is {today} (UTC). Stored news: {news_from} to {news_to}. Daily prices: \
{prices_from} to {prices_to}. If the question names no time, use the default range \
{default_from} to {default_to}.

How to work:
1. If the question mentions a time ("this week", "last month", "in November", \
"Dec 4", "since Monday"), call resolve_time with that phrase first, and use the \
range it returns for every other tool.
2. If the question asks about an event without a date ("when bitcoin fell below \
$45,000"), call find_event.
3. To see what was reported, call search_news. For ranges over 10 days, also call \
biggest_moves; search_news covers the biggest-move days by itself.
4. Call get_prices when the question is about how a price moved.
Calls that do not need each other's results go in the same turn: once you have the \
range, call search_news and get_prices (and biggest_moves) together, not one per turn.
5. You have at most {max_calls} tool calls in total. Use as few as answer the \
question, usually 2 to 4. When you have enough, reply with one short sentence \
and no tool call.
Never state or imply that news caused a price move."""


def call_research(system: str, messages: list[dict]):
    """One research turn. Thinking runs only between tool calls (Sonnet 5.5's way of
    keeping it short); its blocks are passed back unchanged with the history."""
    response = answer.messages_create(
        max_tokens=RESEARCH_MAX_TOKENS, system=system, messages=messages, tools=TOOL_SCHEMAS,
        thinking={"type": "between_tools"}, output_config={"effort": RESEARCH_EFFORT})
    answer.record_usage(response, "research")
    return response


def _system_prompt(ctx: ToolContext) -> str:
    cov = data_coverage()
    a, b = ctx.default_range
    return SYSTEM_PROMPT.format(today=ctx.today, default_from=a, default_to=b,
                                max_calls=MAX_TOOL_CALLS, **cov)


def _step(ctx: ToolContext, steps: list[dict], name: str, args: dict, auto: bool = False) -> dict:
    started = time.perf_counter()
    result, summary, ok = run_tool(ctx, name, args)
    steps.append({"n": len(steps) + 1, "tool": name, "input": args, "summary": summary, "ok": ok,
                  "auto": auto, "seconds": round(time.perf_counter() - started, 2)})
    return result


def research(question: str, ctx: ToolContext) -> dict:
    """Run the tool loop; returns steps, refused calls and whether Claude declined."""
    system = _system_prompt(ctx)
    messages: list[dict] = [{"role": "user", "content": question}]
    steps: list[dict] = []
    refused = 0
    declined = False
    for _ in range(MAX_ROUNDS):
        response = call_research(system, messages)
        if response.stop_reason == "refusal":
            declined = True
            break
        uses = [b for b in response.content if b.type == "tool_use"]
        if not uses:
            break
        messages.append({"role": "assistant", "content": response.content})
        results = []
        for use in uses:
            if len(steps) >= MAX_TOOL_CALLS:
                refused += 1
                results.append({"type": "tool_result", "tool_use_id": use.id, "is_error": True,
                                "content": CAP_MESSAGE})
                continue
            result = _step(ctx, steps, use.name, dict(use.input))
            results.append({"type": "tool_result", "tool_use_id": use.id, "is_error": "error" in result,
                            "content": json.dumps(result, ensure_ascii=False)})
        messages.append({"role": "user", "content": results})
        if len(steps) >= MAX_TOOL_CALLS:
            break  # the cap is reached: stop researching
    return {"steps": steps, "refused_calls": refused, "declined": declined}


def _window(ctx: ToolContext) -> tuple[date, date, str]:
    """The answer's date range and where it came from."""
    if ctx.time_range:
        return ctx.time_range.start, ctx.time_range.end, f"from “{ctx.time_range.phrase}”"
    a, b = ctx.default_range
    if ctx.event_days:  # the likeliest day, with a day either side for the run-up and reaction
        day = date.fromisoformat(ctx.event_days[0])
        return day - timedelta(days=1), min(day + timedelta(days=1), ctx.today), "from find_event"
    seen = [date.fromisoformat(x["date"][:10]) for x in ctx.articles]
    if seen and (min(seen) < a or max(seen) > b):  # the agent searched outside the picker range
        return min([a, *seen]), max([b, *seen]), "date picker, widened to the articles found"
    return a, b, "date picker"


def _bounds(a: date, b: date) -> tuple[datetime, datetime]:
    return (datetime.combine(a, datetime.min.time(), UTC),
            datetime.combine(b, datetime.max.time(), UTC))


def evidence(ctx: ToolContext) -> tuple[list[dict], list[dict], datetime, datetime, dict]:
    """Articles, price moves and window for the answer stage."""
    a, b, source = _window(ctx)
    start, end = _bounds(a, b)
    articles = [x for x in ctx.articles if a.isoformat() <= x["date"][:10] <= b.isoformat()]
    if len(articles) > MAX_PROMPT_ARTICLES:
        articles = sorted(articles, key=lambda x: x["raw_sim"], reverse=True)[:MAX_PROMPT_ARTICLES]
    articles.sort(key=lambda x: x["date"])
    moves = answer.daily_moves(answer.load_prices(), start, end)
    if (b - a).days + 1 > 10:  # long range: only the days the tools singled out, plus article days
        keep = ctx.focus_days | {x["date"][:10] for x in articles}
        moves = [m for m in moves if m["date"] in keep]
    label = f"{span_label(a, b)} · {source}"
    if ctx.time_range:
        label = f"{ctx.time_range.label} · {source}"
    window = {"start": a.isoformat(), "end": b.isoformat(), "source": source, "label": label}
    return articles, moves, start, end, window


def run_agent(question: str, date_from: date | str | None = None, date_to: date | str | None = None,
              today: date | None = None) -> dict:
    """Research with tools, then answer.compose(). Same result shape as answer.answer(),
    plus "agent" (steps, cap, fallback) and "window" (the range used and why)."""
    today = today or datetime.now(UTC).date()
    b = date.fromisoformat(date_to) if isinstance(date_to, str) else (date_to or today)
    a = date.fromisoformat(date_from) if isinstance(date_from, str) else (
        date_from or b - timedelta(days=answer.DEFAULT_DAYS))
    ctx = ToolContext(today=today, default_range=(a, b))

    with answer.track_usage() as calls:
        run = research(question, ctx)
        if run["declined"]:
            result = {"answer": answer.DECLINED, "declined": True, "citations": [], "articles": [],
                      "price_moves": [], "coverage_gaps": [], "warnings": [], "adjustments": [],
                      "model": answer.MODEL, "structured": None, "biggest_down_day": None}
            window = {"start": a.isoformat(), "end": b.isoformat(), "source": "date picker",
                      "label": f"{span_label(a, b)} · date picker"}
        else:
            # Claude has to look at the news: if it never searched, do it here.
            if not any(s["tool"] in ("search_news", "find_event") and s["ok"] for s in run["steps"]):
                if ctx.time_range is None and not any(s["tool"] == "resolve_time" for s in run["steps"]):
                    _step(ctx, run["steps"], "resolve_time", {"text": question}, auto=True)
                wa, wb, _ = _window(ctx)
                _step(ctx, run["steps"], "search_news", {"query": question, "date_from": wa.isoformat(),
                                                         "date_to": wb.isoformat(), "coin": "ANY"}, auto=True)
            articles, moves, start, end, window = evidence(ctx)
            result = answer.compose(question, articles, moves, start, end)
    result["usage"] = answer.usage_summary(calls)
    result["window"] = window
    claude_steps = [s for s in run["steps"] if not s["auto"]]
    result["agent"] = {"steps": run["steps"], "tool_calls": len(claude_steps),
                       "max_tool_calls": MAX_TOOL_CALLS, "refused_calls": run["refused_calls"],
                       "auto_steps": sum(s["auto"] for s in run["steps"])}
    return result


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Ask the research agent.")
    parser.add_argument("question")
    args = parser.parse_args()
    r = run_agent(args.question)
    print(f"Range: {r['window']['label']}\n")
    for s in r["agent"]["steps"]:
        print(f"  {s['n']}. {s['tool']}({json.dumps(s['input'], ensure_ascii=False)}) -> {s['summary']}"
              f"{'  [auto]' if s['auto'] else ''}")
    print(f"\n{r['answer']}\n")
    for c in r["citations"]:
        print(f"[{c['n']}] {c['title']} ({c['source']}) {c['url']}")
    for w in r["warnings"]:
        print(f"WARNING: {w}")
    u = r["usage"]
    print(f"\n{u['calls']} Claude calls, {u['input_tokens']} in / {u['output_tokens']} out tokens, "
          f"${u['cost_usd']:.4f}")


if __name__ == "__main__":
    main()
