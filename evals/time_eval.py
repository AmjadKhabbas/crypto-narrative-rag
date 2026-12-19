"""Time-awareness evals.

1. Phrases (no API calls): the 20 cases in evals/time_cases.json, run through
   resolve_time and compared with the expected ranges and labels.
2. Agent (calls Claude): the 10 questions in evals/agent_questions.json, answered by
   the research agent over the frozen evals/fixtures/agent.db with "today" fixed at
   2026-12-07. Checks tool choice, the 6-call cap, the resolved range, the answer's
   checks (causal words, citations), whether the expected evidence was cited, and
   reports tokens, cost and time per question.

Usage (from the project root):
    python evals/time_eval.py --phrases-only    # free
    python evals/time_eval.py                   # phrases + agent (about $0.40)
    python evals/time_eval.py --only prices-only,no-coverage   # a subset; writes nothing
Writes evals/time_results.md and evals/agent_answers.json (full agent runs only).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import agent  # noqa: E402
import answer as answer_module  # noqa: E402
import retrieve as retrieve_module  # noqa: E402
import store  # noqa: E402
from timeparse import resolve_time  # noqa: E402

CASES_PATH = ROOT / "evals" / "time_cases.json"
QUESTIONS_PATH = ROOT / "evals" / "agent_questions.json"
AGENT_DB = ROOT / "evals" / "fixtures" / "agent.db"
RESULTS_PATH = ROOT / "evals" / "time_results.md"
ANSWERS_PATH = ROOT / "evals" / "agent_answers.json"
TODAY = date(2026, 12, 7)


def mark(ok: bool | None) -> str:
    return "–" if ok is None else ("pass" if ok else "**FAIL**")


# ---------- phrases ----------

def eval_phrases() -> list[dict]:
    rows = []
    for c in json.loads(CASES_PATH.read_text(encoding="utf-8")):
        r = resolve_time(c["text"], today=date.fromisoformat(c["today"]))
        got = (r.start.isoformat(), r.end.isoformat()) if r else (None, None)
        ok = got == (c["start"], c["end"]) and (r is None or "label" not in c or r.label == c["label"])
        rows.append({**c, "got_start": got[0], "got_end": got[1], "got_label": r.label if r else None,
                     "ok": ok})
    return rows


# ---------- agent ----------

def use_agent_fixture() -> None:
    store.DB_PATH = AGENT_DB
    retrieve_module.INDEX_JSON = None
    retrieve_module._index = None
    answer_module.PRICES_JSON = None


def warm_up() -> float:
    """Load the index and the embedding model once, as the app does at startup, so the
    first question's time is not mostly model loading. Returns the seconds it took."""
    started = time.perf_counter()
    retrieve_module.retrieve("bitcoin", k=1)
    return time.perf_counter() - started


STAGES = ("research", "answer", "verify", "revision")


def eval_agent(questions: list[dict]) -> list[dict]:
    rows = []
    default = (TODAY - timedelta(days=answer_module.DEFAULT_DAYS), TODAY)
    for q in questions:
        print(f"  {q['id']}: {q['question']}", flush=True)
        started = time.perf_counter()
        try:
            r = agent.run_agent(q["question"], *default, today=TODAY)
            error = None
        except RuntimeError as e:
            r, error = None, str(e)
        seconds = time.perf_counter() - started
        if r is None:
            rows.append({**q, "error": error, "seconds": seconds})
            continue
        steps = r["agent"]["steps"]
        called = [s["tool"] for s in steps if not s["auto"]]
        tools_ok = all(t in called for t in q.get("must_call", []))
        if q.get("must_call_any"):
            tools_ok = tools_ok and any(t in called for t in q["must_call_any"])
        window = r["window"]
        range_ok = None if "range" not in q else [window["start"], window["end"]] == q["range"]
        if "label_has" in q:
            range_ok = bool(range_ok) and q["label_has"] in window["label"]
        answered = r["model"] is not None and not r["declined"]
        price_only = bool(r.get("price_only"))
        price_only_ok = None if "expect_price_only" not in q else price_only == q["expect_price_only"]
        problems = [w for w in r["warnings"] if "causal" in w or "do not exist" in w]
        cited_urls = {c["url"] for c in r["citations"]}
        cited_days = {c["date"][:10] for c in r["citations"]}
        evidence_ok = None
        if q.get("cite_any"):
            evidence_ok = bool(cited_urls & set(q["cite_any"]))
        elif q.get("cite_day"):
            evidence_ok = q["cite_day"] in cited_days
        rows.append({
            "id": q["id"], "question": q["question"], "note": q.get("note"), "error": None,
            "seconds": round(seconds, 1),
            "tools": [f"{s['tool']}{'*' if s['auto'] else ''}" for s in steps],
            "tool_calls": r["agent"]["tool_calls"], "refused_calls": r["agent"]["refused_calls"],
            "cap_ok": r["agent"]["tool_calls"] <= agent.MAX_TOOL_CALLS,
            "tools_ok": tools_ok, "range_ok": range_ok, "window": window,
            "answer_ok": answered == q["expect_answer"] and price_only_ok is not False,
            "answered": answered, "price_only": price_only,
            "checks_ok": not problems, "warnings": r["warnings"], "evidence_ok": evidence_ok,
            "usage": r["usage"], "answer": r["answer"], "verification": r.get("verification"),
            "citations": [{"n": c["n"], "date": c["date"][:10], "title": c["title"], "url": c["url"]}
                          for c in r["citations"]],
            "steps": steps,
        })
    return rows


# ---------- report ----------

def build_report(phrases: list[dict], agent_rows: list[dict] | None) -> str:
    ok = sum(p["ok"] for p in phrases)
    out = ["# Time-awareness evals", "",
           f"Run {datetime.now(UTC):%Y-%m-%d %H:%M} UTC. \"Today\" is fixed per case (mostly "
           f"{TODAY}, a Monday).", "",
           f"## resolve_time: {ok}/{len(phrases)} phrases", "",
           "| Phrase | Today | Expected | Got | Label | Result |", "|---|---|---|---|---|---|"]
    for p in phrases:
        exp = f"{p['start']} → {p['end']}" if p["start"] else "no time phrase"
        got = f"{p['got_start']} → {p['got_end']}" if p["got_start"] else "no time phrase"
        label = p["got_label"] or ""
        out.append(f"| {p['text']} | {p['today']} | {exp} | {got} | {label} | {mark(p['ok'])} |")
    if agent_rows is None:
        return "\n".join(out) + "\n"

    done = [a for a in agent_rows if not a.get("error")]
    out += ["", f"## Agent: {len(agent_rows)} questions", "",
            f"Data: `evals/fixtures/agent.db` (news {AGENT_NEWS}, prices for a year), today {TODAY}, "
            f"default range {TODAY - timedelta(days=answer_module.DEFAULT_DAYS)} to {TODAY}. "
            "`*` marks a step the app added because Claude never searched.", "",
            "| Question | Tools called | Calls | Tool choice | Cap | Range | Answer/no-coverage | Checks "
            "| Evidence cited | Tokens in/out | Cost | Time |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for a in agent_rows:
        if a.get("error"):
            out.append(f"| {a['question']} | error: {a['error']} | | | | | | | | | | {a['seconds']:.1f}s |")
            continue
        u = a["usage"]
        refused = f" (+{a['refused_calls']} refused)" if a["refused_calls"] else ""
        cells = [a["question"], ", ".join(a["tools"]), f"{a['tool_calls']}{refused}",
                 *(mark(a[k]) for k in ("tools_ok", "cap_ok", "range_ok", "answer_ok", "checks_ok",
                                        "evidence_ok")),
                 f"{u['input_tokens']:,}/{u['output_tokens']:,}", f"${u['cost_usd']:.4f}",
                 f"{a['seconds']:.1f}s"]
        out.append("| " + " | ".join(cells) + " |")

    def share(key):
        rated = [a for a in done if a[key] is not None]
        return f"{sum(bool(a[key]) for a in rated)}/{len(rated)}"

    cost = sum(a["usage"]["cost_usd"] for a in done)
    if done and all("by_stage" in a["usage"] for a in done):
        out += ["", "## Where the time goes", "",
                "Mean per question. Claude calls are timed one by one; \"other\" is the rest: tools, "
                "search and the app's own work.", "",
                "| Stage | Claude calls | Seconds | Share | Cost |", "|---|---|---|---|---|"]
        total = statistics.mean(a["seconds"] for a in done)
        for name in STAGES:
            empty = {"calls": 0, "seconds": 0, "cost_usd": 0}
            st_rows = [a["usage"]["by_stage"].get(name, empty) for a in done]
            secs = statistics.mean(r["seconds"] for r in st_rows)
            out.append(f"| {name} | {statistics.mean(r['calls'] for r in st_rows):.1f} | {secs:.1f}s "
                       f"| {secs / total:.0%} | ${statistics.mean(r['cost_usd'] for r in st_rows):.4f} |")
        other = total - statistics.mean(a["usage"]["seconds"] for a in done)
        out.append(f"| other | – | {other:.1f}s | {other / total:.0%} | – |")
        calls = statistics.mean(a["usage"]["calls"] for a in done)
        out.append(f"| **total** | {calls:.1f} | **{total:.1f}s** | 100% | |")
        revised = [a for a in done if (a.get("verification") or {}).get("revision_tried")]
        out.append("")
        out.append(f"Revisions requested: {len(revised)} of "
                   f"{sum(1 for a in done if a.get('verification') and 'counts' in a['verification'])} "
                   "checked answers.")
    out += ["", "## Summary", "", "| Check | Result |", "|---|---|",
            f"| Tool choice (required tools called) | {share('tools_ok')} |",
            f"| Step cap (at most {agent.MAX_TOOL_CALLS} calls) | {share('cap_ok')} |",
            f"| Resolved range (and label) | {share('range_ok')} |",
            f"| Answered vs no-coverage as expected | {share('answer_ok')} |",
            f"| Checks clean (no causal words, valid citations) | {share('checks_ok')} |",
            f"| Expected evidence cited | {share('evidence_ok')} |",
            f"| Errors | {sum(1 for a in agent_rows if a.get('error'))} |",
            f"| Tool calls per question (mean) | {statistics.mean(a['tool_calls'] for a in done):.1f} |"
            if done else "| Tool calls | n/a |",
            f"| Time per question (mean) | {statistics.mean(a['seconds'] for a in done):.1f}s |"
            if done else "| Time | n/a |",
            f"| Cost per question (mean) | ${cost / max(len(done), 1):.4f} |",
            f"| **Total cost** | **${cost:.4f}** |",
            "", "Cost uses $2 / $10 per million input / output tokens (claude-sonnet-5-5)."]
    notes = [a for a in agent_rows if a.get("note")]
    if notes:
        out += ["", "Notes:"] + [f"- **{a['id']}**: {a['note']}" for a in notes]
    return "\n".join(out) + "\n"


AGENT_NEWS = "Dec 2–7, 2026, 117 articles"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--phrases-only", action="store_true", help="skip the agent questions (no API calls)")
    parser.add_argument("--only", help="comma-separated question ids to run; nothing is written")
    args = parser.parse_args()

    phrases = eval_phrases()
    agent_rows = None
    if not args.phrases_only:
        use_agent_fixture()
        print(f"Warm-up (index and embedding model): {warm_up():.1f}s, not counted.")
        print("Running the agent questions...")
        questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
        if args.only:
            wanted = args.only.split(",")
            questions = [q for q in questions if q["id"] in wanted]
        agent_rows = eval_agent(questions)
        if not args.only:
            ANSWERS_PATH.write_text(json.dumps(agent_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    report = build_report(phrases, agent_rows)
    print()
    print(report)
    if args.only:
        for a in agent_rows or []:
            print(f"--- {a['id']} (price_only={a.get('price_only')})")
            print(a.get("answer"), end="\n\n")
    elif agent_rows is not None:
        RESULTS_PATH.write_text(report, encoding="utf-8")
        print(f"Saved {RESULTS_PATH.relative_to(ROOT)} and {ANSWERS_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
