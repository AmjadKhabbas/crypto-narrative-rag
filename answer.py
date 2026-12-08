"""Answer a question from retrieved articles plus BTC/ETH prices, with citations.

answer(question, date_from=None, date_to=None) -> {
    "answer":     text with [n] citation markers,
    "citations":  the articles the answer cites, with their [n] number and URL,
    "articles":   every retrieved article (what Claude was shown),
    "price_moves": daily BTC/ETH moves in the window,
    "coverage_gaps": big-move days that have no articles,
    "warnings":   problems found after generation (causal wording, bad citation numbers,
                  falling back to plain text),
    "adjustments": fixes made to Claude's structured answer (CoinGecko % used, notes
                  shortened, gap days added),
    "declined":   True if Claude declined to answer (the answer text says so),
    "structured": {intro, days: [{date, btc_pct, eth_pct, summary, note, citations, gap}],
                  closing}, or None for no-coverage, declined and plain-text answers,
    "biggest_down_day": date of BTC's largest daily fall in the window, or None,
    "price_only": True when the range has prices but the archive has no articles in it:
                  the answer reports the CoinGecko figures and says no news coverage
                  exists (Claude not called),
    "price_summary": {coin: {start, end, open_usd, close_usd, change_pct, low, high,
                  biggest_move}} for price-only answers,
    "verification": each cited claim checked against its articles by a second Claude
                  call, with at most one revision (see verify.py); None when not run,
}

Claude returns JSON (structured outputs). If it is invalid twice, the answer falls
back to plain text, checked the same way.

Usage:
    python answer.py "what's driving crypto this week?"
"""

from __future__ import annotations

import argparse
import contextvars
import json
import logging
import os
import re
import sys
from collections import Counter
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from time import perf_counter

import anthropic
from dotenv import load_dotenv

import store
import verify
from retrieve import _to_datetime, load_index, retrieve

log = logging.getLogger("answer")

# Set to a prices.json path to use a frozen JSON snapshot (the evals' fixtures).
# None: the prices table in data/news.db.
PRICES_JSON: Path | None = None
MODEL = "claude-sonnet-5-5"
TOP_K = 8
MIN_RAW_SIM = 0.3          # below this, nothing retrieved is relevant enough to answer from
BIG_MOVE_PCT = 5.0         # a daily move at least this large (either way) counts as big
DEFAULT_DAYS = 7
VERIFY_CLAIMS = True       # check each cited claim against its articles (verify.py)

# Causal wording the answer must not use about price moves.
BANNED_PHRASES = [
    "caused", "caused by", "drove", "driven by", "due to", "because of",
    "triggered", "sparked", "led to", "resulted in",
]
BANNED_LIST_TEXT = ", ".join(f'"{p}"' for p in BANNED_PHRASES)
# Longest phrases first, so "caused by" is reported rather than "caused".
_ALTERNATION = "|".join(re.escape(p) for p in sorted(BANNED_PHRASES, key=len, reverse=True))
BANNED_RE = re.compile(rf"\b({_ALTERNATION})\b", re.I)

NO_COVERAGE = (
    "No relevant coverage found. None of the articles from {start} to {end} closely "
    "matches this question, so there is nothing to cite. Try a broader question or a "
    "wider date range."
)

SYSTEM_PROMPT = """\
You explain what happened in crypto markets over a given period, using ONLY the \
numbered news articles and the price table provided. You are not a financial adviser.

Rules:
1. Use only facts stated in the articles and the price table. Do not add outside \
knowledge, and do not guess. If the articles do not cover something, say so.
2. Cite every statement drawn from an article with its number in square brackets, \
e.g. [1] or [2][4]. Use only numbers that appear in the article list. Price figures \
come from the price table; mention CoinGecko when you give them.
3. Never claim that news caused a price move. Never use these words or phrases, \
not even inside a quoted headline: BANNED_LIST. Describe timing only, \
with phrasing such as "coincided with", "was reported alongside", "came as", or \
"in the same period". If an article itself blames a move on something, do not repeat \
that as fact; write, for example, "CoinDesk reported the drop alongside news of ... [3]".
This holds even when you deny a cause: never write "cause", "caused" or "causes" at \
all, not even in "the articles do not say what caused the drop". Write "the articles \
do not say why prices fell" instead.
4. If the coverage notes list big price moves on days with no articles, you must \
say plainly that coverage is missing for those days.
""".replace("BANNED_LIST", BANNED_LIST_TEXT)

# Plain-text format: used only when the structured answer fails twice.
TEXT_SYSTEM_PROMPT = SYSTEM_PROMPT + """\
5. Keep the answer under about 200 words: one or two overview sentences, then a few \
short bullet points, each with its date. Do not write a sources list at the end; it \
is added for you.
"""

STRUCTURED_SYSTEM_PROMPT = SYSTEM_PROMPT + """\
5. Reply in the JSON format you are given. Rules 1-4 apply to every text field.
   - intro: one or two overview sentences for the whole period, with [n] citations.
   - days: one entry per day that has notable coverage, oldest first, at most 7. \
"date" is the UTC day as YYYY-MM-DD and must lie in the period. "btc_pct" and \
"eth_pct" are that day's moves from the price table. "summary" is one or two \
sentences on what was reported that day, with [n] citations. "note" is a chart \
label of fewer than 12 words describing what was reported that day, with no \
citation markers. "citations" lists the article numbers the summary relies on.
   - closing: one sentence. If coverage is missing for big-move days, say so here.
   Keep the whole answer under about 250 words. Do not write a sources list.
"""

NOTE_MAX_WORDS = 11        # notes must be under 12 words; longer ones are cut and end in "…"
PCT_TOLERANCE = 0.1        # Claude's % may differ from CoinGecko by this much before we note it

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "intro": {"type": "string"},
        "days": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "date": {"type": "string"},
                    "btc_pct": {"type": "number"},
                    "eth_pct": {"type": "number"},
                    "summary": {"type": "string"},
                    "note": {"type": "string"},
                    "citations": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["date", "btc_pct", "eth_pct", "summary", "note", "citations"],
                "additionalProperties": False,
            },
        },
        "closing": {"type": "string"},
    },
    "required": ["intro", "days", "closing"],
    "additionalProperties": False,
}


# ---------- prices ----------

def load_prices() -> dict:
    if PRICES_JSON is not None:
        return json.loads(PRICES_JSON.read_text(encoding="utf-8"))
    if not store.DB_PATH.exists():
        raise SystemExit("No prices found. Run `python ingest.py` first.")
    conn = store.connect()
    try:
        prices = store.load_prices(conn)
    finally:
        conn.close()
    if not prices["coins"]:
        raise SystemExit("No prices found. Run `python ingest.py` first.")
    return prices


def daily_moves(prices: dict, start: datetime, end: datetime) -> list[dict]:
    """One row per coin per UTC day: from that day's 00:00 price to the next point.

    CoinGecko's daily points are at 00:00 UTC, so the move labelled day D runs from
    D 00:00 to D+1 00:00 (or to "now" for today, marked partial).
    """
    moves = []
    for symbol, rows in prices["coins"].items():
        points = [(datetime.fromisoformat(r["time"]), r["price_usd"]) for r in rows if "time" in r]
        for (t0, p0), (t1, p1) in zip(points, points[1:], strict=False):  # consecutive pairs
            if not start.date() <= t0.date() <= end.date():
                continue
            moves.append({
                "coin": symbol,
                "date": t0.date().isoformat(),
                "open_usd": p0,
                "close_usd": p1,
                "change_pct": round((p1 / p0 - 1) * 100, 2),
                "partial": (t1 - t0) < timedelta(hours=23),
            })
    return moves


def coverage_gaps(moves: list[dict], start: datetime, end: datetime) -> tuple[list[dict], Counter]:
    """Big moves on days with no articles at all (across the whole index, not just
    the retrieved ones), plus the article count per day."""
    docs, _ = load_index()
    per_day = Counter(
        d["published_dt"].date().isoformat() for d in docs if start <= d["published_dt"] <= end
    )
    gaps = [m for m in moves if abs(m["change_pct"]) >= BIG_MOVE_PCT and per_day[m["date"]] == 0]
    return gaps, per_day


# ---------- price-only answers ----------

COIN_NAMES = {"BTC": "Bitcoin", "ETH": "Ether"}


def price_summary(moves: list[dict], question: str) -> dict:
    """Per coin: first open to last close over the range, lowest and highest daily
    close, biggest daily move. Only the coins the question names (both if neither)."""
    asked = store.coins_mentioned(question) or list(COIN_NAMES)
    out = {}
    for coin in asked:
        rows = sorted((m for m in moves if m["coin"] == coin), key=lambda m: m["date"])
        if not rows:
            continue
        low = min(rows, key=lambda m: m["close_usd"])
        high = max(rows, key=lambda m: m["close_usd"])
        big = max(rows, key=lambda m: abs(m["change_pct"]))
        out[coin] = {
            "start": rows[0]["date"], "end": rows[-1]["date"],
            "open_usd": rows[0]["open_usd"], "close_usd": rows[-1]["close_usd"],
            "change_pct": round((rows[-1]["close_usd"] / rows[0]["open_usd"] - 1) * 100, 2),
            "low": {"date": low["date"], "close_usd": low["close_usd"]},
            "high": {"date": high["date"], "close_usd": high["close_usd"]},
            "biggest_move": {"date": big["date"], "change_pct": big["change_pct"]},
        }
    return out


def _archive_span() -> tuple[date, date] | None:
    docs, _ = load_index()
    days = [d["published_dt"].date() for d in docs]
    return (min(days), max(days)) if days else None


def price_only_text(summary: dict, start: datetime, end: datetime) -> str:
    span = _archive_span()
    if span is None:
        why = "the news archive is empty"
    elif end.date() < span[0]:
        why = f"the news archive starts on {span[0]}"
    elif start.date() > span[1]:
        why = f"the latest article in the news archive is from {span[1]}"
    else:
        why = "the news archive has no articles in this period"
    lines = [f"No news coverage exists for {start.date()} to {end.date()}: {why}. "
             "So this answer has prices only, from CoinGecko, and nothing about what was reported.", ""]
    for coin, s in summary.items():
        lines.append(
            f"- **{COIN_NAMES[coin]} ({coin})**: ${s['open_usd']:,.0f} at the start of {s['start']}, "
            f"${s['close_usd']:,.0f} at the close of {s['end']} ({s['change_pct']:+.1f}%). "
            f"Lowest daily close ${s['low']['close_usd']:,.0f} ({s['low']['date']}), highest "
            f"${s['high']['close_usd']:,.0f} ({s['high']['date']}); biggest daily move "
            f"{s['biggest_move']['change_pct']:+.1f}% on {s['biggest_move']['date']}.")
    return "\n".join(lines)


# ---------- prompt ----------

def build_prompt(question: str, articles: list[dict], moves: list[dict], gaps: list[dict],
                 per_day: Counter, start: datetime, end: datetime) -> str:
    lines = [f"Period: {start.date()} to {end.date()} (UTC)", "", "ARTICLES"]
    for i, a in enumerate(articles, 1):
        lines.append(f"[{i}] {a['title']}")
        lines.append(f"    {a['source']}, published {a['date'][:16].replace('T', ' ')} UTC")
        lines.append(f"    {a['text']}")
    lines += ["", "PRICE TABLE (CoinGecko, USD; each day runs 00:00 to 00:00 UTC)"]
    for m in moves:
        note = " (day in progress)" if m["partial"] else ""
        lines.append(f"{m['coin']} {m['date']}: ${m['open_usd']:,.2f} -> ${m['close_usd']:,.2f} "
                     f"({m['change_pct']:+.2f}%){note}")
    lines += ["", "COVERAGE NOTES"]
    days = sorted({m["date"] for m in moves})
    lines.append("Articles available per day: " + ", ".join(f"{d}: {per_day[d]}" for d in days))
    if gaps:
        for g in gaps:
            lines.append(f"MISSING COVERAGE: {g['coin']} moved {g['change_pct']:+.2f}% on "
                         f"{g['date']}, and there are no articles for that day.")
    else:
        lines.append("Every big price move falls on a day that has articles.")
    lines += ["", f"QUESTION: {question}"]
    return "\n".join(lines)


# ---------- checks ----------

def find_banned_phrases(text: str) -> list[str]:
    return sorted({m.group(0).lower() for m in BANNED_RE.finditer(text)})


def extract_citations(text: str, articles: list[dict]) -> tuple[list[dict], list[int]]:
    """Articles cited as [n], in first-cited order, and any out-of-range numbers."""
    cited, bad = [], []
    for n in dict.fromkeys(int(x) for x in re.findall(r"\[(\d+)\]", text)):
        if 1 <= n <= len(articles):
            a = articles[n - 1]
            cited.append({"n": n, "title": a["title"], "source": a["source"],
                          "url": a["url"], "date": a["date"]})
        else:
            bad.append(n)
    return cited, bad


# ---------- structured answers ----------

class StructuredError(ValueError):
    """Claude's JSON is missing, malformed or does not fit the answer schema."""


def biggest_down_day(moves: list[dict], coin: str = "BTC") -> str | None:
    """Date of the coin's largest daily fall in the window, or None if it never fell."""
    falls = [m for m in moves if m["coin"] == coin and m["change_pct"] < 0]
    return min(falls, key=lambda m: m["change_pct"])["date"] if falls else None


def shorten_note(note: str) -> tuple[str, bool]:
    """Notes are chart labels: drop [n] markers and keep them under 12 words."""
    words = re.sub(r"\s*\[\d+\]", "", note).split()
    if len(words) <= NOTE_MAX_WORDS:
        return " ".join(words), False
    return " ".join(words[:NOTE_MAX_WORDS]).rstrip(",;:.") + "…", True


def _check_shape(data) -> None:
    def need(ok: bool, what: str) -> None:
        if not ok:
            raise StructuredError(what)

    need(isinstance(data, dict), "answer is not a JSON object")
    need(set(data) == {"intro", "days", "closing"}, f"unexpected keys {sorted(data)}")
    need(isinstance(data["intro"], str) and isinstance(data["closing"], str), "intro/closing not text")
    need(isinstance(data["days"], list), "days is not a list")
    for d in data["days"]:
        need(isinstance(d, dict), "a day is not an object")
        need(set(d) == {"date", "btc_pct", "eth_pct", "summary", "note", "citations"},
             f"unexpected day keys {sorted(d)}")
        need(all(isinstance(d[k], str) for k in ("date", "summary", "note")), "day text fields")
        need(all(isinstance(d[k], (int, float)) and not isinstance(d[k], bool)
                 for k in ("btc_pct", "eth_pct")), "day % fields are not numbers")
        need(isinstance(d["citations"], list)
             and all(isinstance(n, int) and not isinstance(n, bool) for n in d["citations"]),
             "day citations are not integers")


def parse_structured(raw: str, moves: list[dict], gaps: list[dict],
                     start: datetime, end: datetime) -> tuple[dict, list[str]]:
    """Validate Claude's JSON and line it up with the real data.

    Returns (structured answer, adjustments). Raises StructuredError if the JSON is
    unusable (bad JSON, wrong shape, a date outside the window, a repeated date).
    Percentages are replaced with CoinGecko's, notes are shortened, and big-move days
    without coverage get an entry of their own. Citation numbers are checked later,
    on the rendered text, by the same check the plain-text answer uses.
    """
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as e:
        raise StructuredError(f"not valid JSON: {e}") from e
    _check_shape(data)

    real = {(m["coin"], m["date"]): m["change_pct"] for m in moves}
    adjustments: list[str] = []
    days, seen = [], set()
    for d in data["days"]:
        try:
            day = date.fromisoformat(d["date"])
        except ValueError as e:
            raise StructuredError(f"bad date {d['date']!r}") from e
        if not start.date() <= day <= end.date():
            raise StructuredError(f"date {day} is outside {start.date()} to {end.date()}")
        if day in seen:
            raise StructuredError(f"date {day} appears twice")
        seen.add(day)

        summary = d["summary"].strip()
        in_text = [int(x) for x in re.findall(r"\[(\d+)\]", summary)]
        out = {"date": day.isoformat(), "summary": summary,
               "citations": list(dict.fromkeys(in_text + d["citations"])), "gap": False}
        for coin, key in (("BTC", "btc_pct"), ("ETH", "eth_pct")):
            actual = real.get((coin, out["date"]))
            if actual is not None and abs(d[key] - actual) > PCT_TOLERANCE:
                adjustments.append(f"{coin} on {out['date']}: Claude said {d[key]:+.2f}%, "
                                   f"CoinGecko shows {actual:+.2f}% (CoinGecko used)")
            out[key] = actual
        out["note"], cut = shorten_note(d["note"])
        if cut:
            adjustments.append(f"Chart note for {out['date']} shortened to {NOTE_MAX_WORDS} words")
        days.append(out)

    gap_dates = {g["date"] for g in gaps}
    for d in days:
        d["gap"] = d["date"] in gap_dates
    for gap_date in sorted(gap_dates - {d["date"] for d in days}):
        days.append({"date": gap_date, "btc_pct": real.get(("BTC", gap_date)),
                     "eth_pct": real.get(("ETH", gap_date)),
                     "summary": "No articles cover this day.", "note": "No news coverage",
                     "citations": [], "gap": True})
        adjustments.append(f"Added {gap_date}: a big price move with no articles")
    days.sort(key=lambda d: d["date"])
    return {"intro": data["intro"].strip(), "days": days, "closing": data["closing"].strip()}, adjustments


def render_text(s: dict) -> str:
    """The structured answer as plain text with [n] markers (CLI, evals, checks)."""
    lines = [s["intro"], ""]
    for d in s["days"]:
        moves = ", ".join(f"{coin} {d[key]:+.1f}%" for coin, key in (("BTC", "btc_pct"), ("ETH", "eth_pct"))
                          if d[key] is not None)
        extra = "".join(f"[{n}]" for n in d["citations"] if f"[{n}]" not in d["summary"])
        lines.append(f"- {d['date']}" + (f" ({moves})" if moves else "") + f": {d['summary']}{extra}")
    lines += ["", s["closing"]]
    return "\n".join(lines).strip()


# ---------- calling Claude ----------

DECLINED = "Claude declined to answer this question."
STRUCTURED_ATTEMPTS = 2
FALLBACK_WARNING = "Structured answer unavailable (invalid JSON twice); showing a plain-text answer."


# ---------- usage and cost ----------

# USD per million tokens (claude-sonnet-5-5; 5-minute cache writes are 1.25x input).
PRICE_PER_MTOK = {"input": 2.00, "output": 10.00, "cache_read": 0.10, "cache_write": 2.50}
_usage: contextvars.ContextVar[list | None] = contextvars.ContextVar("usage", default=None)
_stage: contextvars.ContextVar[str | None] = contextvars.ContextVar("stage", default=None)
_last_seconds: contextvars.ContextVar[float] = contextvars.ContextVar("last_seconds", default=0.0)


@contextmanager
def stage(name: str):
    """Record calls made inside the block under this stage (e.g. the revision, which
    goes through the answer call)."""
    token = _stage.set(name)
    try:
        yield
    finally:
        _stage.reset(token)


@contextmanager
def track_usage():
    """Collect the token usage of every Claude call made inside the block."""
    calls: list[dict] = []
    token = _usage.set(calls)
    try:
        yield calls
    finally:
        _usage.reset(token)


def record_usage(response, stage: str, seconds: float | None = None) -> None:
    """Add one call's tokens, its time (from messages_create unless given) and its stage."""
    calls, u = _usage.get(), getattr(response, "usage", None)
    if calls is None or u is None:
        return
    calls.append({"stage": _stage.get() or stage,
                  "input": u.input_tokens or 0, "output": u.output_tokens or 0,
                  "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0,
                  "cache_write": getattr(u, "cache_creation_input_tokens", 0) or 0,
                  "seconds": round(_last_seconds.get() if seconds is None else seconds, 2)})


def _cost(calls: list[dict]) -> float:
    return round(sum(sum(c[k] for c in calls) * PRICE_PER_MTOK[k] for k in PRICE_PER_MTOK) / 1_000_000, 5)


def usage_summary(calls: list[dict]) -> dict:
    totals = {k: sum(c[k] for c in calls) for k in PRICE_PER_MTOK}
    stages = {}
    for name in dict.fromkeys(c["stage"] for c in calls):
        mine = [c for c in calls if c["stage"] == name]
        stages[name] = {"calls": len(mine), "seconds": round(sum(c.get("seconds", 0) for c in mine), 2),
                        "cost_usd": _cost(mine)}
    return {"calls": len(calls), **{f"{k}_tokens": v for k, v in totals.items()}, "cost_usd": _cost(calls),
            "seconds": round(sum(c.get("seconds", 0) for c in calls), 2), "by_stage": stages}


def messages_create(**kwargs):
    """client.messages.create with the model set and API errors turned into RuntimeError."""
    load_dotenv()
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise RuntimeError("ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key.")
    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
    try:
        started = perf_counter()
        response = client.messages.create(model=MODEL, **kwargs)
        _last_seconds.set(perf_counter() - started)
        return response
    except anthropic.AuthenticationError as e:
        raise RuntimeError("Anthropic rejected the API key. Check ANTHROPIC_API_KEY in .env.") from e
    except anthropic.RateLimitError as e:
        raise RuntimeError("Anthropic rate limit hit, even after retries. Try again shortly.") from e
    except anthropic.APIStatusError as e:
        raise RuntimeError(f"Anthropic API error {e.status_code}: {e.message}") from e
    except anthropic.APIConnectionError as e:
        raise RuntimeError("Could not reach the Anthropic API. Check your connection.") from e


def _create(system: str, prompt: str, **extra):
    response = messages_create(max_tokens=16000, system=system,
                               messages=[{"role": "user", "content": prompt}], **extra)
    record_usage(response, "answer")
    return response


def _text_of(response) -> str:
    return "".join(b.text for b in response.content if b.type == "text").strip()


def call_claude(prompt: str) -> tuple[str, bool]:
    """Plain-text answer (the fallback). Return (answer text, declined)."""
    response = _create(TEXT_SYSTEM_PROMPT, prompt)
    if response.stop_reason == "refusal":
        return DECLINED, True
    if response.stop_reason == "max_tokens":
        log.warning("Answer was cut off at max_tokens.")
    return _text_of(response), False


def call_claude_structured(prompt: str) -> tuple[str, str]:
    """JSON answer constrained to ANSWER_SCHEMA. Return (raw JSON text, stop_reason)."""
    response = _create(STRUCTURED_SYSTEM_PROMPT, prompt,
                       output_config={"format": {"type": "json_schema", "schema": ANSWER_SCHEMA}})
    return _text_of(response), response.stop_reason


# ---------- main entry point ----------

def answer(question: str, date_from=None, date_to=None) -> dict:
    """The direct path: one search over the range, then compose(). The agent
    (agent.py) gathers evidence with tools instead and calls compose() too."""
    now = datetime.now(UTC)
    end = _to_datetime(date_to, end_of_day=True) or now
    start = _to_datetime(date_from, end_of_day=False) or (end - timedelta(days=DEFAULT_DAYS))

    with track_usage() as calls:
        articles = retrieve(question, k=TOP_K, date_from=start, date_to=end)
        moves = daily_moves(load_prices(), start, end)
        result = compose(question, articles, moves, start, end)
    result["usage"] = usage_summary(calls)
    return result


def compose(question: str, articles: list[dict], moves: list[dict], start: datetime, end: datetime) -> dict:
    """Write and check the answer from the given evidence: the no-coverage cutoff,
    structured JSON (retry, then plain text), CoinGecko %, causal words, citations."""
    gaps, per_day = coverage_gaps(moves, start, end)
    result = {"answer": "", "citations": [], "articles": articles, "price_moves": moves,
              "coverage_gaps": gaps, "warnings": [], "adjustments": [], "model": None,
              "declined": False, "structured": None, "biggest_down_day": biggest_down_day(moves),
              "price_only": False, "verification": None}

    top_sim = max((a["raw_sim"] for a in articles), default=0.0)
    if top_sim < MIN_RAW_SIM:
        # From the price table, not `moves`: the agent passes only its focus days.
        range_moves = daily_moves(load_prices(), start, end)
        full_days = [m for m in range_moves if not m["partial"]] or range_moves
        if full_days and sum(per_day.values()) == 0:
            # Prices but not a single article in the range: report the prices instead of
            # a bare "no coverage", and say plainly that there is no news to go on.
            summary = price_summary(full_days, question)
            result.update(price_only=True, price_summary=summary,
                          answer=price_only_text(summary, start, end))
        else:
            result["answer"] = NO_COVERAGE.format(start=start.date(), end=end.date())
        return result

    prompt = build_prompt(question, articles, moves, gaps, per_day, start, end)
    result["model"] = MODEL

    structured = None
    for attempt in range(1, STRUCTURED_ATTEMPTS + 1):
        raw, stop = call_claude_structured(prompt)
        if stop == "refusal":
            result["answer"], result["declined"] = DECLINED, True
            return result
        try:
            if stop == "max_tokens":
                raise StructuredError("answer was cut off at max_tokens")
            structured, result["adjustments"] = parse_structured(raw, moves, gaps, start, end)
            break
        except StructuredError as e:
            log.warning("Structured answer, attempt %d of %d: %s", attempt, STRUCTURED_ATTEMPTS, e)

    if structured is not None and VERIFY_CLAIMS:
        structured, result["adjustments"], result["verification"] = verify_and_revise(
            prompt, structured, result["adjustments"], articles, moves, gaps, start, end, result["warnings"])

    if structured is not None:
        text = render_text(structured)
    else:
        result["warnings"].append(FALLBACK_WARNING)
        text, declined = call_claude(prompt)
        if declined:
            result["answer"], result["declined"] = text, True
            return result

    # Guarantee the coverage-gap notice even if the model left it out (plain-text path;
    # structured answers already have an entry for every gap day).
    missing_days = [g["date"] for g in gaps if g["date"] not in text]
    if missing_days:
        note = "; ".join(f"{g['coin']} {g['change_pct']:+.1f}% on {g['date']}"
                         for g in gaps if g["date"] in missing_days)
        text += f"\n\nCoverage note: no articles are available for these big price moves: {note}."

    checked = text + "\n" + "\n".join(d["note"] for d in structured["days"]) if structured else text
    banned = find_banned_phrases(checked)
    if banned:
        msg = f"Answer uses causal wording: {', '.join(banned)}"
        log.warning(msg)
        result["warnings"].append(msg)

    citations, bad = extract_citations(text, articles)
    if bad:
        msg = f"Answer cites sources that do not exist: {bad}"
        log.warning(msg)
        result["warnings"].append(msg)
    if structured is not None:  # chips under each day show only real sources
        valid = {c["n"] for c in citations}
        for d in structured["days"]:
            d["citations"] = [n for n in d["citations"] if n in valid]

    result["answer"] = text
    result["citations"] = citations
    result["structured"] = structured
    return result


def verify_and_revise(prompt: str, structured: dict, adjustments: list[str], articles: list[dict],
                      moves: list[dict], gaps: list[dict], start: datetime, end: datetime,
                      warnings: list[str]) -> tuple[dict, list[str], dict]:
    """Check every cited claim; if any fails, ask for one revision and keep it only if
    it checks out better. Returns (answer, adjustments, verification)."""
    started = perf_counter()
    calls = _usage.get()
    first_call = len(calls) if calls is not None else 0
    try:
        checked = verify.check_claims(verify.claims_of(structured), articles)
    except RuntimeError as e:
        log.warning("Claim check failed: %s", e)
        warnings.append(f"Claim check unavailable: {e}")
        return structured, adjustments, {"error": str(e), "seconds": round(perf_counter() - started, 1)}

    info = {"revised": False, "revision_tried": False}
    if verify.score(checked) > 0:
        info.update(revision_tried=True, before=verify.counts(checked))
        try:
            with stage("revision"):
                raw, stop = call_claude_structured(verify.revision_prompt(prompt, structured, checked))
            if stop != "end_turn":
                raise StructuredError(f"revision stopped early ({stop})")
            revised, revised_adjustments = parse_structured(raw, moves, gaps, start, end)
            rechecked = verify.check_claims(verify.claims_of(revised), articles)
            if verify.score(rechecked) < verify.score(checked):
                structured, adjustments, checked = revised, revised_adjustments, rechecked
                info["revised"] = True
        except (StructuredError, RuntimeError) as e:
            log.warning("Revision discarded: %s", e)

    n = verify.counts(checked)
    if n["unsupported"] or n["partial"]:
        warnings.append(f"Claims not supported by their articles: {n['unsupported']} unsupported, "
                        f"{n['partial']} partial")
    info.update(claims=checked, counts=n, by_day=verify.by_day(checked),
                seconds=round(perf_counter() - started, 1),
                usage=usage_summary(calls[first_call:]) if calls is not None else None)
    return structured, adjustments, info


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Ask what's happening in crypto.")
    parser.add_argument("question")
    parser.add_argument("--from", dest="date_from", help="YYYY-MM-DD")
    parser.add_argument("--to", dest="date_to", help="YYYY-MM-DD")
    args = parser.parse_args()

    try:
        r = answer(args.question, args.date_from, args.date_to)
    except RuntimeError as e:
        raise SystemExit(f"Error: {e}") from None
    print(r["answer"])
    if r["citations"]:
        print("\nSources:")
        for c in r["citations"]:
            print(f"  [{c['n']}] {c['title']} ({c['source']}, {c['date'][:10]}) {c['url']}")


if __name__ == "__main__":
    main()
