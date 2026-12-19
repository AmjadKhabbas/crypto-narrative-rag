"""The research agent's tools: plain Python over data/news.db, no Claude calls inside.

Each tool takes a ToolContext plus the arguments Claude sent and returns
(result for Claude, one-line summary for the UI). A ToolError becomes an error
result that Claude sees. Articles returned by any tool get a stable number [n]
in ctx.articles, so the answer stage can cite them.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time

import answer
import retrieve as retrieve_module
from timeparse import TimeRange, resolve_time, span_label

LONG_RANGE_DAYS = 10      # over this, search_news looks at the biggest-move days only
LONG_RANGE_DAYS_SEARCHED = 5
PER_DAY_ARTICLES = 3
SEARCH_K = 6
DAILY_ROWS_MAX_DAYS = 31  # get_prices lists every day only up to this range
EVENT_HITS = 20
EVENT_DAYS = 3
COINS = ("BTC", "ETH")
TEXT_CHARS = 300


def retrieve(*args, **kwargs):  # indirection so tests can stub the search
    return retrieve_module.retrieve(*args, **kwargs)


class ToolError(ValueError):
    """Bad arguments or nothing to work with; shown to Claude as an error result."""


@dataclass
class ToolContext:
    today: date
    default_range: tuple[date, date]
    articles: list[dict] = field(default_factory=list)  # numbered evidence, [n] = index + 1
    focus_days: set[str] = field(default_factory=set)   # days a tool singled out
    time_range: TimeRange | None = None                 # set when resolve_time found a phrase
    event_days: list[str] = field(default_factory=list)
    _by_url: dict[str, int] = field(default_factory=dict)

    def register(self, article: dict) -> int:
        n = self._by_url.get(article["url"])
        if n is None:
            self.articles.append(article)
            n = self._by_url[article["url"]] = len(self.articles)
        return n


# ---------- helpers ----------

def _date(value: str, name: str) -> date:
    try:
        return date.fromisoformat(value)
    except (TypeError, ValueError):
        raise ToolError(f"{name} must be a date as YYYY-MM-DD, not {value!r}") from None


def _range(ctx: ToolContext, date_from: str, date_to: str) -> tuple[date, date]:
    a, b = _date(date_from, "date_from"), _date(date_to, "date_to")
    if a > b:
        a, b = b, a
    b = min(b, ctx.today)
    if a > b:
        raise ToolError(f"{date_from} is in the future (today is {ctx.today}).")
    return a, b


def _bounds(a: date, b: date) -> tuple[datetime, datetime]:
    return datetime.combine(a, time.min, UTC), datetime.combine(b, time.max, UTC)


def _coin(value: str, allow_any: bool) -> str | None:
    value = (value or "").upper()
    if allow_any and value == "ANY":
        return None
    if value not in COINS:
        raise ToolError(f"coin must be one of {', '.join(COINS + (('ANY',) if allow_any else ()))}")
    return value


def _moves(a: date, b: date) -> list[dict]:
    return answer.daily_moves(answer.load_prices(), *_bounds(a, b))


def _articles_per_day() -> Counter:
    docs, _ = retrieve_module.load_index()
    return Counter(d["published_dt"].date().isoformat() for d in docs)


def _evidence(ctx: ToolContext, hit: dict) -> dict:
    n = ctx.register(hit)
    return {"n": n, "published": hit["date"][:16].replace("T", " ") + " UTC", "source": hit["source"],
            "title": hit["title"], "text": hit["text"][:TEXT_CHARS],
            "relevance": round(hit["raw_sim"], 3)}


def data_coverage() -> dict:
    """First/last day of stored news and prices, for the prompt and for range notes."""
    docs, _ = retrieve_module.load_index()
    days = sorted(d["published_dt"].date() for d in docs)
    prices = answer.load_prices()["coins"]
    price_days = sorted(p["date"] for rows in prices.values() for p in rows)
    return {"news_from": days[0].isoformat() if days else None,
            "news_to": days[-1].isoformat() if days else None,
            "prices_from": price_days[0] if price_days else None,
            "prices_to": price_days[-1] if price_days else None}


def _coverage_note(a: date, b: date) -> str | None:
    cov = data_coverage()
    if cov["news_from"] and a < date.fromisoformat(cov["news_from"]):
        return f"The news archive starts on {cov['news_from']}; there are no articles before that."
    return None


# ---------- tools ----------

def tool_resolve_time(ctx: ToolContext, text: str) -> tuple[dict, str]:
    r = resolve_time(text, today=ctx.today)
    if r is None:
        a, b = ctx.default_range
        return ({"found": False, "date_from": a.isoformat(), "date_to": b.isoformat(),
                 "note": "No time phrase found; use the default range (the date picker)."},
                f"no time phrase; default {span_label(a, b)}")
    ctx.time_range = r
    result = {"found": True, "date_from": r.start.isoformat(), "date_to": r.end.isoformat(),
              "days": r.days, "phrase": r.phrase, "label": r.label}
    if note := _coverage_note(r.start, r.end):
        result["note"] = note
    return result, r.label


def tool_search_news(ctx: ToolContext, query: str, date_from: str, date_to: str,
                     coin: str) -> tuple[dict, str]:
    a, b = _range(ctx, date_from, date_to)
    notes = []
    tr = ctx.time_range
    if tr is not None:
        # The answer uses only the resolved range, so articles found outside it would be
        # dropped: search the overlap (or the resolved range if there is none).
        lo, hi = max(a, tr.start), min(b, tr.end)
        lo, hi = (lo, hi) if lo <= hi else (tr.start, tr.end)
        if (lo, hi) != (a, b):
            notes.append(f"Asked for {a} to {b}; narrowed to {lo} to {hi}, the range resolved for "
                         f"“{tr.phrase}”, which is the range the answer covers.")
            a, b = lo, hi
    coin_filter = _coin(coin, allow_any=True)
    span = (b - a).days + 1
    if span <= LONG_RANGE_DAYS:
        hits = retrieve(query, k=SEARCH_K, date_from=a.isoformat(), date_to=b.isoformat(), coin=coin_filter)
        # The top results can skip a big-move day entirely; search each such day that has
        # articles, so the answer can say what was reported on it.
        covered = {h["date"][:10] for h in hits}
        added = []
        for day in _big_move_days(coin_filter, a, b):
            if day not in covered:
                extra = retrieve(query, k=PER_DAY_ARTICLES - 1, date_from=day, date_to=day, coin=coin_filter)
                if extra:
                    hits += extra
                    added.append(day)
        found = [_evidence(ctx, h) for h in hits]
        ctx.focus_days.update(h["date"][:10] for h in hits)
        result = {"mode": "whole range", "date_from": a.isoformat(), "date_to": b.isoformat(),
                  "articles": found}
        if added:
            result["added_big_move_days"] = added
        days = len({h["date"][:10] for h in hits})
        summary = f"{len(found)} articles on {days} day{'s' * (days != 1)}"
        if added:
            summary += f" (+{len(added)} big-move day{'s' * (len(added) != 1)})"
    else:
        # Long range: the biggest-move days first, a few articles each.
        top = _top_moves(coin_filter or "BTC", a, b, LONG_RANGE_DAYS_SEARCHED)
        groups = []
        for m in top:
            hits = retrieve(query, k=PER_DAY_ARTICLES, date_from=m["date"], date_to=m["date"],
                            coin=coin_filter)
            groups.append({"date": m["date"], f"{m['coin']}_change_pct": m["change_pct"],
                           "articles": [_evidence(ctx, h) for h in hits]})
            ctx.focus_days.add(m["date"])
        found = sum(len(g["articles"]) for g in groups)
        result = {"mode": f"range over {LONG_RANGE_DAYS} days: the {len(top)} biggest "
                          f"{coin_filter or 'BTC'} move days, up to {PER_DAY_ARTICLES} articles each",
                  "date_from": a.isoformat(), "date_to": b.isoformat(), "days": groups}
        with_news = sum(1 for g in groups if g["articles"])
        summary = f"{found} articles on the {len(top)} biggest-move days ({with_news} with news)"
    if note := _coverage_note(a, b):
        notes.append(note)
    if notes:
        result["note"] = " ".join(notes)
    return result, summary


def tool_get_prices(ctx: ToolContext, coin: str, date_from: str, date_to: str) -> tuple[dict, str]:
    a, b = _range(ctx, date_from, date_to)
    symbol = _coin(coin, allow_any=False)
    moves = [m for m in _moves(a, b) if m["coin"] == symbol]
    if not moves:
        cov = data_coverage()
        raise ToolError(f"No {symbol} prices from {a} to {b}. Prices cover "
                        f"{cov['prices_from']} to {cov['prices_to']}.")
    closes = [(m["date"], m["close_usd"]) for m in moves]
    high, low = max(closes, key=lambda x: x[1]), min(closes, key=lambda x: x[1])
    start_usd, end_usd = moves[0]["open_usd"], moves[-1]["close_usd"]
    change = round((end_usd / start_usd - 1) * 100, 2)
    result = {"coin": symbol, "date_from": moves[0]["date"], "date_to": moves[-1]["date"],
              "start_usd": start_usd, "end_usd": end_usd, "change_pct": change,
              "highest_close": {"date": high[0], "usd": high[1]},
              "lowest_close": {"date": low[0], "usd": low[1]}, "days": len(moves),
              "source": "CoinGecko, each day 00:00 to 00:00 UTC"}
    if len(moves) <= DAILY_ROWS_MAX_DAYS:
        result["daily"] = [{"date": m["date"], "change_pct": m["change_pct"], "close_usd": m["close_usd"],
                            **({"partial": True} if m["partial"] else {})} for m in moves]
    else:
        result["note"] = f"Daily rows omitted for ranges over {DAILY_ROWS_MAX_DAYS} days; use biggest_moves."
    return result, f"{symbol} {change:+.1f}% ({span_label(a, b)})"


def _top_moves(symbol: str, a: date, b: date, n: int) -> list[dict]:
    moves = [m for m in _moves(a, b) if m["coin"] == symbol]
    return sorted(moves, key=lambda m: abs(m["change_pct"]), reverse=True)[:n]


def _big_move_days(coin: str | None, a: date, b: date) -> list[str]:
    """Days in the range where BTC or ETH (or just `coin`) moved at least BIG_MOVE_PCT
    and the archive has articles, biggest move first."""
    per_day = _articles_per_day()
    moves = [m for m in _moves(a, b) if (coin is None or m["coin"] == coin)
             and abs(m["change_pct"]) >= answer.BIG_MOVE_PCT and per_day[m["date"]] > 0]
    return list(dict.fromkeys(m["date"] for m in sorted(moves, key=lambda m: -abs(m["change_pct"]))))


def tool_biggest_moves(ctx: ToolContext, coin: str, date_from: str, date_to: str) -> tuple[dict, str]:
    a, b = _range(ctx, date_from, date_to)
    symbol = _coin(coin, allow_any=False)
    top = _top_moves(symbol, a, b, 5)
    if not top:
        raise ToolError(f"No {symbol} prices from {a} to {b}.")
    per_day = _articles_per_day()
    days = [{"date": m["date"], "change_pct": m["change_pct"], "articles_that_day": per_day[m["date"]],
             **({"partial": True} if m["partial"] else {})} for m in top]
    ctx.focus_days.update(m["date"] for m in top)
    summary = ", ".join(f"{date.fromisoformat(d['date']):%b} {date.fromisoformat(d['date']).day} "
                        f"{d['change_pct']:+.1f}%" for d in days[:3])
    result = {"coin": symbol, "date_from": a.isoformat(), "date_to": b.isoformat(), "biggest_moves": days}
    return result, summary


def tool_find_event(ctx: ToolContext, description: str) -> tuple[dict, str]:
    hits = retrieve(description, k=EVENT_HITS)  # the whole archive, no date filter
    if not hits:
        raise ToolError("The news archive is empty.")
    by_day: dict[str, list[dict]] = {}
    for h in hits:
        by_day.setdefault(h["date"][:10], []).append(h)
    ranked = sorted(by_day.items(), key=lambda kv: (sum(h["score"] for h in kv[1]),
                                                    max(h["raw_sim"] for h in kv[1])), reverse=True)
    moves = {(m["coin"], m["date"]): m["change_pct"] for m in _moves(
        min(date.fromisoformat(d) for d in by_day), max(date.fromisoformat(d) for d in by_day))}
    candidates = []
    for day, day_hits in ranked[:EVENT_DAYS]:
        best = sorted(day_hits, key=lambda h: h["raw_sim"], reverse=True)[:2]
        candidates.append({"date": day, "matching_articles": len(day_hits),
                           "best_relevance": round(best[0]["raw_sim"], 3),
                           "btc_change_pct": moves.get(("BTC", day)),
                           "eth_change_pct": moves.get(("ETH", day)),
                           "evidence": [_evidence(ctx, h) for h in best]})
    ctx.event_days = [c["date"] for c in candidates]
    ctx.focus_days.update(ctx.event_days)
    top = candidates[0]
    summary = (f"likely {date.fromisoformat(top['date']):%b} {date.fromisoformat(top['date']).day} "
               f"({top['matching_articles']} matching articles)")
    return {"description": description, "candidates": candidates,
            "note": "Days are UTC publish dates, most likely first."}, summary


TOOLS = {
    "resolve_time": tool_resolve_time,
    "search_news": tool_search_news,
    "get_prices": tool_get_prices,
    "find_event": tool_find_event,
    "biggest_moves": tool_biggest_moves,
}

_DATE = {"type": "string", "description": "YYYY-MM-DD (UTC)"}
_COIN = {"type": "string", "enum": list(COINS)}
TOOL_SCHEMAS = [
    {"name": "resolve_time", "strict": True,
     "description": "Turn a time phrase from the question (\"last week\", \"in November\", \"Dec 4\", "
                    "\"since Monday\") into an exact UTC date range. Call it first whenever the question "
                    "mentions a time. Weeks run Monday to Sunday; \"past week\" means the last 7 days.",
     "input_schema": {"type": "object", "additionalProperties": False, "required": ["text"],
                      "properties": {"text": {"type": "string",
                                              "description": "The time phrase, or the whole question."}}}},
    {"name": "search_news", "strict": True,
     "description": f"Search the news archive within a date range. Returns numbered articles. "
                    f"For ranges over {LONG_RANGE_DAYS} days it searches only the "
                    f"{LONG_RANGE_DAYS_SEARCHED} biggest-move days of the coin (BTC when coin is ANY), "
                    f"{PER_DAY_ARTICLES} articles each. Use coin ANY unless the question is about one "
                    "coin only: many relevant stories name no coin.",
     "input_schema": {"type": "object", "additionalProperties": False,
                      "required": ["query", "date_from", "date_to", "coin"],
                      "properties": {"query": {"type": "string"}, "date_from": _DATE, "date_to": _DATE,
                                     "coin": {"type": "string", "enum": [*COINS, "ANY"]}}}},
    {"name": "get_prices", "strict": True,
     "description": f"CoinGecko daily prices for a coin over a range: start, end, change, highest and lowest "
                    f"close, and every day for ranges up to {DAILY_ROWS_MAX_DAYS} days.",
     "input_schema": {"type": "object", "additionalProperties": False,
                      "required": ["coin", "date_from", "date_to"],
                      "properties": {"coin": _COIN, "date_from": _DATE, "date_to": _DATE}}},
    {"name": "find_event", "strict": True,
     "description": "Find when something happened, for a question that names an event but no date "
                    "(\"when bitcoin fell below $45,000\"). Searches the whole archive and returns the "
                    "likeliest days with evidence articles and that day's price moves.",
     "input_schema": {"type": "object", "additionalProperties": False, "required": ["description"],
                      "properties": {"description": {"type": "string"}}}},
    {"name": "biggest_moves", "strict": True,
     "description": "The 5 days with the largest daily price moves (either way) for a coin in a range, "
                    "with how many articles each day has. Use it before searching long ranges.",
     "input_schema": {"type": "object", "additionalProperties": False,
                      "required": ["coin", "date_from", "date_to"],
                      "properties": {"coin": _COIN, "date_from": _DATE, "date_to": _DATE}}},
]


def run_tool(ctx: ToolContext, name: str, args: dict) -> tuple[dict, str, bool]:
    """Run one tool: (result, one-line summary, ok). Never raises for bad input."""
    fn = TOOLS.get(name)
    if fn is None:
        return {"error": f"Unknown tool {name!r}."}, f"unknown tool {name}", False
    try:
        result, summary = fn(ctx, **args)
        return result, summary, True
    except ToolError as e:
        return {"error": str(e)}, f"error: {e}", False
    except TypeError as e:  # missing or unexpected arguments
        return {"error": f"Bad arguments: {e}"}, "error: bad arguments", False
