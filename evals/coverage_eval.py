"""Does search_news cover every big-move day in short ranges? No API calls.

For each case (a query and a range of 10 days or less over the frozen
evals/fixtures/agent.db), counts the days with a BTC or ETH move of at least
BIG_MOVE_PCT that have articles, and how many of those days the returned
articles cover.

Usage (from the project root):
    python evals/coverage_eval.py
"""

from __future__ import annotations

import sys
from datetime import date, datetime, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import answer  # noqa: E402
import retrieve  # noqa: E402
import store  # noqa: E402
import tools  # noqa: E402

AGENT_DB = ROOT / "evals" / "fixtures" / "agent.db"
TODAY = date(2026, 12, 7)
CASES = [  # (query, date_from, date_to, coin)
    ("bitcoin", "2026-11-30", "2026-12-06", "ANY"),
    ("bitcoin", "2026-11-30", "2026-12-06", "BTC"),
    ("what is driving crypto", "2026-12-01", "2026-12-07", "ANY"),
    ("quantum cryptography", "2026-12-01", "2026-12-07", "ANY"),
    ("ether price", "2026-12-01", "2026-12-07", "ETH"),
    ("ETF flows", "2026-12-03", "2026-12-07", "ANY"),
]


def big_move_days_with_news(a: str, b: str, coin: str) -> set[str]:
    start = datetime.combine(date.fromisoformat(a), time.min).astimezone()
    end = datetime.combine(date.fromisoformat(b), time.max).astimezone()
    moves = answer.daily_moves(answer.load_prices(), start, end)
    per_day = tools._articles_per_day()
    coins = ("BTC", "ETH") if coin == "ANY" else (coin,)
    return {m["date"] for m in moves if m["coin"] in coins and abs(m["change_pct"]) >= answer.BIG_MOVE_PCT
            and per_day[m["date"]] > 0}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    store.DB_PATH = AGENT_DB
    retrieve.INDEX_JSON, retrieve._index, answer.PRICES_JSON = None, None, None
    total = covered = 0
    print("| Query | Range | Coin | Big-move days with news | Covered | Missed | Articles |")
    print("|---|---|---|---|---|---|---|")
    for query, a, b, coin in CASES:
        ctx = tools.ToolContext(today=TODAY, default_range=(date.fromisoformat(a), date.fromisoformat(b)))
        result, _, ok = tools.run_tool(ctx, "search_news", {"query": query, "date_from": a, "date_to": b,
                                                            "coin": coin})
        days = {x["published"][:10] for x in result.get("articles", [])}
        big = big_move_days_with_news(a, b, coin)
        hit = big & days
        total, covered = total + len(big), covered + len(hit)
        missed = ", ".join(sorted(big - days)) or "–"
        print(f"| {query} | {a} to {b} | {coin} | {len(big)} | {len(hit)} | {missed} "
              f"| {len(result.get('articles', []))} |")
    print(f"\nBig-move days covered: {covered}/{total}")


if __name__ == "__main__":
    main()
