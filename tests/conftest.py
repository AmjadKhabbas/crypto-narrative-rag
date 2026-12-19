"""Shared fake data for tests that run answer() or the app without network or API key.

A small week: three articles (1, 2 and 4 days ago) and daily BTC/ETH prices, written
to a temporary SQLite database (store.DB_PATH is pointed at it). BTC falls 7% three
days ago, a day with no articles, so it is a coverage gap and the biggest down day.
The embedding search (answer.retrieve) and both Claude calls are stubbed.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

import agent as agent_mod
import answer as answer_mod
import retrieve
import store
import tools as tools_mod
import verify as verify_mod
from index import MODEL_NAME

# Daily % move for the day that starts N days ago (move from that day's 00:00 to the next).
BTC_MOVES = {8: 1.0, 7: 0.8, 6: -1.2, 5: 0.4, 4: -2.5, 3: -7.0, 2: -1.1, 1: 0.6}
ETH_MOVES = {8: 0.5, 7: 1.1, 6: -0.6, 5: 0.2, 4: -1.8, 3: -4.4, 2: 0.9, 1: -0.3}
ARTICLES = [  # (days ago, source, title)
    (1, "CoinDesk", "Bitcoin slips as ETF outflows continue"),
    (2, "Cointelegraph", "Ether holds $3,000 while staking deposits rise"),
    (4, "Decrypt", "Trump Media adds bitcoin to its treasury"),
]


def _prices(today: date) -> dict:
    coins = {}
    for coin, base, moves in (("BTC", 90_000.0, BTC_MOVES), ("ETH", 3_000.0, ETH_MOVES)):
        price, rows = base, []
        for ago in range(8, -1, -1):
            day = today - timedelta(days=ago)
            rows.append({"time": datetime.combine(day, time.min, UTC).isoformat(),
                         "date": day.isoformat(), "price_usd": round(price, 6)})
            price *= 1 + moves.get(ago, 0.0) / 100
        coins[coin] = rows
    return {"fetched_at": datetime.now(UTC).isoformat(), "coins": coins}


@dataclass
class FakeEnv:
    today: date
    docs: list[dict]
    prices: dict
    structured_replies: list[tuple[str, str]] = field(default_factory=list)
    text_reply: tuple[str, bool] = ("BTC fell over the same days as reports of ETF outflows [1].", False)
    structured_calls: int = 0
    text_calls: int = 0
    # Research turns for the agent: each item is a list of (tool name, input) calls,
    # "refuse", or [] for "done". When it runs out, Claude stops calling tools.
    research_script: list = field(default_factory=list)
    research_calls: int = 0
    research_messages: list = field(default_factory=list)
    # Claim verifier: judge(claim text) -> verdict; default "supported". Set verifier_error
    # to make the call fail.
    judge: object = None
    verifier_error: str | None = None
    verify_calls: int = 0
    verified_claims: list = field(default_factory=list)

    def day(self, ago: int) -> str:
        return (self.today - timedelta(days=ago)).isoformat()

    def move(self, coin: str, ago: int) -> float:
        rows = {r["date"]: r["price_usd"] for r in self.prices["coins"][coin]}
        p0, p1 = rows[self.day(ago)], rows[self.day(ago - 1)]
        return round((p1 / p0 - 1) * 100, 2)

    def good_answer(self, **changes) -> dict:
        """A valid structured answer; keyword arguments override top-level fields."""
        def entry(ago, summary, note, cites):
            return {"date": self.day(ago), "btc_pct": self.move("BTC", ago),
                    "eth_pct": self.move("ETH", ago), "summary": summary, "note": note,
                    "citations": cites}
        data = {
            "intro": "Bitcoin and ether both fell over the week (CoinGecko), alongside "
                     "reports of ETF outflows [1].",
            "days": [
                entry(4, "Decrypt reported Trump Media adding bitcoin to its treasury [3].",
                      "Trump Media adds bitcoin to its treasury", [3]),
                entry(2, "Cointelegraph reported ether holding $3,000 as staking deposits rose [2].",
                      "Ether holds $3,000 as staking deposits rise", [2]),
                entry(1, "CoinDesk reported continued ETF outflows [1].", "ETF outflows continue", [1]),
            ],
            "closing": f"No articles cover BTC's 7% fall on {self.day(3)}.",
        }
        data.update(changes)
        return data

    def reply(self, data: dict | str, stop: str = "end_turn") -> tuple[str, str]:
        return (data if isinstance(data, str) else json.dumps(data), stop)


def research_response(turn, call_no: int):
    """A fake Messages API response for one research turn."""
    usage = SimpleNamespace(input_tokens=1000, output_tokens=100, cache_read_input_tokens=0,
                            cache_creation_input_tokens=0)
    if turn == "refuse":
        return SimpleNamespace(stop_reason="refusal", content=[], usage=usage)
    content = [SimpleNamespace(type="tool_use", id=f"tu_{call_no}_{i}", name=name, input=args)
               for i, (name, args) in enumerate(turn)]
    if not content:
        content = [SimpleNamespace(type="text", text="Done.")]
    return SimpleNamespace(stop_reason="tool_use" if turn else "end_turn", content=content, usage=usage)


def fake_search(docs: list[dict]):
    """retrieve() over the fake docs: honours dates and coin, ranks by shared words."""
    def search(query, k=6, date_from=None, date_to=None, coin=None, method="rrf"):
        start = retrieve._to_datetime(date_from, end_of_day=False)
        end = retrieve._to_datetime(date_to, end_of_day=True)
        words = set(query.lower().split())
        hits = []
        for d in docs:
            if (start and d["published_dt"] < start) or (end and d["published_dt"] > end):
                continue
            if coin and coin not in store.coins_mentioned(d["text"]):
                continue
            overlap = len(words & set(d["text"].lower().replace(".", "").split()))
            hits.append({"title": d["title"], "source": d["source"], "url": d["url"], "date": d["published"],
                         "text": d["text"], "raw_sim": round(0.35 + 0.1 * overlap, 3),
                         "score": round(0.02 + 0.01 * overlap, 4)})
        return sorted(hits, key=lambda h: -h["score"])[:k]
    return search


def use_temp_db(tmp_path, monkeypatch) -> None:
    """Point every loader at tmp_path/news.db and drop any cached index."""
    monkeypatch.setattr(store, "DB_PATH", tmp_path / "news.db")
    monkeypatch.setattr(retrieve, "INDEX_JSON", None)
    monkeypatch.setattr(retrieve, "_index", None)
    monkeypatch.setattr(retrieve, "_index_key", None)
    monkeypatch.setattr(answer_mod, "PRICES_JSON", None)


@pytest.fixture
def db(tmp_path, monkeypatch):
    """An empty database at a temporary path, used by every loader."""
    use_temp_db(tmp_path, monkeypatch)
    conn = store.connect()
    yield conn
    conn.close()


@pytest.fixture
def fake_env(tmp_path, monkeypatch) -> FakeEnv:
    today = datetime.now(UTC).date()
    docs = []
    for ago, source, title in ARTICLES:
        published = datetime.combine(today - timedelta(days=ago), time(14, 30), UTC)
        docs.append({"title": title, "source": source, "url": f"https://example.com/{ago}",
                     "published": published.isoformat(), "published_dt": published,
                     "text": f"{title}. Body text for the test."})
    env = FakeEnv(today=today, docs=docs, prices=_prices(today))

    use_temp_db(tmp_path, monkeypatch)
    conn = store.connect()
    store.add_articles(conn, [{**d, "text": "Body text for the test."} for d in docs])
    ids = [r["id"] for r in store.articles_without_embedding(conn)]
    store.set_embeddings(conn, ids, np.zeros((len(ids), store.EMBEDDING_DIM)), MODEL_NAME)
    for coin, rows in env.prices["coins"].items():
        store.upsert_prices(conn, coin, [(r["date"], r["price_usd"]) for r in rows])
    with conn:
        store.set_meta(conn, "prices_fetched_at", env.prices["fetched_at"])
    conn.close()

    def fake_retrieve(question, k=8, date_from=None, date_to=None):
        return [{"title": d["title"], "source": d["source"], "url": d["url"],
                 "date": d["published"], "text": d["text"], "raw_sim": 0.62 - 0.1 * i,
                 "score": 0.03 - 0.005 * i} for i, d in enumerate(docs)]

    def fake_structured(prompt):
        env.structured_calls += 1
        if env.structured_replies:
            return env.structured_replies.pop(0)
        return env.reply(env.good_answer())

    def fake_text(prompt):
        env.text_calls += 1
        return env.text_reply

    def fake_research(system, messages):
        env.research_calls += 1
        env.research_messages.append(list(messages))
        turn = env.research_script.pop(0) if env.research_script else []
        response = research_response(turn, env.research_calls)
        answer_mod.record_usage(response, "research")
        return response

    def fake_verifier(prompt):
        env.verify_calls += 1
        if env.verifier_error:
            raise RuntimeError(env.verifier_error)
        claims = re.findall(r"^(c\d+) \| (.*)$", prompt, re.M)
        env.verified_claims.append([t for _, t in claims])
        judge = env.judge or (lambda text: "supported")
        return json.dumps({"verdicts": [{"id": i, "verdict": judge(t), "reason": "test"}
                                        for i, t in claims]}), "end_turn"

    monkeypatch.setattr(verify_mod, "call_verifier", fake_verifier)
    monkeypatch.setattr(answer_mod, "retrieve", fake_retrieve)
    monkeypatch.setattr(tools_mod, "retrieve", fake_search(docs))
    monkeypatch.setattr(agent_mod, "call_research", fake_research)
    monkeypatch.setattr(answer_mod, "call_claude_structured", fake_structured)
    monkeypatch.setattr(answer_mod, "call_claude", fake_text)
    return env
