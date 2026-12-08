"""SQLite storage for articles, embeddings and prices: data/news.db.

Tables:
    articles  one row per article. url_key (normalized URL) is unique, so adding the
              same article twice does nothing. embedding is NULL until index.py runs.
    prices    one CoinGecko 00:00 UTC price per coin per day.
    meta      key/value: when prices were fetched, the latest intraday price per
              coin, and the embedding model the stored vectors came from.

Every write is idempotent (INSERT OR IGNORE / upsert), so ingest can run any number
of times. This is the only module that writes SQL.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterable
from datetime import UTC, date, datetime, timedelta
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

DB_PATH = Path(__file__).parent / "data" / "news.db"
SCHEMA_VERSION = 1
TITLE_SIMILARITY = 0.9          # titles at least this similar count as duplicates
TITLE_WINDOW = timedelta(days=2)  # ...when published within this many days of each other
EMBEDDING_DIM = 384

COIN_PATTERNS = {
    "BTC": re.compile(r"\b(bitcoin|btc)\b", re.I),
    "ETH": re.compile(r"\b(ether|ethereum|eth)\b", re.I),
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS articles (
    id           INTEGER PRIMARY KEY,
    url          TEXT NOT NULL,
    url_key      TEXT NOT NULL UNIQUE,      -- normalized URL, for deduplication
    title        TEXT NOT NULL,
    source       TEXT NOT NULL,
    published_at TEXT NOT NULL,             -- ISO 8601, UTC
    text         TEXT NOT NULL DEFAULT '',
    coins        TEXT NOT NULL DEFAULT '[]',  -- JSON list, e.g. ["BTC", "ETH"]
    fetched_at   TEXT NOT NULL,
    embedding    BLOB                       -- float32 x 384, NULL until indexed
);
CREATE INDEX IF NOT EXISTS articles_published ON articles(published_at);
CREATE TABLE IF NOT EXISTS prices (
    coin      TEXT NOT NULL,
    date      TEXT NOT NULL,                -- YYYY-MM-DD; the price at 00:00 UTC
    price_usd REAL NOT NULL,
    PRIMARY KEY (coin, date)
);
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


# ---------- connection ----------

def connect(path: Path | str | None = None) -> sqlite3.Connection:
    """Open (and if needed create) the database. Uses DB_PATH unless a path is given."""
    path = Path(path or DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    if conn.execute("PRAGMA user_version").fetchone()[0] != SCHEMA_VERSION:
        # Only on a new or older database: writing the pragma rewrites the file header
        # even when the value is the same, which would change the frozen eval fixtures.
        conn.executescript(SCHEMA)
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    return conn


def get_meta(conn: sqlite3.Connection, key: str, default: str | None = None) -> str | None:
    row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else default


def set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute("INSERT INTO meta (key, value) VALUES (?, ?) "
                 "ON CONFLICT(key) DO UPDATE SET value = excluded.value", (key, value))


# ---------- articles ----------

def normalize_url(url: str) -> str:
    return url.split("?")[0].split("#")[0].rstrip("/").lower()


def normalize_title(title: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", title.lower()).strip()


def coins_mentioned(*texts: str) -> list[str]:
    joined = " ".join(texts)
    return [coin for coin, pattern in COIN_PATTERNS.items() if pattern.search(joined)]


def utc_iso(value: str | datetime) -> str:
    """One timestamp format everywhere, so text comparison orders correctly."""
    t = datetime.fromisoformat(value) if isinstance(value, str) else value
    t = t.replace(tzinfo=UTC) if t.tzinfo is None else t.astimezone(UTC)
    return t.isoformat(timespec="seconds")


def _similar_title_nearby(conn: sqlite3.Connection, title: str, published: datetime) -> bool:
    rows = conn.execute(
        "SELECT title FROM articles WHERE published_at BETWEEN ? AND ?",
        (utc_iso(published - TITLE_WINDOW), utc_iso(published + TITLE_WINDOW)),
    )
    key = normalize_title(title)
    return any(SequenceMatcher(None, key, normalize_title(r["title"])).ratio() >= TITLE_SIMILARITY
               for r in rows)


def add_articles(conn: sqlite3.Connection, articles: Iterable[dict]) -> int:
    """Insert articles not stored yet; returns how many were new.

    Each dict needs title, url, published (ISO), source and optionally text/summary.
    Skips a repeated URL, and a near-identical title published within TITLE_WINDOW
    (the same story syndicated under another URL). The first stored copy wins.
    """
    fetched_at = utc_iso(datetime.now(UTC))
    added = 0
    with conn:
        for a in articles:
            key = normalize_url(a["url"])
            if conn.execute("SELECT 1 FROM articles WHERE url_key = ?", (key,)).fetchone():
                continue
            published = datetime.fromisoformat(utc_iso(a["published"]))
            if _similar_title_nearby(conn, a["title"], published):
                continue
            text = a.get("text") or a.get("summary") or ""
            conn.execute(
                "INSERT INTO articles (url, url_key, title, source, published_at, text, coins, fetched_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (a["url"], key, a["title"], a["source"], utc_iso(published), text,
                 json.dumps(coins_mentioned(a["title"], text)), fetched_at),
            )
            added += 1
    return added


def article_count(conn: sqlite3.Connection) -> int:
    return conn.execute("SELECT COUNT(*) FROM articles").fetchone()[0]


def articles_without_embedding(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT id, title, text FROM articles WHERE embedding IS NULL ORDER BY id").fetchall()


def set_embeddings(conn: sqlite3.Connection, ids: list[int], vectors: np.ndarray, model: str) -> None:
    with conn:
        rows = [(np.asarray(v, dtype=np.float32).tobytes(), i) for i, v in zip(ids, vectors, strict=True)]
        conn.executemany("UPDATE articles SET embedding = ? WHERE id = ?", rows)
        set_meta(conn, "embedding_model", model)


def clear_embeddings(conn: sqlite3.Connection) -> None:
    with conn:
        conn.execute("UPDATE articles SET embedding = NULL")


def load_articles(conn: sqlite3.Connection) -> tuple[list[dict], np.ndarray]:
    """Embedded articles, newest first (as the old JSON index), and their vectors (same order).

    Articles without an embedding yet are left out: they can't be searched.
    """
    rows = conn.execute(
        "SELECT url, title, source, published_at, text, coins, embedding FROM articles "
        "WHERE embedding IS NOT NULL ORDER BY published_at DESC, id").fetchall()
    docs = [{"url": r["url"], "title": r["title"], "source": r["source"],
             "published": r["published_at"], "text": r["text"], "coins": json.loads(r["coins"])}
            for r in rows]
    if not rows:
        return docs, np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
    return docs, np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])


# ---------- prices ----------

def upsert_prices(conn: sqlite3.Connection, coin: str, rows: Iterable[tuple[str, float]]) -> int:
    """Store (date, price) rows for a coin; a later value for the same day replaces it."""
    rows = list(rows)
    with conn:
        conn.executemany(
            "INSERT INTO prices (coin, date, price_usd) VALUES (?, ?, ?) "
            "ON CONFLICT(coin, date) DO UPDATE SET price_usd = excluded.price_usd",
            [(coin, d, p) for d, p in rows])
    return len(rows)


def price_span(conn: sqlite3.Connection, coin: str) -> tuple[date, date] | None:
    """First and last stored day for a coin, or None if it has no prices."""
    row = conn.execute("SELECT MIN(date) AS a, MAX(date) AS b FROM prices WHERE coin = ?", (coin,)).fetchone()
    return (date.fromisoformat(row["a"]), date.fromisoformat(row["b"])) if row["a"] else None


def last_price_date(conn: sqlite3.Connection, coin: str) -> date | None:
    span = price_span(conn, coin)
    return span[1] if span else None


def set_latest_price(conn: sqlite3.Connection, coin: str, time: datetime, price: float) -> None:
    with conn:
        set_meta(conn, f"latest_price:{coin}", json.dumps({"time": utc_iso(time), "price_usd": price}))


def load_prices(conn: sqlite3.Connection) -> dict:
    """Prices in the shape the app and answer.py use:
    {"fetched_at", "coins": {coin: [{"time", "date", "price_usd"}, ...]}}.

    Daily 00:00 points, plus the latest intraday price at the end when it is newer.
    """
    coins: dict[str, list[dict]] = {}
    for r in conn.execute("SELECT coin, date, price_usd FROM prices ORDER BY coin, date"):
        coins.setdefault(r["coin"], []).append({
            "time": f"{r['date']}T00:00:00+00:00", "date": r["date"], "price_usd": r["price_usd"]})
    for coin, points in coins.items():
        latest = get_meta(conn, f"latest_price:{coin}")
        if latest:
            p = json.loads(latest)
            if p["time"] > points[-1]["time"]:
                points.append({"time": p["time"], "date": p["time"][:10], "price_usd": p["price_usd"]})
    return {"source": "CoinGecko", "vs_currency": "usd",
            "fetched_at": get_meta(conn, "prices_fetched_at", ""), "coins": coins}
