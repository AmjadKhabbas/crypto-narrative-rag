"""Fetch crypto news (RSS) and BTC/ETH daily prices (CoinGecko) into data/news.db.

Incremental and idempotent: only articles not stored yet are added (by URL, or a
near-identical title within two days), and only missing price days are fetched. The
first run backfills daily prices as far back as CoinGecko's free tier allows.
Run `python index.py` afterwards to embed the new articles.

Exit code 1 (after saving whatever did arrive) if a feed returned no items or a
price fetch failed, so a scheduled run fails visibly.

Usage:
    python ingest.py
"""

from __future__ import annotations

import calendar
import os
import re
import sys
import time
from datetime import UTC, date, datetime
from html import unescape
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import feedparser
import requests
from dotenv import load_dotenv

import store
from store import normalize_title, normalize_url  # noqa: F401  (re-exported for callers and tests)

FEEDS = {
    "CoinDesk": "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "Cointelegraph": "https://cointelegraph.com/rss",
    "Decrypt": "https://decrypt.co/feed",
}
COINS = {"BTC": "bitcoin", "ETH": "ethereum"}
# Days of price history to request on the first run, longest first. CoinGecko's docs
# give the free (Demo/public) tier 365 days, its pricing page says 2 years; a range the
# tier doesn't cover is refused, and the next value is tried.
BACKFILL_DAYS = (730, 365)
USER_AGENT = "crypto-narrative-rag/0.1"
TIMEOUT = 20


# ---------- news ----------

def strip_html(html: str) -> str:
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", html, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", unescape(text)).strip()


def entry_published(entry) -> datetime | None:
    parsed = entry.get("published_parsed") or entry.get("updated_parsed")
    if not parsed:
        return None
    return datetime.fromtimestamp(calendar.timegm(parsed), tz=UTC)


def entry_text(entry) -> str:
    """Prefer the full content if the feed includes it, else the summary."""
    content = entry.get("content") or [{}]
    return strip_html(content[0].get("value", "")) or strip_html(entry.get("summary", ""))


def clean_url(url: str) -> str:
    """Drop utm_* tracking parameters so citations show the plain article link."""
    parts = urlsplit(url.strip())
    query = [(k, v) for k, v in parse_qsl(parts.query) if not k.lower().startswith("utm_")]
    return urlunsplit(parts._replace(query=urlencode(query), fragment=""))


def get_with_retry(url: str, attempts: int = 2, **kwargs) -> requests.Response:
    """GET, retrying once after a rate limit (429) or server error (5xx)."""
    for attempt in range(attempts):
        resp = requests.get(url, **kwargs)
        if (resp.status_code != 429 and resp.status_code < 500) or attempt + 1 == attempts:
            break
        wait = min(int(resp.headers.get("Retry-After", 0) or 0), 120) or 30
        print(f"  {resp.status_code} from {urlsplit(url).netloc}, retrying in {wait}s...")
        time.sleep(wait)
    resp.raise_for_status()
    return resp


def fetch_feed(source: str, url: str) -> list[dict]:
    resp = get_with_retry(url, headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT)
    # CoinDesk sends empty <dc:description/> and <content:encoded/> tags, which
    # feedparser lets overwrite the real <description>. Drop empty tags first.
    raw = re.sub(rb"<(dc:description|content:encoded)\s*/>", b"", resp.content)
    feed = feedparser.parse(raw)
    articles = []
    for entry in feed.entries:
        published = entry_published(entry)
        link = clean_url(entry.get("link", ""))
        title = strip_html(entry.get("title", ""))
        if not (published and link and title):
            continue
        articles.append({
            "title": title,
            "url": link,
            "published": published.isoformat(),
            "source": source,
            "summary": strip_html(entry.get("summary", ""))[:1000],
            "text": entry_text(entry),
        })
    return articles


def fetch_all_feeds() -> tuple[list[dict], dict[str, int], list[str]]:
    """Every feed's items, the item count per source, and problems (empty or failed feeds)."""
    fetched: list[dict] = []
    per_source: dict[str, int] = {}
    problems: list[str] = []
    for source, url in FEEDS.items():
        try:
            items = fetch_feed(source, url)
        except requests.RequestException as e:
            items = []
            problems.append(f"{source} feed failed: {e}")
        else:
            if not items:
                problems.append(f"{source} feed returned no items")
        per_source[source] = len(items)
        fetched.extend(items)
    return fetched, per_source, problems


# ---------- prices ----------

def fetch_market_chart(coin_id: str, days: int, api_key: str | None) -> list[tuple[datetime, float]]:
    """CoinGecko daily points: one at 00:00 UTC per day, then one for "now"."""
    headers = {"User-Agent": USER_AGENT}
    if api_key:
        headers["x-cg-demo-api-key"] = api_key
    for attempt in range(3):
        resp = requests.get(
            f"https://api.coingecko.com/api/v3/coins/{coin_id}/market_chart",
            params={"vs_currency": "usd", "days": days, "interval": "daily"},
            headers=headers,
            timeout=TIMEOUT,
        )
        if resp.status_code != 429 or attempt == 2:
            break
        wait = int(resp.headers.get("Retry-After", 0)) or 20 * (attempt + 1)
        print(f"  CoinGecko rate limit, retrying {coin_id} in {wait}s...")
        time.sleep(wait)
    resp.raise_for_status()
    return [(datetime.fromtimestamp(ms / 1000, tz=UTC), round(price, 2))
            for ms, price in resp.json()["prices"]]


def split_points(points: list[tuple[datetime, float]]) -> tuple[list[tuple[str, float]], tuple | None]:
    """(date, price) rows for the 00:00 UTC points, and the final intraday point if any.

    The 00:00 price of day D+1 is the close of day D, so only those are stored by date;
    the "now" point is kept separately and replaced on every run.
    """
    daily = [(t.date().isoformat(), p) for t, p in points if (t.hour, t.minute) == (0, 0)]
    latest = points[-1] if points and (points[-1][0].hour, points[-1][0].minute) != (0, 0) else None
    return daily, latest


def days_to_request(span: tuple[date, date] | None, backfilled: bool, today: date) -> tuple[int, ...]:
    """Backfill once per coin (also after importing a few days from the old JSON);
    afterwards fetch from the last stored day (re-fetched: it may have been partial)."""
    if span is None or not backfilled:
        return BACKFILL_DAYS
    return (max((today - span[1]).days + 1, 2),)


def update_prices(conn, symbol: str, coin_id: str, api_key: str | None, today: date) -> str:
    """Fetch and store the missing days for one coin; returns a one-line report."""
    backfilled = store.get_meta(conn, f"price_backfill:{symbol}") is not None
    tries = days_to_request(store.price_span(conn, symbol), backfilled, today)
    for i, days in enumerate(tries):
        try:
            points = fetch_market_chart(coin_id, days, api_key)
        except requests.HTTPError as e:
            refused = e.response is not None and e.response.status_code in (400, 401, 403, 422)
            if refused and i + 1 < len(tries):
                print(f"  {symbol}: {days} days refused ({e.response.status_code}), trying {tries[i + 1]}")
                continue
            raise
        break
    daily, latest = split_points(points)
    store.upsert_prices(conn, symbol, daily)
    if latest:
        store.set_latest_price(conn, symbol, *latest)
    if not backfilled and daily:
        with conn:  # remember the backfill (and how far back the free tier went)
            store.set_meta(conn, f"price_backfill:{symbol}", f"{days} days from {daily[0][0]}")
    span = f"{daily[0][0]} to {daily[-1][0]}" if daily else "no daily points"
    return f"{symbol}: requested {days} days, stored {len(daily)} ({span})"


def ingest_prices(conn, today: date) -> list[str]:
    """Update every coin; returns problems. A failed coin keeps its stored prices."""
    api_key = os.getenv("COINGECKO_API_KEY") or None
    problems = []
    for i, (symbol, coin_id) in enumerate(COINS.items()):
        if i:
            time.sleep(2)  # be gentle with the free tier
        try:
            print("  " + update_prices(conn, symbol, coin_id, api_key, today))
        except requests.RequestException as e:
            problems.append(f"CoinGecko {symbol} failed: {e} (kept stored prices)")
    with conn:
        store.set_meta(conn, "prices_fetched_at", store.utc_iso(datetime.now(UTC)))
    return problems


# ---------- main ----------

def report_problems(problems: list[str]) -> int:
    for p in problems:
        print(f"  ! {p}")
        if os.getenv("GITHUB_ACTIONS"):
            print(f"::error title=ingest::{p}")  # shows as an annotation on the run
    return 1 if problems else 0


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # titles contain curly quotes and emoji
    load_dotenv()
    conn = store.connect()
    if store.article_count(conn) == 0 and (store.DB_PATH.parent / "articles.json").exists():
        print("Empty database but data/articles.json exists: run `python migrate_json.py` "
              "to import it (safe to run at any time).")

    print("Fetching RSS feeds...")
    fetched, per_source, problems = fetch_all_feeds()
    for source in FEEDS:
        added = store.add_articles(conn, [a for a in fetched if a["source"] == source])
        print(f"  {source:<14} fetched {per_source[source]:>3}, new {added:>3}")
    print(f"  {store.article_count(conn)} articles stored")

    print("Fetching CoinGecko prices...")
    problems += ingest_prices(conn, datetime.now(UTC).date())
    conn.close()
    print(f"Saved {store.DB_PATH.name}. Run `python index.py` to embed new articles.")
    return report_problems(problems)


if __name__ == "__main__":
    sys.exit(main())
