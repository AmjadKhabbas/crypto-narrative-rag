"""Fetch the last 7 days of crypto news (RSS) and BTC/ETH daily prices (CoinGecko).

Writes data/articles.json and data/prices.json.

Usage:
    python ingest.py
"""

from __future__ import annotations

import calendar
import json
import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from html import unescape
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import feedparser
import requests
from dotenv import load_dotenv

DATA_DIR = Path(__file__).parent / "data"
ARTICLES_PATH = DATA_DIR / "articles.json"
PRICES_PATH = DATA_DIR / "prices.json"

FEEDS = {
    "CoinDesk": "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "Cointelegraph": "https://cointelegraph.com/rss",
    "Decrypt": "https://decrypt.co/feed",
}
COINS = {"BTC": "bitcoin", "ETH": "ethereum"}
DAYS = 7
TITLE_SIMILARITY = 0.9  # titles at least this similar count as duplicates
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
    return datetime.fromtimestamp(calendar.timegm(parsed), tz=timezone.utc)


def entry_text(entry) -> str:
    """Prefer the full content if the feed includes it, else the summary."""
    content = entry.get("content") or [{}]
    return strip_html(content[0].get("value", "")) or strip_html(entry.get("summary", ""))


def clean_url(url: str) -> str:
    """Drop utm_* tracking parameters so citations show the plain article link."""
    parts = urlsplit(url.strip())
    query = [(k, v) for k, v in parse_qsl(parts.query) if not k.lower().startswith("utm_")]
    return urlunsplit(parts._replace(query=urlencode(query), fragment=""))


def fetch_feed(source: str, url: str) -> list[dict]:
    resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT)
    resp.raise_for_status()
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


def normalize_url(url: str) -> str:
    return url.split("?")[0].split("#")[0].rstrip("/").lower()


def normalize_title(title: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", title.lower()).strip()


def deduplicate(articles: list[dict]) -> list[dict]:
    """Drop repeated URLs and near-identical titles, keeping the first seen."""
    kept: list[dict] = []
    seen_urls: set[str] = set()
    seen_titles: list[str] = []
    for a in articles:
        url = normalize_url(a["url"])
        title = normalize_title(a["title"])
        if url in seen_urls:
            continue
        if any(SequenceMatcher(None, title, t).ratio() >= TITLE_SIMILARITY for t in seen_titles):
            continue
        seen_urls.add(url)
        seen_titles.append(title)
        kept.append(a)
    return kept


def load_previous_articles() -> list[dict]:
    """Articles saved by earlier runs. Feeds only hold their latest ~25-40 items
    (a few days), so keeping old ones is how the file covers a full 7 days."""
    if not ARTICLES_PATH.exists():
        return []
    articles = json.loads(ARTICLES_PATH.read_text(encoding="utf-8"))
    for a in articles:
        a["url"] = clean_url(a["url"])
    return articles


def ingest_articles(cutoff: datetime) -> tuple[list[dict], dict[str, int]]:
    fetched: list[dict] = []
    per_source: dict[str, int] = {}
    for source, url in FEEDS.items():
        try:
            items = fetch_feed(source, url)
        except requests.RequestException as e:
            print(f"  ! {source}: {e}")
            items = []
        per_source[source] = len(items)
        fetched.extend(items)

    previous = load_previous_articles()
    # Fresh copies go first so they win over older saved copies of the same URL.
    recent = [a for a in fetched + previous if datetime.fromisoformat(a["published"]) >= cutoff]
    articles = deduplicate(recent)
    articles.sort(key=lambda a: a["published"], reverse=True)
    stats = {**per_source, "_fetched": len(fetched), "_previous": len(previous), "_recent": len(recent)}
    return articles, stats


# ---------- prices ----------

def fetch_daily_prices(coin_id: str, api_key: str | None) -> list[dict]:
    headers = {"User-Agent": USER_AGENT}
    if api_key:
        headers["x-cg-demo-api-key"] = api_key
    for attempt in range(3):
        resp = requests.get(
            f"https://api.coingecko.com/api/v3/coins/{coin_id}/market_chart",
            params={"vs_currency": "usd", "days": DAYS, "interval": "daily"},
            headers=headers,
            timeout=TIMEOUT,
        )
        if resp.status_code != 429 or attempt == 2:
            break
        wait = int(resp.headers.get("Retry-After", 0)) or 20 * (attempt + 1)
        print(f"  CoinGecko rate limit, retrying {coin_id} in {wait}s...")
        time.sleep(wait)
    resp.raise_for_status()
    # One point per day at 00:00 UTC, plus a final point for "now".
    # Keep the exact time: the 00:00 price of day D+1 is the close of day D.
    rows = []
    for ms, price in resp.json()["prices"]:
        t = datetime.fromtimestamp(ms / 1000, tz=timezone.utc)
        rows.append({"time": t.isoformat(), "date": t.date().isoformat(), "price_usd": round(price, 2)})
    return rows


def ingest_prices() -> dict:
    api_key = os.getenv("COINGECKO_API_KEY") or None
    previous = {}
    if PRICES_PATH.exists():
        previous = json.loads(PRICES_PATH.read_text(encoding="utf-8")).get("coins", {})
    prices = {}
    for i, (symbol, coin_id) in enumerate(COINS.items()):
        if i:
            time.sleep(2)  # be gentle with the free tier
        try:
            prices[symbol] = fetch_daily_prices(coin_id, api_key)
        except requests.RequestException as e:
            # Keep the last good data rather than overwriting it with nothing.
            prices[symbol] = previous.get(symbol, [])
            print(f"  ! CoinGecko {symbol}: {e} (kept {len(prices[symbol])} saved days)")
    return {
        "source": "CoinGecko",
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "vs_currency": "usd",
        "coins": prices,
    }


# ---------- main ----------

def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # titles contain curly quotes and emoji
    load_dotenv()
    cutoff = datetime.now(timezone.utc) - timedelta(days=DAYS)

    print("Fetching RSS feeds...")
    articles, stats = ingest_articles(cutoff)
    for source in FEEDS:
        kept = sum(a["source"] == source for a in articles)
        print(f"  {source:<14} fetched {stats[source]:>3}, kept {kept:>3}")
    print(f"  fetched {stats['_fetched']} + {stats['_previous']} saved earlier; "
          f"{stats['_recent']} within {DAYS} days; {len(articles)} after dedup")
    if articles:
        print(f"  covering {articles[-1]['published'][:10]} to {articles[0]['published'][:10]}")
    save_json(ARTICLES_PATH, articles)

    print("Fetching CoinGecko prices...")
    prices = ingest_prices()
    for symbol, rows in prices["coins"].items():
        if rows:
            print(f"  {symbol}: {len(rows)} points, {rows[0]['time'][:16]} ${rows[0]['price_usd']:,} "
                  f"-> {rows[-1]['time'][:16]} ${rows[-1]['price_usd']:,}")
        else:
            print(f"  {symbol}: no data")
    save_json(PRICES_PATH, prices)

    print("Saved data/articles.json and data/prices.json")


if __name__ == "__main__":
    main()
