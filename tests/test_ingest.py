"""ingest.py: URL cleanup, incremental article and price ingest, failing on empty feeds.

No network: fetch_feed and fetch_market_chart are replaced with fakes, and the
database is a temporary file.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta

import pytest
import requests

import ingest
import store
from ingest import clean_url, normalize_title, normalize_url

TODAY = date(2026, 12, 7)


def test_clean_url_drops_only_utm_parameters():
    url = "https://cointelegraph.com/news/x?utm_source=rss_feed&utm_medium=rss&id=7#top"
    assert clean_url(url) == "https://cointelegraph.com/news/x?id=7"


def test_clean_url_leaves_plain_urls_alone():
    assert clean_url("https://decrypt.co/384578/bitcoin") == "https://decrypt.co/384578/bitcoin"


def test_normalize_url_ignores_query_fragment_trailing_slash_and_case():
    assert normalize_url("https://X.com/A/?ref=1#c") == normalize_url("https://x.com/a")


def test_normalize_title_strips_punctuation_and_case():
    assert normalize_title("Bitcoin Falls Below $45K!") == "bitcoin falls below 45k"


# ---------- prices ----------

def chart(days: int, today: date = TODAY, now: bool = True) -> list[tuple[datetime, float]]:
    """CoinGecko's daily shape: 00:00 points for the past `days` days, then "now"."""
    points = [(datetime.combine(today - timedelta(days=ago), time.min, UTC), 1000.0 + ago)
              for ago in range(days, -1, -1)]
    if now:
        points.append((datetime.combine(today, time(8, 15), UTC), 999.5))
    return points


def refused(status: int) -> requests.HTTPError:
    resp = requests.Response()
    resp.status_code = status
    return requests.HTTPError(f"{status} refused", response=resp)


class FakeCoinGecko:
    def __init__(self, max_days: int = 365):
        self.max_days, self.requests = max_days, []

    def __call__(self, coin_id, days, api_key):
        self.requests.append((coin_id, days))
        if days > self.max_days:
            raise refused(401)
        return chart(days)


def test_split_points_keeps_midnight_rows_and_the_now_point():
    daily, latest = ingest.split_points(chart(2))
    assert daily == [("2026-12-05", 1002.0), ("2026-12-06", 1001.0), ("2026-12-07", 1000.0)]
    assert latest == (datetime(2026, 12, 7, 8, 15, tzinfo=UTC), 999.5)
    assert ingest.split_points(chart(1, now=False))[1] is None


def test_days_to_request():
    def span(first_ago: int, last_ago: int):
        return TODAY - timedelta(days=first_ago), TODAY - timedelta(days=last_ago)

    assert ingest.days_to_request(None, False, TODAY) == ingest.BACKFILL_DAYS
    assert ingest.days_to_request(span(6, 1), False, TODAY) == ingest.BACKFILL_DAYS  # imported only
    assert ingest.days_to_request(span(364, 0), True, TODAY) == (2,)
    assert ingest.days_to_request(span(400, 10), True, TODAY) == (11,)


def test_first_run_backfills_falling_back_to_the_allowed_range(db, monkeypatch):
    fake = FakeCoinGecko(max_days=365)
    monkeypatch.setattr(ingest, "fetch_market_chart", fake)
    report = ingest.update_prices(db, "BTC", "bitcoin", None, TODAY)
    assert fake.requests == [("bitcoin", 730), ("bitcoin", 365)]
    assert "stored 366" in report
    assert store.last_price_date(db, "BTC") == TODAY


def test_later_runs_only_fetch_new_days(db, monkeypatch):
    store.upsert_prices(db, "BTC", [((TODAY - timedelta(days=ago)).isoformat(), 1.0) for ago in (365, 3)])
    store.set_meta(db, "price_backfill:BTC", "365 days")
    fake = FakeCoinGecko()
    monkeypatch.setattr(ingest, "fetch_market_chart", fake)
    ingest.update_prices(db, "BTC", "bitcoin", None, TODAY)
    assert fake.requests == [("bitcoin", 4)]
    rows = db.execute("SELECT COUNT(*) FROM prices WHERE coin = 'BTC'").fetchone()[0]
    assert rows == 6  # the oldest day, plus the last stored day (re-fetched) through today


def test_a_few_imported_days_still_trigger_the_backfill(db, monkeypatch):
    imported = [((TODAY - timedelta(days=ago)).isoformat(), 1.0) for ago in range(6, 0, -1)]
    store.upsert_prices(db, "BTC", imported)
    fake = FakeCoinGecko()
    monkeypatch.setattr(ingest, "fetch_market_chart", fake)
    ingest.update_prices(db, "BTC", "bitcoin", None, TODAY)
    assert fake.requests[-1] == ("bitcoin", 365)
    assert store.price_span(db, "BTC") == (TODAY - timedelta(days=365), TODAY)

    fake.requests.clear()  # the next day's run only fetches the new days
    ingest.update_prices(db, "BTC", "bitcoin", None, TODAY + timedelta(days=1))
    assert fake.requests == [("bitcoin", 2)]


class FakeResponse:
    def __init__(self, status: int, body: bytes = b"<rss/>"):
        self.status_code, self.content, self.headers = status, body, {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise refused(self.status_code)


def test_feed_is_retried_once_after_a_rate_limit(monkeypatch):
    replies = [FakeResponse(429), FakeResponse(200)]
    monkeypatch.setattr(ingest.requests, "get", lambda url, **kw: replies.pop(0))
    monkeypatch.setattr(ingest.time, "sleep", lambda s: None)
    assert ingest.get_with_retry("https://x.com/rss").status_code == 200
    assert replies == []


def test_feed_still_failing_after_the_retry_raises(monkeypatch):
    replies = [FakeResponse(503), FakeResponse(503), FakeResponse(200)]
    monkeypatch.setattr(ingest.requests, "get", lambda url, **kw: replies.pop(0))
    monkeypatch.setattr(ingest.time, "sleep", lambda s: None)
    with pytest.raises(requests.HTTPError):
        ingest.get_with_retry("https://x.com/rss")


def test_other_http_errors_are_not_retried(db, monkeypatch):
    def fail(coin_id, days, api_key):
        raise refused(500)
    monkeypatch.setattr(ingest, "fetch_market_chart", fail)
    with pytest.raises(requests.HTTPError):
        ingest.update_prices(db, "BTC", "bitcoin", None, TODAY)


# ---------- full runs ----------

FEED_ITEMS = {
    "CoinDesk": [("https://coindesk.com/a?utm_source=rss", "Bitcoin slips below $90,000")],
    "Cointelegraph": [("https://cointelegraph.com/b", "Ether staking deposits rise"),
                      ("https://cointelegraph.com/c", "Trump Media adds bitcoin")],
    "Decrypt": [("https://decrypt.co/d", "Solana outage resolved")],
}


@pytest.fixture
def offline(db, monkeypatch):
    """Fake feeds and CoinGecko; returns the dict of feed items to edit per test."""
    items = {k: list(v) for k, v in FEED_ITEMS.items()}

    def fake_feed(source, url):
        return [{"title": t, "url": clean_url(u), "published": "2026-12-06T12:00:00+00:00",
                 "source": source, "summary": t, "text": t} for u, t in items[source]]

    monkeypatch.setattr(ingest, "fetch_feed", fake_feed)
    monkeypatch.setattr(ingest, "fetch_market_chart", FakeCoinGecko())
    monkeypatch.setattr(ingest.time, "sleep", lambda s: None)
    monkeypatch.setattr(ingest, "load_dotenv", lambda: None)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    return items


def test_running_ingest_twice_adds_nothing_the_second_time(offline, capsys):
    assert ingest.main() == 0
    first = capsys.readouterr().out
    assert "Cointelegraph  fetched   2, new   2" in first and "4 articles stored" in first

    assert ingest.main() == 0
    second = capsys.readouterr().out
    assert second.count("new   0") == 3 and "4 articles stored" in second
    conn = store.connect()
    assert store.article_count(conn) == 4
    assert conn.execute("SELECT COUNT(*) FROM prices").fetchone()[0] == 2 * 366
    conn.close()


def test_empty_feed_fails_the_run_but_keeps_the_rest(offline, monkeypatch, capsys):
    offline["Decrypt"] = []
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    assert ingest.main() == 1
    out = capsys.readouterr().out
    assert "::error title=ingest::Decrypt feed returned no items" in out
    conn = store.connect()
    assert store.article_count(conn) == 3  # the other feeds were still saved
    conn.close()


def test_failed_feed_and_failed_prices_fail_the_run(offline, monkeypatch, capsys):
    def broken_feed(source, url):
        raise requests.ConnectionError("no route")

    def broken_prices(coin_id, days, api_key):
        raise requests.ConnectionError("timeout")

    monkeypatch.setattr(ingest, "fetch_feed", broken_feed)
    monkeypatch.setattr(ingest, "fetch_market_chart", broken_prices)
    assert ingest.main() == 1
    out = capsys.readouterr().out
    assert "CoinDesk feed failed" in out and "CoinGecko BTC failed" in out
