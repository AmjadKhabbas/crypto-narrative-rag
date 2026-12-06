"""Deduplication and URL cleanup in ingest.py."""

from ingest import clean_url, deduplicate, normalize_title, normalize_url


def article(url: str, title: str) -> dict:
    return {"url": url, "title": title}


def test_clean_url_drops_only_utm_parameters():
    url = "https://cointelegraph.com/news/x?utm_source=rss_feed&utm_medium=rss&id=7#top"
    assert clean_url(url) == "https://cointelegraph.com/news/x?id=7"


def test_clean_url_leaves_plain_urls_alone():
    assert clean_url("https://decrypt.co/384578/bitcoin") == "https://decrypt.co/384578/bitcoin"


def test_normalize_url_ignores_query_fragment_trailing_slash_and_case():
    assert normalize_url("https://X.com/A/?ref=1#c") == normalize_url("https://x.com/a")


def test_normalize_title_strips_punctuation_and_case():
    assert normalize_title("Bitcoin Falls Below $45K!") == "bitcoin falls below 45k"


def test_dedup_removes_same_url_keeping_first():
    items = [
        article("https://x.com/a?utm_source=rss", "First title"),
        article("https://x.com/a", "A completely different title"),
    ]
    assert deduplicate(items) == [items[0]]


def test_dedup_removes_near_identical_titles_from_other_urls():
    items = [
        article("https://coindesk.com/1", "Bitcoin falls below $45,000 as fear spikes"),
        article("https://decrypt.co/2", "Bitcoin Falls Below $45,000 as Fear Spikes!"),
    ]
    assert deduplicate(items) == [items[0]]


def test_dedup_keeps_related_but_different_stories():
    items = [
        article("https://coindesk.com/1", "Bitcoin falls below $50,000"),
        article("https://coindesk.com/2", "Bitcoin adds to plunge, falling under $46,000"),
        article("https://coindesk.com/3", "Ether ETF sees record outflows"),
    ]
    assert deduplicate(items) == items


def test_dedup_handles_empty_input():
    assert deduplicate([]) == []
