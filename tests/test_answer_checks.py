"""The post-generation checks in answer.py: causal wording and citation numbers."""

import pytest

from answer import BANNED_PHRASES, extract_citations, find_banned_phrases


# ---------- causal-word checker ----------

@pytest.mark.parametrize("phrase", BANNED_PHRASES)
def test_every_banned_phrase_is_caught(phrase):
    assert find_banned_phrases(f"Bitcoin fell, which {phrase} panic.")


@pytest.mark.parametrize("sentence, expected", [
    ("The drop was caused by leverage.", ["caused by"]),   # longest match wins
    ("ETF outflows DROVE prices lower.", ["drove"]),       # case-insensitive
    ("It sparked selling and led to liquidations.", ["led to", "sparked"]),
])
def test_reports_the_matched_phrases(sentence, expected):
    assert find_banned_phrases(sentence) == expected


@pytest.mark.parametrize("sentence", [
    "Bitcoin fell 14% on Dec 4, which coincided with an AI stock selloff [1].",
    "CoinDesk reported the drop alongside news of quantum fears [2].",
    "The fall came as traditional risk markets tumbled [3].",
])
def test_timing_language_passes(sentence):
    assert find_banned_phrases(sentence) == []


def test_matches_whole_words_only():
    # "causeway" and "uncaused" contain "cause"; "redrove" is not "drove" as a word.
    assert find_banned_phrases("An uncaused event near the causeway; he redrove it.") == []


# ---------- citation-number checker ----------

ARTICLES = [
    {"title": f"Article {i}", "source": "Test", "url": f"https://example.com/{i}",
     "date": "2026-12-04T12:00:00+00:00"}
    for i in range(1, 4)
]


def test_valid_citations_in_first_cited_order_without_duplicates():
    cited, bad = extract_citations("A [2]. B [1][2]. C [3].", ARTICLES)
    assert [c["n"] for c in cited] == [2, 1, 3]
    assert cited[0]["url"] == "https://example.com/2"
    assert bad == []


def test_out_of_range_citations_are_reported():
    cited, bad = extract_citations("Real [1], invented [4] and [0].", ARTICLES)
    assert [c["n"] for c in cited] == [1]
    assert bad == [4, 0]


def test_no_citations():
    assert extract_citations("No sources here.", ARTICLES) == ([], [])


def test_bracketed_non_numbers_are_ignored():
    cited, bad = extract_citations("See [a] and [1b] and [ 2 ].", ARTICLES)
    assert cited == [] and bad == []
