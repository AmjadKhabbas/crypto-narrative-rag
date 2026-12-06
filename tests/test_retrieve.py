"""RRF fusion, date filtering and retrieve() on a tiny in-memory index.

No embedding model is loaded: the index and the query embedder are replaced.
"""

from datetime import date, datetime, timedelta, timezone

import numpy as np
import pytest

import retrieve as R
from index import tokenize

UTC = timezone.utc


# ---------- rrf_fuse ----------

def test_rrf_scores_from_ranks_with_k_60():
    vector = np.array([0.9, 0.5, 0.1])   # ranks 1, 2, 3
    bm25 = np.array([1.0, 7.0, 3.0])     # ranks 3, 1, 2
    expected = np.array([1 / 61 + 1 / 63, 1 / 62 + 1 / 61, 1 / 63 + 1 / 62])
    assert np.allclose(R.rrf_fuse(vector, bm25), expected)


def test_rrf_ignores_score_scale():
    vector = np.array([0.9, 0.5, 0.1])
    bm25 = np.array([3.0, 2.0, 1.0])
    assert np.allclose(R.rrf_fuse(vector, bm25), R.rrf_fuse(vector, bm25 * 1000))


def test_rrf_rewards_agreement_between_lists():
    # 10 docs. Doc 0 is 1st by vector but last by BM25; doc 1 is 2nd in both.
    # 1/61 + 1/70 = 0.0307 < 2/62 = 0.0323, so consistent agreement wins.
    vector = np.array([1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1])
    bm25 = np.array([0.0, 9.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 10.0])
    fused = R.rrf_fuse(vector, bm25)
    assert fused[1] > fused[0]
    assert fused.argmax() == 1


def test_rrf_custom_k():
    assert np.allclose(R.rrf_fuse(np.array([2.0, 1.0]), k=0), [1.0, 0.5])


# ---------- date handling ----------

def doc(day: int, hour: int = 12) -> dict:
    return {"published_dt": datetime(2026, 12, day, hour, tzinfo=UTC)}


def test_to_datetime_date_string_covers_whole_day():
    start = R._to_datetime("2026-12-03", end_of_day=False)
    end = R._to_datetime("2026-12-03", end_of_day=True)
    assert start == datetime(2026, 12, 3, 0, 0, tzinfo=UTC)
    assert end.date() == date(2026, 12, 3) and end.hour == 23 and end.minute == 59


def test_to_datetime_accepts_none_dates_and_naive_datetimes():
    assert R._to_datetime(None, end_of_day=False) is None
    assert R._to_datetime(date(2026, 12, 3), end_of_day=False).tzinfo is not None
    assert R._to_datetime(datetime(2026, 12, 3, 8), end_of_day=False).tzinfo == UTC


def test_filter_by_date_is_inclusive_at_both_ends():
    docs = [doc(1), doc(2, 0), doc(3), doc(4, 23), doc(5)]
    start = R._to_datetime("2026-12-02", end_of_day=False)
    end = R._to_datetime("2026-12-04", end_of_day=True)
    assert R.filter_by_date(docs, start, end) == [1, 2, 3]


def test_filter_by_date_open_ended():
    docs = [doc(1), doc(3), doc(5)]
    assert R.filter_by_date(docs, None, None) == [0, 1, 2]
    assert R.filter_by_date(docs, R._to_datetime("2026-12-03", False), None) == [1, 2]
    assert R.filter_by_date(docs, None, R._to_datetime("2026-12-03", True)) == [0, 1]


# ---------- retrieve() end to end on a fake index ----------

@pytest.fixture
def fake_index(monkeypatch):
    """Four articles with hand-made 2-d 'embeddings'; the query embeds to [1, 0]."""
    base = datetime(2026, 12, 4, 12, tzinfo=UTC)
    rows = [
        ("Bitcoin falls below $50,000", [1.0, 0.0], base),
        ("Bitcoin slides as fear spikes", [0.9, 0.436], base - timedelta(days=1)),
        ("Ethereum upgrade delayed", [0.0, 1.0], base - timedelta(days=2)),
        ("Old bitcoin story", [1.0, 0.0], base - timedelta(days=30)),
    ]
    docs = []
    for i, (title, _, published) in enumerate(rows):
        docs.append({
            "title": title, "source": "Test", "url": f"https://example.com/{i}",
            "published": published.isoformat(), "published_dt": published,
            "text": title, "tokens": tokenize(title),
        })
    vectors = np.array([v for _, v, _ in rows], dtype=np.float32)
    monkeypatch.setattr(R, "_index", (docs, vectors))
    monkeypatch.setattr(R, "embed", lambda texts: np.array([[1.0, 0.0]], dtype=np.float32))
    return docs


@pytest.mark.parametrize("method", R.METHODS)
def test_retrieve_applies_date_filter_before_ranking(fake_index, method):
    results = R.retrieve("bitcoin falls", k=10, date_from="2026-12-01",
                         date_to="2026-12-05", method=method)
    urls = [r["url"] for r in results]
    assert "https://example.com/3" not in urls          # 30 days old: filtered out
    assert len(urls) == 3
    assert urls[0] == "https://example.com/0"           # best on both signals


def test_retrieve_returns_raw_similarity_and_fields(fake_index):
    top = R.retrieve("bitcoin falls", k=1, date_from="2026-12-01", date_to="2026-12-05")[0]
    assert set(top) >= {"title", "source", "url", "date", "score", "raw_sim", "text"}
    assert top["raw_sim"] == pytest.approx(1.0)


def test_retrieve_empty_window_returns_nothing(fake_index):
    assert R.retrieve("bitcoin", date_from="2027-01-01", date_to="2027-01-02") == []


def test_retrieve_rejects_unknown_method(fake_index):
    with pytest.raises(ValueError):
        R.retrieve("bitcoin", method="magic")
