"""resolve_time: the 20 eval phrases (evals/time_cases.json) plus edge cases. No network."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from timeparse import resolve_time

CASES = json.loads((Path(__file__).resolve().parent.parent / "evals" / "time_cases.json")
                   .read_text(encoding="utf-8"))
MONDAY = date(2026, 12, 7)


@pytest.mark.parametrize("case", CASES, ids=[f"{c['text']} @{c['today']}" for c in CASES])
def test_eval_phrases(case):
    r = resolve_time(case["text"], today=date.fromisoformat(case["today"]))
    if case["start"] is None:
        assert r is None
        return
    assert (r.start.isoformat(), r.end.isoformat()) == (case["start"], case["end"])
    if "label" in case:
        assert r.label == case["label"]


@pytest.mark.parametrize("text, start, end", [
    ("in the past month", "2026-11-08", "2026-12-07"),
    ("last weekend", "2026-12-05", "2026-12-06"),
    ("the past few days", "2026-12-05", "2026-12-07"),
    ("November 2025", "2025-11-01", "2025-11-30"),
    ("from Dec 2 to Dec 5", "2026-12-02", "2026-12-05"),
    ("between Dec 5 and Dec 2", "2026-12-02", "2026-12-05"),   # order doesn't matter
    ("since November", "2026-11-01", "2026-12-07"),
    ("2026-12-03", "2026-12-03", "2026-12-03"),
    ("two weeks ago", "2026-11-23", "2026-11-23"),
    ("on Monday", "2026-12-07", "2026-12-07"),                 # today is a Monday
    ("last Monday", "2026-11-30", "2026-11-30"),
    ("in December", "2026-12-01", "2026-12-07"),               # the current month ends today
    ("year to date", "2026-01-01", "2026-12-07"),
    ("last year", "2025-01-01", "2025-12-31"),
])
def test_more_phrases(text, start, end):
    r = resolve_time(text, today=MONDAY)
    assert (r.start.isoformat(), r.end.isoformat()) == (start, end)


@pytest.mark.parametrize("text", [
    "Why may ether rise?", "Is bitcoin down?", "What caused the crash?", "Explain staking",
])
def test_no_time_phrase(text):
    assert resolve_time(text, today=MONDAY) is None


def test_ranges_never_end_after_today():
    r = resolve_time("this month", today=MONDAY)
    assert r.end == MONDAY
    assert resolve_time("Q4", today=MONDAY).end == MONDAY


def test_label_and_phrase():
    r = resolve_time("Why did ether fall last week?", today=MONDAY)
    assert r.phrase == "last week" and r.rule == "last_week" and r.days == 7
    assert r.as_dict()["start"] == "2026-11-30"
