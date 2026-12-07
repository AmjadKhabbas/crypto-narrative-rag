"""Turn a time phrase ("last week", "in November", "Dec 4") into a UTC date range.

Deterministic: our own rules for ranges, dateparser for single dates, and a fixed
"today" (injectable, so tests and evals don't depend on the clock).

Conventions:
    weeks run Monday to Sunday
    "this week"            Monday to today; the label notes "week so far" under 3 days
    "last/previous week"   the previous Monday to Sunday
    "past week", "last 7 days", "recently", "lately"   the last 7 days, today included
    "past/last N days|weeks|months"   N days | 7N days | 30N days, today included
    "this month"           the 1st to today;  "last month": the previous calendar month
    "in November"          the most recent November that has started (to today if current)
    "this year", "YTD"     Jan 1 to today;     "last year": the previous calendar year
    "Q3 [2026]"            that quarter (the most recent one that has started)
    "the weekend"          the most recent Saturday-Sunday (so far, if it is the weekend)
    "Friday", "last Friday"  the most recent Friday (before today, for "last")
    "Dec 4", "4 December", "2026-12-04", "3 days ago"   that one day
    "since X"              X to today;  "between X and Y", "from X to Y": X to Y
Every range ends no later than today.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, timedelta

import dateparser

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december"]
MONTH_RE = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|" \
           r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?"
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
NUMBER_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
                "seven": 7, "eight": 8, "nine": 9, "ten": 10, "few": 3, "couple of": 2, "several": 5}
NUM = r"(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|few|couple of|several)"

# A single date: "Dec 4", "December 4th, 2026", "4 December", "2026-12-04", "3 days ago".
DATE_RE = (rf"(?:\d{{4}}-\d{{2}}-\d{{2}}"
           rf"|{MONTH_RE}\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+\d{{4}})?"
           rf"|\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?{MONTH_RE}(?:,?\s+\d{{4}})?"
           rf"|{NUM}\s+(?:days?|weeks?)\s+ago)")


@dataclass(frozen=True)
class TimeRange:
    start: date
    end: date
    phrase: str   # the words matched in the text
    rule: str     # which rule matched
    label: str    # for the UI, e.g. "Nov 30 – Dec 6 (last week)"

    def as_dict(self) -> dict:
        d = asdict(self)
        d["start"], d["end"] = self.start.isoformat(), self.end.isoformat()
        return d

    @property
    def days(self) -> int:
        return (self.end - self.start).days + 1


def day_label(d: date) -> str:
    return f"{d:%b} {d.day}"


def span_label(start: date, end: date) -> str:
    if start == end:
        return day_label(start)
    if start.year != end.year:
        return f"{day_label(start)}, {start.year} – {day_label(end)}, {end.year}"
    return f"{day_label(start)} – {day_label(end)}"


def _number(word: str) -> int:
    return int(word) if word.isdigit() else NUMBER_WORDS[word]


def _month_start(d: date) -> date:
    return d.replace(day=1)


def _month_end(d: date) -> date:
    nxt = (d.replace(day=28) + timedelta(days=4)).replace(day=1)
    return nxt - timedelta(days=1)


def parse_date(text: str, today: date) -> date | None:
    """One date via dateparser, preferring the past (so "Dec 25" in early December
    means last year's)."""
    text = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", text.strip(), flags=re.I)
    text = re.sub(r"\b(a couple of|couple of|few|several)\b",
                  lambda m: str(NUMBER_WORDS[m.group(1).removeprefix("a ")]), text, flags=re.I)
    parsed = dateparser.parse(text, languages=["en"], settings={
        "PREFER_DATES_FROM": "past", "RELATIVE_BASE": datetime.combine(today, datetime.min.time()),
        "PREFER_DAY_OF_MONTH": "first"})
    return parsed.date() if parsed else None


def _make(start: date, end: date, phrase: str, rule: str, today: date, name: str | None = None) -> TimeRange:
    end = min(end, today)
    start = min(start, end)
    return TimeRange(start, end, phrase, rule, f"{span_label(start, end)} ({name or phrase})")


def resolve_time(text: str, today: date | None = None) -> TimeRange | None:
    """The date range a time phrase in `text` refers to, or None if it has none."""
    today = today or datetime.now(UTC).date()
    t = " ".join(text.lower().replace("’", "'").split())

    def find(pattern: str):
        return re.search(rf"\b(?:{pattern})\b", t)

    # Explicit spans first: "between X and Y", "from X to/until Y", "since X".
    if m := find(rf"(?:between|from)\s+({DATE_RE})\s+(?:and|to|until|through|-)\s+({DATE_RE})"):
        a, b = parse_date(m.group(1), today), parse_date(m.group(m.lastindex), today)
        if a and b:
            a, b = sorted((a, b))
            return _make(a, b, m.group(0), "between", today)
    if m := find(rf"since\s+({DATE_RE}|{MONTH_RE}|{'|'.join(WEEKDAYS)})"):
        word = m.group(1)
        if re.fullmatch(MONTH_RE, word):
            a = _named_month(word, today)[0]
        elif word in WEEKDAYS:
            a = _weekday(word, today, strictly_before=True)
        else:
            a = parse_date(word, today)
        if a:
            return _make(a, today, m.group(0), "since", today)

    if m := find("today|so far today"):
        return _make(today, today, m.group(0), "today", today)
    if m := find("yesterday"):
        y = today - timedelta(days=1)
        return _make(y, y, m.group(0), "yesterday", today)

    monday = today - timedelta(days=today.weekday())
    if m := find("this week|week so far|so far this week|current week"):
        days = (today - monday).days + 1
        name = f"week so far: {days} day{'s' if days > 1 else ''}" if days < 3 else "this week"
        return _make(monday, today, m.group(0), "this_week", today, name)
    if m := find("last week|previous week|prior week"):
        start = monday - timedelta(days=7)
        return _make(start, start + timedelta(days=6), m.group(0), "last_week", today)
    if m := find(rf"(?:past|last|previous|over the last|over the past|in the last|in the past)\s+{NUM}\s+"
                 r"(days?|weeks?|months?)"):
        n, unit = _number(m.group(1)), m.group(2)
        length = n * {"d": 1, "w": 7, "m": 30}[unit[0]]
        rule = f"past_n_{unit.rstrip('s')}s"
        return _make(today - timedelta(days=length - 1), today, m.group(0), rule, today)
    if m := find("past week|past seven days|recently|lately|these days"):
        return _make(today - timedelta(days=6), today, m.group(0), "past_week", today)
    if m := find("past month"):
        return _make(today - timedelta(days=29), today, m.group(0), "past_month", today)

    if m := find("this month|month so far|month to date|mtd"):
        return _make(_month_start(today), today, m.group(0), "this_month", today)
    if m := find("last month|previous month|prior month"):
        prev = _month_start(today) - timedelta(days=1)
        return _make(_month_start(prev), prev, m.group(0), "last_month", today)
    if m := find("this year|year to date|year so far|ytd"):
        return _make(date(today.year, 1, 1), today, m.group(0), "this_year", today)
    if m := find("last year|previous year"):
        return _make(date(today.year - 1, 1, 1), date(today.year - 1, 12, 31), m.group(0), "last_year", today)
    if m := find(r"q([1-4])(?:\s+(\d{4}))?"):
        q = int(m.group(1))
        year = int(m.group(2)) if m.group(2) else today.year
        if not m.group(2) and date(year, 3 * q - 2, 1) > today:
            year -= 1
        start = date(year, 3 * q - 2, 1)
        return _make(start, _month_end(date(year, 3 * q, 1)), m.group(0), "quarter", today)
    if m := find("(?:last |this |the )?weekend"):
        saturday = today - timedelta(days=(today.weekday() - 5) % 7)
        if m.group(0).startswith("last") and today.weekday() >= 5:
            saturday -= timedelta(days=7)
        return _make(saturday, saturday + timedelta(days=1), m.group(0), "weekend", today)

    # Single days: an explicit date, "N days ago", a weekday.
    if m := find(DATE_RE):
        d = parse_date(m.group(0), today)
        if d:
            return _make(d, d, m.group(0), "date", today)
    if m := find(rf"(last |on |this past )?({'|'.join(WEEKDAYS)})"):
        d = _weekday(m.group(2), today, strictly_before=bool(m.group(1) and m.group(1).strip() != "on"))
        return _make(d, d, m.group(0), "weekday", today)

    # A month name on its own: "in November", "November 2025", "during Oct".
    if m := find(rf"(?:in |during |for |of |throughout )?({MONTH_RE})(?:\s+(\d{{4}}))?"):
        word = m.group(1)
        month_may = re.search(r"\b(?:in|during|for|throughout)\s+may\b|\bmay\s+\d{4}", t)
        if word.rstrip(".") == "may" and not month_may:
            return None  # "may" the verb
        start, end = _named_month(word, today, int(m.group(2)) if m.group(2) else None)
        return _make(start, end, m.group(0).strip(), "month", today)
    return None


def _named_month(word: str, today: date, year: int | None = None) -> tuple[date, date]:
    month = next(i for i, name in enumerate(MONTHS, 1) if name.startswith(word.rstrip(".")[:3]))
    if year is None:
        year = today.year if month <= today.month else today.year - 1
    start = date(year, month, 1)
    return start, _month_end(start)


def _weekday(word: str, today: date, strictly_before: bool) -> date:
    back = (today.weekday() - WEEKDAYS.index(word)) % 7
    if back == 0 and strictly_before:
        back = 7
    return today - timedelta(days=back)
