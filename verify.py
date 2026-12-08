"""Check each claim of a structured answer against the articles it cites.

A claim is one sentence with [n] citation markers (an uncited fragment, such as the
"U.S." of "U.S. funds", joins the next sentence; uncited sentences, which carry only
CoinGecko figures or coverage notes, are checked elsewhere). A separate Claude call
reads the cited articles and labels every claim:

    supported    the cited articles say this
    partial      part of it is in the articles; some detail is not, or is overstated
    unsupported  the cited articles do not say this

If any claim is partial or unsupported, the answer gets ONE revision: the answer
prompt again, plus the draft and the checker's findings. The revision goes through
the same parsing and checks, is verified once more, and replaces the draft only if
it scores better (unsupported = 2, partial = 1). There is never a second revision.

verification = {
    "claims": [{id, where, date, text, cites, verdict, reason}],   # final answer's
    "counts": {supported, partial, unsupported},
    "by_day": {date: worst verdict of that day's claims},
    "revised": the revision replaced the draft,
    "revision_tried": a revision was requested,
    "before": counts for the first draft (when a revision was tried),
    "seconds": time spent checking and revising,
}
"""

from __future__ import annotations

import json
import logging
import re

log = logging.getLogger(__name__)

VERDICTS = ("supported", "partial", "unsupported")
PENALTY = {"supported": 0, "partial": 1, "unsupported": 2}

VERIFIER_SYSTEM = """\
You check a short news summary against its sources. Each claim cites numbered \
articles; each article is a headline plus a short summary, and both count as what \
the article says. For every claim, decide from the cited articles ONLY:
- "supported": the cited articles say this. Paraphrase is fine, and so is an overview \
sentence that names themes or events its cited articles cover without repeating \
their details.
- "partial": the core is in the cited articles, but a specific detail in the claim \
(a number, name, date, source, or how certain or strong something was) is missing \
from them or is stated more strongly than they state it. Not for wording, or for a \
summary that leaves details out.
- "unsupported": the cited articles do not say this, or say something different.
Ignore percentage price moves and prices attributed to CoinGecko or a price table; \
they are checked separately. Do not use outside knowledge. Give a reason of at most \
15 words for every verdict that is not "supported"."""

VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "verdict": {"type": "string", "enum": list(VERDICTS)},
                    "reason": {"type": "string"},
                },
                "required": ["id", "verdict", "reason"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["verdicts"],
    "additionalProperties": False,
}

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"“])")
_CITE = re.compile(r"\[(\d+)\]")


def _sentences(text: str) -> list[str]:
    """Split into sentences; a piece without a citation joins the next one."""
    out, pending = [], ""
    for piece in _SENTENCE_END.split(text.strip()):
        pending = f"{pending} {piece}".strip()
        if _CITE.search(pending):
            out.append(pending)
            pending = ""
    return out  # a trailing uncited sentence is not a claim


def claims_of(structured: dict) -> list[dict]:
    claims = []

    def add(text: str, where: str, day: str | None) -> None:
        for sentence in _sentences(text):
            claims.append({"id": f"c{len(claims) + 1}", "where": where, "date": day, "text": sentence,
                           "cites": [int(n) for n in dict.fromkeys(_CITE.findall(sentence))]})

    add(structured["intro"], "intro", None)
    for d in structured["days"]:
        add(d["summary"], "day", d["date"])
    add(structured["closing"], "closing", None)
    return claims


def build_verifier_prompt(claims: list[dict], articles: list[dict]) -> str:
    cited = sorted({n for c in claims for n in c["cites"] if 1 <= n <= len(articles)})
    lines = ["ARTICLES"]
    for n in cited:
        a = articles[n - 1]
        lines += [f"[{n}] {a['title']}", f"    {a['source']}, published {a['date'][:10]}",
                  f"    {a['text']}"]
    lines += ["", "CLAIMS (id | text)"] + [f"{c['id']} | {c['text']}" for c in claims]
    return "\n".join(lines)


def call_verifier(prompt: str) -> tuple[str, str]:
    """One Claude call; returns (raw JSON, stop_reason). Stubbed in tests."""
    import answer  # here, not at the top: answer imports this module

    response = answer.messages_create(
        max_tokens=4000, system=VERIFIER_SYSTEM, messages=[{"role": "user", "content": prompt}],
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": VERDICT_SCHEMA}})
    answer.record_usage(response, "verify")
    return answer._text_of(response), response.stop_reason


def check_claims(claims: list[dict], articles: list[dict]) -> list[dict]:
    """Verdicts for every claim. A claim the checker skipped counts as unsupported.
    Raises RuntimeError if the call fails or the reply is unusable."""
    if not claims:
        return []
    raw, stop = call_verifier(build_verifier_prompt(claims, articles))
    if stop in ("refusal", "max_tokens"):
        raise RuntimeError(f"the checker stopped early ({stop})")
    try:
        got = {v["id"]: v for v in json.loads(raw)["verdicts"] if v.get("verdict") in VERDICTS}
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        raise RuntimeError(f"the checker's reply was not valid JSON ({e})") from e
    out = []
    for c in claims:
        v = got.get(c["id"])
        out.append({**c, "verdict": v["verdict"] if v else "unsupported",
                    "reason": (v["reason"] if v else "The checker returned no verdict for this claim.")})
    return out


def counts(checked: list[dict]) -> dict:
    return {k: sum(c["verdict"] == k for c in checked) for k in VERDICTS}


def score(checked: list[dict]) -> int:
    return sum(PENALTY[c["verdict"]] for c in checked)


def by_day(checked: list[dict]) -> dict:
    worst: dict[str, str] = {}
    for c in checked:
        if c["date"] and PENALTY[c["verdict"]] >= PENALTY[worst.get(c["date"], "supported")]:
            worst[c["date"]] = c["verdict"]
    return worst


def revision_prompt(prompt: str, structured: dict, checked: list[dict]) -> str:
    findings = [f"- {c['verdict'].upper()}: \"{c['text']}\" ({c['reason']})"
                for c in checked if c["verdict"] != "supported"]
    return (prompt + "\n\nYOUR PREVIOUS DRAFT\n" + json.dumps(structured, ensure_ascii=False)
            + "\n\nCHECKER FINDINGS (claims compared with the articles they cite)\n" + "\n".join(findings)
            + "\n\nRewrite the draft in the same JSON format. Remove each UNSUPPORTED claim, or "
              "replace it with what the cited articles do say. Narrow each PARTIAL claim to what "
              "the articles state. Keep everything else as it is.")
