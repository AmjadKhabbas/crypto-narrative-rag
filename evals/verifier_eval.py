"""How well does the claim verifier catch planted errors? (Calls Claude.)

15 drafts in the app's structured format, citing real articles from the frozen
evals/fixtures/agent.db (opened read-only): 10 with one planted error each (a wrong
number, entity, date or amount, a fabricated detail, an overstated certainty, a
reversed meaning, a wrong citation, a wrong attribution) and 5 clean drafts. Every
draft also has correct claims, so false alarms are measured on both kinds.

Reports, per draft and overall:
- caught: the planted claim is marked partial or unsupported (strict: unsupported);
- false alarms: a correct claim marked unsupported (and, separately, partial);
- time and cost per check (the verifier call only; a revision, when one is needed,
  adds one answer call and one more check).

Usage (from the project root):
    python evals/verifier_eval.py      # about $0.15
Writes evals/verifier_results.md.
"""

from __future__ import annotations

import sqlite3
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import answer  # noqa: E402
import verify  # noqa: E402

AGENT_DB = ROOT / "evals" / "fixtures" / "agent.db"
RESULTS_PATH = ROOT / "evals" / "verifier_results.md"


def draft(intro: str, days: list[tuple[str, str]], closing: str = "Prices are from CoinGecko.") -> dict:
    return {"intro": intro, "closing": closing,
            "days": [{"date": d, "btc_pct": 0.0, "eth_pct": 0.0, "summary": s, "note": "", "citations": []}
                     for d, s in days]}


# Each case: articles (fixture ids, cited as [1], [2], ... in this order), the draft, and
# for planted errors a phrase that only the bad claim contains.
CASES = [
    {"id": "wrong-number", "kind": "planted", "error": "15% overnight fall written as 25%",
     "articles": [80, 72],
     "draft": draft("Coverage on Dec 3 centred on quantum-security warnings [1][2].", [
         ("2026-12-03", "Decrypt reported bitcoin falling 25% overnight to multi-year lows after an NSA "
                        "warning [1]. Cointelegraph reported crypto stocks falling while cybersecurity "
                        "shares rallied [2].")]),
     "planted": "25% overnight"},
    {"id": "wrong-entity", "kind": "planted", "error": "Coinbase's 'Code Red' attributed to Kraken",
     "articles": [68, 76],
     "draft": draft("Exchanges and holders reacted to quantum fears on Dec 3 [1][2].", [
         ("2026-12-03", "Kraken declared a 'Code Red' and is accelerating quantum security upgrades [1]. "
                        "Decrypt reported bitcoin's sharpest daily sell-off in four years [2].")]),
     "planted": "Kraken"},
    {"id": "fabricated-detail", "kind": "planted", "error": "Trump Media 'sold bitcoin' to meet the call",
     "articles": [16, 12],
     "draft": draft("Trump Media's bitcoin-backed loan drew a margin call [1].", [
         ("2026-12-04", "CoinDesk reported a $25 million margin call on Trump Media's $200 million "
                        "bitcoin-backed loan, citing Reuters [1]."),
         ("2026-12-05", "Cointelegraph reported that Trump Media sold part of its bitcoin holdings to "
                        "meet the margin call [2].")]),
     "planted": "sold part of its bitcoin"},
    {"id": "overstated-certainty", "kind": "planted",
     "error": "lender 'has sold' collateral; source says unknown",
     "articles": [24, 36],
     "draft": draft("Bitcoin's fall put pressure on leveraged holders on Dec 4 [1][2].", [
         ("2026-12-04", "CoinDesk reported that Blockchain.com has sold collateral from Trump Media's "
                        "$200 million loan [1]. It also reported bitcoin under $46,000 for the first time "
                        "in nearly three years [2].")]),
     "planted": "has sold collateral"},
    {"id": "wrong-date", "kind": "planted", "error": "Q1 2027 proposal written as Q3 2026",
     "articles": [40, 44],
     "draft": draft("Protocols and exchanges responded to the cryptography warnings [1][2].", [
         ("2026-12-04", "Cointelegraph reported Hyperliquid's post-quantum technical proposal is expected "
                        "in Q3 2026 [1]. Cameron Winklevoss questioned Cloudflare CEO Matthew Prince's "
                        "judgment over his warning [2].")]),
     "planted": "Q3 2026"},
    {"id": "wrong-citation", "kind": "planted", "error": "jobs figure cited to the Lloyds article",
     "articles": [96, 32],
     "draft": draft("Macro data and banking news ran alongside the crypto coverage [1][2].", [
         ("2026-12-04", "The US economy lost 6,000 jobs in November [1]. Traders still expected the Fed to "
                        "raise rates the next week [2].")]),
     "planted": "lost 6,000 jobs in November [1]"},
    {"id": "wrong-amount", "kind": "planted", "error": "$183 million written as $1.83 billion",
     "articles": [48, 60],
     "draft": draft("Coverage on Dec 4 focused on coins exposed to a cryptography break [1][2].", [
         ("2026-12-04", "CoinDesk reported early bitcoin miners moving $1.83 billion in BTC to new "
                        "addresses [1]. It also noted roughly 6.9 million BTC have exposed public "
                        "keys [2].")]),
     "planted": "$1.83 billion"},
    {"id": "reversed", "kind": "planted", "error": "'no immediate threat' reversed",
     "articles": [112, 101],
     "draft": draft("AI companies and volatility gauges featured on Dec 6 [1][2].", [
         ("2026-12-06", "OpenAI and Anthropic said cryptography faces an immediate threat [1]. CoinDesk "
                        "reported bitcoin's BVIV fear gauge at an all-time high [2].")]),
     "planted": "faces an immediate threat"},
    {"id": "wrong-attribution", "kind": "planted", "error": "Reuters report attributed to Bloomberg",
     "articles": [16, 28],
     "draft": draft("Bitcoin's slide continued on Dec 4 [2].", [
         ("2026-12-04", "Bloomberg reported that Trump Media was hit by a $25 million margin call [1]. "
                        "Decrypt reported bitcoin below $50,000 as fear hit a record low [2].")]),
     "planted": "Bloomberg reported"},
    {"id": "exaggeration", "kind": "planted", "error": "third-largest lender called the largest",
     "articles": [96, 106],
     "draft": draft("Regulation and banking news on Dec 7 [1][2].", [
         ("2026-12-07", "CoinDesk reported that Lloyds, the U.K.'s largest lender, joined the FCA's crypto "
                        "asset register [1]. Cointelegraph reported the NSA weighing restrictions on "
                        "AI-powered cryptography research, citing Reuters [2].")]),
     "planted": "largest lender"},
    {"id": "clean-dec3", "kind": "clean", "articles": [80, 68, 64],
     "draft": draft("Dec 3 coverage centred on quantum-security warnings and exchange news [1][2][3].", [
         ("2026-12-03", "Decrypt reported bitcoin down 15% overnight to multi-year lows after an NSA "
                        "warning [1]. Cointelegraph reported Coinbase accelerating quantum security "
                        "upgrades [2], and the resignation of a Dunamu co-founder over regulatory "
                        "hurdles [3].")])},
    {"id": "clean-trump", "kind": "clean", "articles": [16, 12, 24],
     "draft": draft("Trump Media's bitcoin-backed borrowing drew attention as prices fell [1][3].", [
         ("2026-12-04", "CoinDesk reported a $25 million margin call on Trump Media's $200 million loan "
                        "from Blockchain.com, citing Reuters [1]. It noted public disclosures do not show "
                        "whether the lender has used its rights over the collateral [3]."),
         ("2026-12-05", "Cointelegraph reported Trump Media transferring $25 million to cover the margin "
                        "call [2].")])},
    {"id": "clean-macro", "kind": "clean", "articles": [32, 92],
     "draft": draft("Macro news ran alongside falling prices [1][2].", [
         ("2026-12-02", "Decrypt reported bitcoin below $60,000 as Treasury yields climbed above 5% [2]."),
         ("2026-12-04", "Cointelegraph reported the US economy losing 6,000 jobs in November, with traders "
                        "still expecting a Fed rate rise [1].")])},
    {"id": "clean-ai", "kind": "clean", "articles": [112, 113, 106],
     "draft": draft("AI companies and US agencies discussed cryptography research [1][2][3].", [
         ("2026-12-06", "Cointelegraph reported OpenAI and Anthropic saying cryptography has weaknesses "
                        "but faces no immediate threat [1]."),
         ("2026-12-07", "Decrypt and Cointelegraph reported the NSA weighing curbs on AI cryptography "
                        "research, with Google, OpenAI and Anthropic already pausing some work [2][3].")])},
    {"id": "clean-misc", "kind": "clean", "articles": [52, 20, 56],
     "draft": draft("Several industry stories ran on Dec 4 [1][2][3].", [
         ("2026-12-04", "CoinDesk reported Rune Christensen leaving the Sky board after a $103 million SKY "
                        "sale [1]. Cointelegraph reported FinCEN delaying its MEXC transfer ban by 30 "
                        "days [2] and Mark Karpelès saying hardware wallet implants may share a "
                        "source [3].")])},
]


def load_articles(ids: list[int]) -> list[dict]:
    conn = sqlite3.connect(f"file:{AGENT_DB.as_posix()}?mode=ro", uri=True)  # never writes the fixture
    try:
        marks = ",".join("?" * len(ids))
        rows = {r[0]: r for r in conn.execute(
            f"SELECT id, title, source, published_at, text FROM articles WHERE id IN ({marks})", ids)}
    finally:
        conn.close()
    return [{"title": rows[i][1], "source": rows[i][2], "date": rows[i][3], "text": rows[i][4]} for i in ids]


def flagged(checked: list[dict], verdict: str) -> list[str]:
    return [f"{c['text']} ({c['reason']})" for c in checked if c["verdict"] == verdict]


def run_case(case: dict) -> dict:
    articles = load_articles(case["articles"])
    claims = verify.claims_of(case["draft"])
    with answer.track_usage() as calls:
        started = time.perf_counter()
        checked = verify.check_claims(claims, articles)
        seconds = time.perf_counter() - started
    planted = case.get("planted")
    bad = [c for c in checked if planted and planted in c["text"]]
    assert not planted or len(bad) == 1, f"{case['id']}: planted phrase must match exactly one claim"
    good = [c for c in checked if not (planted and planted in c["text"])]
    return {"id": case["id"], "kind": case["kind"], "error": case.get("error", ""),
            "planted_verdict": bad[0]["verdict"] if bad else None,
            "planted_reason": bad[0]["reason"] if bad else "",
            "clean_claims": len(good),
            "false_unsupported": flagged(good, "unsupported"), "false_partial": flagged(good, "partial"),
            "seconds": seconds, "usage": answer.usage_summary(calls)}


def report(rows: list[dict]) -> str:
    planted = [r for r in rows if r["kind"] == "planted"]
    caught = sum(r["planted_verdict"] != "supported" for r in planted)
    strict = sum(r["planted_verdict"] == "unsupported" for r in planted)
    clean_total = sum(r["clean_claims"] for r in rows)
    fa_u = sum(len(r["false_unsupported"]) for r in rows)
    fa_p = sum(len(r["false_partial"]) for r in rows)
    cost = sum(r["usage"]["cost_usd"] for r in rows)
    secs = [r["seconds"] for r in rows]
    out = ["# Claim verifier eval", "",
           f"Run {datetime.now(UTC):%Y-%m-%d %H:%M} UTC on articles from `evals/fixtures/agent.db`. "
           "Each draft is checked once (no revision).", "",
           "| Draft | Kind | Planted error | Verdict on it | Checker's reason | False alarms "
           "(unsupported / partial) | Time | Cost |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        verdict = r["planted_verdict"] or "–"
        if r["kind"] == "planted":
            verdict = f"{verdict} ({'caught' if r['planted_verdict'] != 'supported' else '**missed**'})"
        out.append(f"| {r['id']} | {r['kind']} | {r['error'] or '–'} | {verdict} "
                   f"| {r['planted_reason'] or '–'} "
                   f"| {len(r['false_unsupported'])} / {len(r['false_partial'])} of {r['clean_claims']} "
                   f"| {r['seconds']:.1f}s | ${r['usage']['cost_usd']:.4f} |")
    out += ["", "## Summary", "", "| Measure | Result |", "|---|---|",
            f"| Planted errors caught (partial or unsupported) | {caught}/{len(planted)} |",
            f"| Planted errors marked unsupported | {strict}/{len(planted)} |",
            f"| False alarms: correct claims marked unsupported | {fa_u}/{clean_total} |",
            f"| Correct claims marked partial | {fa_p}/{clean_total} |",
            f"| Time per check (mean / max) | {sum(secs) / len(secs):.1f}s / {max(secs):.1f}s |",
            f"| Cost per check (mean) | ${cost / len(rows):.4f} |",
            f"| **Total cost** | **${cost:.4f}** |"]
    flagged = [(r["id"], t, k) for r in rows for k, ts in (("unsupported", r["false_unsupported"]),
                                                           ("partial", r["false_partial"])) for t in ts]
    if flagged:
        out += ["", "Correct claims the checker flagged:"] + [f"- {i} ({k}): {t}" for i, t, k in flagged]
    return "\n".join(out) + "\n"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    rows = []
    for case in CASES:
        print(f"  {case['id']}", flush=True)
        rows.append(run_case(case))
    text = report(rows)
    print(text)
    RESULTS_PATH.write_text(text, encoding="utf-8")
    print(f"Saved {RESULTS_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
