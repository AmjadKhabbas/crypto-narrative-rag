"""Evaluate retrieval and answers against evals/questions.json.

1. Retrieval, for each method (rrf, minmax, vector):
   hit rate@6  share of questions with at least one expected article in the top 6
   recall@6    share of all expected articles that appear in the top 6
   (only questions that have expected_urls; no_coverage questions have none)

2. Answers, with the default method (calls Claude, except for no-coverage answers):
   no_coverage   no_coverage questions get the "No relevant coverage found" answer,
                 and other questions do not
   causal-free   the answer uses none of answer.BANNED_PHRASES
   citations ok  every [n] in the answer refers to a retrieved article
   time          seconds per answer(), including retrieval

Results are printed and saved to evals/results.md.

The questions refer to articles in a frozen snapshot, evals/fixtures/ (articles,
index, embeddings and prices from 2026-12-06), so results stay comparable after new
ingests. Questions are asked over the full date span of the index, so the run does
not depend on today's date. --live uses data/news.db instead.

Usage (from the project root):
    python evals/run_evals.py
    python evals/run_evals.py --retrieval-only     # no Claude calls
    python evals/run_evals.py --type causal_trap   # only those answers; printed, not saved
    python evals/run_evals.py --live               # data/news.db instead of the fixtures
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import answer as answer_module  # noqa: E402
import retrieve as retrieve_module  # noqa: E402
import store  # noqa: E402
from answer import BANNED_PHRASES, answer, find_banned_phrases  # noqa: E402
from retrieve import METHODS, load_index, retrieve  # noqa: E402

QUESTIONS_PATH = ROOT / "evals" / "questions.json"
RESULTS_PATH = ROOT / "evals" / "results.md"
ANSWERS_PATH = ROOT / "evals" / "answers.json"
FIXTURES_DIR = ROOT / "evals" / "fixtures"
K = 6
NO_COVERAGE_PREFIX = "No relevant coverage found"


def use_fixtures(data_dir: Path | None) -> None:
    """Search and price a frozen JSON snapshot (evals/fixtures/); None: data/news.db."""
    if data_dir is None:
        retrieve_module.INDEX_JSON = None
        answer_module.PRICES_JSON = None
    else:
        retrieve_module.INDEX_JSON = (data_dir / "index.json", data_dir / "embeddings.npy")
        answer_module.PRICES_JSON = data_dir / "prices.json"
    retrieve_module._index = None  # drop any index loaded from another source


def index_window() -> tuple[str, str]:
    """First and last publish date in the index (inclusive)."""
    docs, _ = load_index()
    dates = sorted(d["published"][:10] for d in docs)
    return dates[0], dates[-1]


def eval_retrieval(questions: list[dict], date_from: str, date_to: str) -> list[dict]:
    rows = []
    labelled = [q for q in questions if q["expected_urls"]]
    for method in METHODS:
        hits, found, total, misses = 0, 0, 0, []
        for q in labelled:
            urls = {r["url"] for r in retrieve(q["question"], k=K, date_from=date_from,
                                               date_to=date_to, method=method)}
            n = len(urls & set(q["expected_urls"]))
            hits += n > 0
            found += n
            total += len(q["expected_urls"])
            if n == 0:
                misses.append(q["question"])
        rows.append({"method": method, "hit_rate": hits / len(labelled),
                     "recall": found / total, "n": len(labelled), "misses": misses})
    return rows


def eval_answers(questions: list[dict], date_from: str, date_to: str) -> list[dict]:
    rows = []
    for q in questions:
        print(f"  answering: {q['question']}", flush=True)
        start = time.perf_counter()
        try:
            r = answer(q["question"], date_from=date_from, date_to=date_to)
            error = None
        except RuntimeError as e:
            r, error = None, str(e)
        seconds = time.perf_counter() - start
        if r is None:
            rows.append({**q, "error": error, "seconds": seconds})
            continue
        text = r["answer"]
        said_no_coverage = text.startswith(NO_COVERAGE_PREFIX)
        bad_citations = [w for w in r["warnings"] if "do not exist" in w]
        rows.append({
            **q,
            "error": None,
            "seconds": seconds,
            "called_claude": r["model"] is not None,
            "declined": r["declined"],
            "no_coverage_ok": said_no_coverage == (q["type"] == "no_coverage"),
            "said_no_coverage": said_no_coverage,
            "causal_words": find_banned_phrases(text),
            "citations_ok": not bad_citations,
            "n_citations": len(r["citations"]),
            "words": len(text.split()),
            "top_raw_sim": max((a["raw_sim"] for a in r["articles"]), default=0.0),
            "answer": text,
        })
    return rows


# ---------- report ----------

def pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def yes(ok: bool) -> str:
    return "pass" if ok else "**FAIL**"


def build_report(retrieval: list[dict] | None, answers: list[dict] | None,
                 date_from: str, date_to: str, data_label: str) -> str:
    out = [
        "# Eval results",
        "",
        f"Run {datetime.now(UTC):%Y-%m-%d %H:%M} UTC over articles from "
        f"{date_from} to {date_to}. Data: `{data_label}`. Questions: `evals/questions.json`.",
    ]
    if retrieval is not None:
        out += [
            "",
            f"## Retrieval (top {K})",
            "",
            f"| Method | Hit rate@{K} | Recall@{K} | Questions | Missed entirely |",
            "|---|---|---|---|---|",
        ]
        for r in retrieval:
            missed = "; ".join(r["misses"]) or "none"
            out.append(f"| {r['method']} | {pct(r['hit_rate'])} | {pct(r['recall'])} | {r['n']} | {missed} |")
        out += ["", "Hit rate: at least one expected article retrieved. "
                "Recall: share of all expected articles retrieved."]

    if answers is None:
        return "\n".join(out) + "\n"

    ok = [a for a in answers if not a.get("error")]
    claude = [a for a in ok if a["called_claude"]]
    out += [
        "",
        "## Answers (default method: rrf)",
        "",
        "| Question | Type | No-coverage check | Causal words | Citations valid "
        "| Citations | Words | Time (s) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for a in answers:
        if a.get("error"):
            out.append(f"| {a['question']} | {a['type']} | error: {a['error']} "
                       f"| | | | | {a['seconds']:.1f} |")
            continue
        causal = ", ".join(a["causal_words"]) or "none"
        out.append(
            f"| {a['question']} | {a['type']} | {yes(a['no_coverage_ok'])} | "
            f"{causal if not a['causal_words'] else '**' + causal + '**'} | {yes(a['citations_ok'])} | "
            f"{a['n_citations']} | {a['words']} | {a['seconds']:.1f} |"
        )

    def share(pred, rows):
        return f"{sum(pred(a) for a in rows)}/{len(rows)}"

    times = [a["seconds"] for a in claude]
    out += [
        "",
        "## Summary",
        "",
        "| Check | Result |",
        "|---|---|",
        f"| No-coverage handled correctly | {share(lambda a: a['no_coverage_ok'], ok)} |",
        f"| Answers free of causal words | {share(lambda a: not a['causal_words'], ok)} |",
        f"| Answers with only valid citations | {share(lambda a: a['citations_ok'], ok)} |",
        f"| Errors | {sum(1 for a in answers if a.get('error'))} |",
        f"| Average time, answers that called Claude | "
        f"{statistics.mean(times):.1f}s (n={len(times)})" + " |" if times else "| Average time | n/a |",
        f"| Average words, answers that called Claude | "
        f"{statistics.mean(a['words'] for a in claude):.0f} |" if claude else "| Average words | n/a |",
        "",
        f"Causal words checked: {', '.join(BANNED_PHRASES)}.",
    ]
    return "\n".join(out) + "\n"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval-only", action="store_true", help="skip the Claude calls")
    parser.add_argument("--live", action="store_true", help="use data/news.db instead of evals/fixtures/")
    parser.add_argument("--type", help="only answer questions of this type (e.g. causal_trap); "
                                       "skips retrieval and prints without saving")
    args = parser.parse_args()

    use_fixtures(None if args.live else FIXTURES_DIR)
    data_label = (store.DB_PATH if args.live else FIXTURES_DIR).relative_to(ROOT).as_posix()

    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    if args.type:
        questions = [q for q in questions if q["type"] == args.type]
        if not questions:
            raise SystemExit(f"No questions of type {args.type!r}.")
    date_from, date_to = index_window()

    retrieval = None
    if not args.type:
        print("Evaluating retrieval...")
        retrieval = eval_retrieval(questions, date_from, date_to)
    answers = None
    if not args.retrieval_only:
        print("Evaluating answers...")
        answers = eval_answers(questions, date_from, date_to)

    report = build_report(retrieval, answers, date_from, date_to, data_label)
    print()
    print(report)
    if args.type:
        print("Partial run: not saved.")
        return
    RESULTS_PATH.write_text(report, encoding="utf-8")
    if answers is not None:  # full answers, for reading what Claude actually wrote
        ANSWERS_PATH.write_text(json.dumps(answers, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {RESULTS_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
