# Crypto Narrative RAG

Ask "what's driving crypto this week?" and get a short answer built from the past
week's crypto news and BTC/ETH prices. Every claim cites its source article.

Crypto commentary loves to say a coin "fell because of" some headline. Usually the
news and the move just happened at the same time. This app shows what **coincided**
with price moves and links every statement to its source, so you can judge the link
yourself. It never claims that a headline caused a move.

- **News:** RSS from CoinDesk, Cointelegraph and Decrypt
- **Prices:** CoinGecko (free API), BTC and ETH, daily
- **Search:** hybrid BM25 + embeddings (`all-MiniLM-L6-v2`), fused with reciprocal rank fusion
- **Answers:** Claude (`claude-sonnet-5-5`) via the Anthropic SDK: a tool-using research
  agent gathers evidence, then a checked structured answer is written from it
- **Time phrases:** "last week", "in November", "Dec 4" resolved in Python (dateparser + rules)
- **UI:** Streamlit

## Architecture

```mermaid
flowchart LR
    subgraph Ingest["ingest.py"]
        RSS["RSS feeds<br/>CoinDesk · Cointelegraph · Decrypt"]
        CG["CoinGecko API<br/>BTC · ETH daily"]
    end
    RSS --> DB[("data/news.db (SQLite)<br/>articles · prices · embeddings<br/>new rows only, full history")]
    CG --> DB

    DB --> IDX["index.py<br/>embeds new articles only<br/>(MiniLM)"]
    IDX --> DB

    Q(["Question + date picker"]) --> AG["agent.py: Claude + tools, ≤ 6 calls<br/>resolve_time · search_news · get_prices<br/>find_event · biggest_moves"]
    AG --> R["tools.py / retrieve.py<br/>date + coin filter → BM25 + vector<br/>→ RRF + recency boost"]
    DB --> R
    R --> AG
    AG --> GATE{"top raw<br/>similarity ≥ 0.3?"}
    GATE -- no --> NC["'No relevant coverage found'<br/>(Claude not called)"]
    GATE -- yes --> ANS["answer.py<br/>articles + price table + coverage gaps<br/>→ Claude, JSON: intro · days · closing"]
    DB --> ANS
    ANS --> CHK["Checks: JSON schema (retry, then plain text),<br/>CoinGecko %, causal words, citation numbers,<br/>coverage-gap days"]
    CHK --> UI["app.py (Streamlit)<br/>hero · annotated chart · day timeline<br/>· checks panel · market · sources"]
    NC --> UI
```

## Run it

Requires Python 3.11.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

copy .env.example .env            # macOS/Linux: cp .env.example .env
# then edit .env and set ANTHROPIC_API_KEY=sk-ant-...
# (key from console.anthropic.com → API Keys)

python ingest.py                  # fetch news + prices into data/news.db
python index.py                   # embed the new articles
streamlit run app.py              # open http://localhost:8501
```

Each RSS feed only lists its latest 25–40 stories, about three days' worth, so
`ingest.py` keeps everything it has seen and only adds what is new: run it twice and
the second run adds nothing. The first run also backfills daily BTC/ETH prices as far
as CoinGecko's free tier allows (365 days; a 730-day request is refused with HTTP 401).
`ingest.py` exits with code 1 if a feed returned nothing or prices could not be
fetched, after saving whatever did arrive.

Upgrading from the JSON files (`data/articles.json`, `prices.json`, `index.json`,
`embeddings.npy`)? Run `python migrate_json.py` once. It reuses the stored embeddings
and is safe to rerun.

Other entry points:

```bash
python retrieve.py "why is bitcoin down"                 # search only
python retrieve.py --method vector -k 10 "ethereum ETF"  # compare methods
python agent.py "what happened to bitcoin last week?"    # the research agent, with its steps
python answer.py "what's the AI connection to the selloff?"  # the direct path (one search)
python evals/time_eval.py --phrases-only                 # 20 time phrases, no API calls
python evals/time_eval.py                                # + 10 agent questions (about $0.35)
python evals/run_evals.py                                # evals on evals/fixtures/ (calls Claude)
python evals/run_evals.py --retrieval-only               # no API calls
python evals/run_evals.py --type causal_trap             # one question type, printed only
python evals/run_evals.py --live                         # data/news.db instead of the fixtures
python index.py --rebuild                                # re-embed every article
```

## Running tests

The tests cover deduplication, RRF fusion, date filtering, the answer checks (causal
words, citation numbers), structured answers (validation, retry, plain-text
fallback), the frozen eval fixtures, the SQLite store, incremental ingest (fake
feeds and CoinGecko), the JSON migration (the database must search exactly like the
old JSON index), time phrases, the agent's tools, the claim verifier (verdicts, one
revision at most, failures), the research loop with Claude
stubbed (tool choice, the 6-call cap, fallbacks, cost accounting), and a Streamlit smoke test that loads `app.py`
and fails on any exception in the page. They make no network or Claude calls and
don't load the embedding model.

```bash
pip install -r requirements-dev.txt   # or use the full requirements.txt venv + pytest, ruff
ruff check .
pytest
```

CI (`.github/workflows/ci.yml`) runs both on every push and pull request.

## Daily updates and where the data lives

`.github/workflows/ingest.yml` runs every day at 06:17 UTC (and on demand):
1. downloads `news.db` from the `data-latest` release (or starts a new one),
2. runs `ingest.py` and `index.py`,
3. checks the database (integrity, every article embedded, prices present),
4. uploads it back to the release, keeping the previous copy as `news-prev.db`,
5. fails the run if a feed returned nothing or a price fetch failed. GitHub then
   emails whoever last edited the schedule, and the problem shows as an annotation.

A deployed app downloads
`https://github.com/<owner>/<repo>/releases/download/data-latest/news.db`.

Why a release asset:

| Option | For | Against |
|---|---|---|
| **Release asset** (chosen) | Stable public URL, no git history growth, 2 GB per file, touches no branch | No built-in history (one previous copy is kept) |
| `data` branch, force-pushed | Free, raw-file URL | Git is a poor fit for a binary changing daily; 100 MB limit; raw URLs cached ~5 min |
| Commit to `main` | Simplest | Repo grows daily, every run triggers CI, noisy history |
| Actions artifacts | Built in | Expire after 90 days and need a login to download |
| Hosted DB (Turso, Supabase, S3/R2) | Best for production | Account, secret, maybe cost, more code |

At about 30 articles a day the database grows roughly 15–20 MB a year.

## The research agent

`agent.py` answers in two stages:

1. **Research.** Claude gets five tools and decides which to call, at most 6 calls in
   total (calls past the cap are refused and research stops):
   - `resolve_time(text)`: a time phrase to an exact UTC range, in plain Python
     (`timeparse.py`). Weeks run Monday to Sunday; "past week" is the last 7 days;
     a short "this week" is labelled, e.g. "Dec 7 (week so far: 1 day)".
   - `search_news(query, date_from, date_to, coin)`: hybrid search, optionally
     limited to articles that mention BTC or ETH. For ranges over 10 days it searches
     the 5 biggest-move days, 3 articles each, so long ranges aren't just "top 6". For
     shorter ranges it takes the top 6, then also searches every day with a move of 5%
     or more that has articles but wasn't in the top 6 (`evals/coverage_eval.py`:
     big-move days covered went from 17/23 to 22/23; the one left is a day with no
     ether articles, searched with the ETH filter).
   - `get_prices`, `biggest_moves`: CoinGecko daily data from the database.
   - `find_event(description)`: searches the whole archive and returns the likeliest
     days with evidence, for questions like "when did Trump Media get a margin call?".
2. **Answer.** `answer.compose()` writes the structured answer from the articles the
   tools returned, with every existing check. Claude can only cite articles a tool
   actually found.
3. **Claim check** (`verify.py`). Every cited sentence is sent, with the articles it
   cites, to a separate Claude call that labels it supported, partial (a number,
   name, date, source or degree of certainty is missing or overstated) or unsupported.
   If any claim fails, the answer gets one revision: the same prompt plus the draft and
   the findings, parsed and checked as usual, verified again, and kept only if it
   scores better. There is never a second revision. Each timeline card shows the worst
   verdict for its day (reasons on hover); the checks panel lists every flagged claim.

A time phrase in the question overrides the date picker; the page shows the range
used and where it came from under the headline, and an "Agent steps" list in the
checks panel. If Claude never searches, the app runs one search itself (marked in
the steps). If the agent itself fails, the app falls back to the direct path.

## Design decisions

**One document per article, no chunking.** The feeds only provide a title and a
summary of about 150 characters, so each article is a single document
(title + summary). Splitting would only cut sentences in half.

**Hybrid search fused with RRF.** Each search combines two kinds of matching:
- **BM25** catches exact tokens such as tickers (BTC, STRK), company names and dollar amounts.
- **Embeddings** catch paraphrases: "why is bitcoin down" matches "Bitcoin plunges".

Reciprocal rank fusion (`1/(60 + rank)` summed over both lists) combines them using
only ranks. That avoids the earlier min-max approach, where whichever article had the
single best keyword match got an outsized score. All three methods (`rrf`, `minmax`,
`vector`) remain selectable so the evals can compare them. A small recency boost, at
most 10% of the top possible score and halving every 3 days, favours fresher news.

**Date filter first.** Articles outside the requested range are removed *before*
ranking, so out-of-range articles can't take up result slots.

**Raw-similarity threshold for "no coverage".** RRF and min-max scores are relative:
the best article always scores well, even when nothing is relevant. So the decision
to answer uses the raw cosine similarity (`raw_sim`) of the best match. Below 0.3,
the app replies "No relevant coverage found" and doesn't call Claude.

**No-causation guardrail, in three layers:**
1. **The prompt** forbids causal wording ("caused", "drove", "due to", "triggered",
   "sparked", "led to", …) and asks for timing language ("coincided with", "was
   reported alongside"). It also forbids "cause/caused/causes" when *denying* a
   cause, and suggests "the articles do not say why prices fell" instead.
2. **A check after generation** scans the answer for the banned phrases and flags any
   it finds in the app and the logs. It also checks that every `[n]` citation points
   to a real article.
3. **Coverage gaps are computed in code.** If BTC or ETH moved 5% or more on a day
   with no articles, the prompt says so. If Claude leaves that out, the code adds the
   note itself.

**Structured answers.** Claude replies in JSON (structured outputs): an intro, one
entry per day (date, BTC/ETH %, summary, a short chart note, citation numbers) and a
closing line. The code then:
- validates the shape and the dates, retries once if the JSON is bad, and falls back
  to a plain-text answer (checked the same way) if it is bad again;
- replaces Claude's percentages with CoinGecko's, so the page never shows a made-up
  number;
- shortens chart notes to under 12 words (ending in "…") and adds an entry for every
  big-move day with no articles;
- runs the causal-word check on every text field, chart notes included.

**Citations are built in code, not by the model.** Claude writes `[n]` markers only.
The source list with URLs is built from the retrieved articles, so a link can't be
mistyped or made up.

## Eval results

`evals/questions.json` holds 10 questions written from the actual articles:
- **6 normal:** Trump Media's loan, Coinbase's quantum plans, Metaplanet, the jobs report, CFTC rules, Satoshi-era coins
- **2 causal traps:** "What caused the bitcoin crash on December 4?", "Did OpenAI missing its revenue target cause crypto to fall?"
- **2 no coverage:** sourdough, Ethereum ETF flows

The evals run on a frozen copy of the data in `evals/fixtures/` (articles, index,
embeddings and prices from 2026-12-06), so later ingests don't change the questions'
answers. `--live` runs them on `data/` instead. Full output is in `evals/results.md`.

**Retrieval (top 6):**

| Method | Hit rate@6 | Recall@6 |
|---|---|---|
| rrf (default) | 100% | 79% |
| minmax | 100% | 75% |
| vector | 100% | 79% |

**Answers (rrf), plain text vs structured JSON:**

| Check | Plain text (Dec 6) | Structured (Dec 7) |
|---|---|---|
| No-coverage handled correctly | 9/10 | 9/10 |
| Answers free of causal words | 10/10 | 9/10, then 2/2 on the causal traps after the fix below |
| Answers with only valid citations | 10/10 | 10/10 |
| JSON retries / plain-text fallbacks | – | 0 / 0 |
| Average response time (Claude calls) | 6.7 s | 9.9 s |
| Average length | 175 words | 170 words |

What the numbers say:
- **The structured run's causal-word failure was a false positive.** On "What caused
  the bitcoin crash on December 4?" the answer *denied* causation, saying the articles
  "cannot establish what caused the December 4 drop", but the word "caused" is on the
  banned list, so the check flagged it. The prompt now forbids "cause/caused/causes"
  even in a denial and offers "the articles do not say why prices fell" instead.
  Rerunning only the two causal-trap questions (`--type causal_trap`) then passed 2/2.
  The full table above was not rerun after the fix.
- **The one failure is the Ethereum ETF question.** Its best match, a *Bitcoin* ETF
  article, has a raw similarity of 0.45, so it passes the 0.3 gate. Claude did open
  with "The articles don't report any Ethereum ETF flow figures", but the code-level
  check didn't catch it. A similarity threshold can't tell "nearby topic" from "this
  topic".
- **The retrieval set is too easy to rank the methods.** Every method found at least
  one expected article for every question. The small recall gap (79% vs 75%) is the
  only signal. Harder, vaguer questions are needed.

### Time phrases and the agent (`evals/time_eval.py`)

- **resolve_time: 20/20** phrases in `evals/time_cases.json` (today fixed; includes
  "this week" on a Monday, Tuesday and Thursday for the "week so far" label).
- **Agent: 10 questions** over a frozen database (`evals/fixtures/agent.db`: news
  Dec 2–7, a year of prices), today fixed at 2026-12-07:

| Check | Result |
|---|---|
| Tool choice (required tools called) | 10/10 |
| Step cap (at most 6 calls) | 10/10 (most calls used: 4) |
| Resolved range (and label) | 9/9 |
| Answered vs no-coverage as expected | 10/10 |
| Checks clean (no causal words, valid citations) | 10/10 |
| Expected evidence cited | 6/6 |
| Tool calls per question (mean) | 2.7 |
| Time per question (mean) | 16.4 s |
| Cost per question (mean) / total | $0.035 / $0.35 |

What the numbers say:
- **The cap was never hit live.** Even the question built to tempt one call per day
  used 4. The cap is covered by unit tests with a scripted Claude instead.
- **The agent is slower:** 16.4 s per question against 9.9 s for the direct path.
- **Price-only questions got "no coverage"** in this first run: "How much did ether
  fall in November?" called `get_prices` correctly, but there are no articles before
  Dec 2. Now fixed: when a range has prices but not one article, the answer reports
  the CoinGecko figures (start, close, %, lowest and highest close, biggest daily move)
  and opens with "No news coverage exists for …", without calling Claude. A range that
  has articles, none of them relevant, still gets the plain "no coverage" reply.

Full output: `evals/time_results.md`, `evals/agent_answers.json`.

### Claim verifier (`evals/verifier_eval.py`)

15 drafts on real fixture articles: 10 with one planted error each (wrong number,
entity, date or amount, a fabricated detail, overstated certainty, a reversed
meaning, a wrong citation, a wrong attribution, an exaggeration) and 5 clean ones.

| Measure | First prompt | Final prompt |
|---|---|---|
| Planted errors caught | 10/10 | 10/10 (9 unsupported, 1 partial) |
| Correct claims marked unsupported | 0/36 | 0/36 |
| Correct claims marked partial | 9/36 | 4/36 |
| Time / cost per check | 2.3 s / $0.0034 | 2.3 s / $0.0037 |

The first prompt marked broad overview sentences "partial"; the final one counts the
headline as part of the article and keeps "partial" for a specific detail. The drafts
were written for this eval and the prompt was tuned on them, so these numbers are
optimistic. In the agent eval, the check and its revisions add about 12 s and $0.02
per answered question: 3 of 7 answers got a revision, which roughly doubles their time.

### Where the agent's time goes

Each Claude call is timed and labelled by stage; `evals/time_eval.py` prints the
breakdown. The search index and embedding model are loaded once before timing
(27 s on this laptop: in the app that is the first question after startup).

| Stage (mean per question, 11 questions) | Before | After |
|---|---|---|
| research (Claude turns choosing tools) | 8.3 s (2.8 turns) | 6.6 s (2.8 turns) |
| answer | 6.7 s | 6.1 s |
| claim check | 4.8 s | 3.9 s |
| revision | 4.5 s | 4.5 s |
| tools, search, app | 0.1 s | 0.1 s |
| **total** | **24.3 s, $0.057** | **21.1 s, $0.053** |

Change kept: research thinking effort medium → low. A prompt line asking for
independent tool calls in the same turn stayed in but did not reduce the turns. The
answer and check stages did not change, so their difference is run-to-run noise.
Every check matched the baseline except week-so-far, a search outside the resolved
range that failed before this change too; it is fixed separately (search_news now
stays inside the resolved range). Revisions are the next target: 5 of 7 checked
answers got one, every time for "partial" claims only.

## Example: the guardrail rewriting a causal claim

The CoinDesk summary for *"Bitcoin falls below $42,000, leaving leveraged traders and
bitcoin-backed borrowers exposed"* says:

> The Fear & Greed index hit an 8 — extreme fear — as vague cryptography scares and
> dropping tech stocks **pulled down** crypto prices.

The app's answer reported the same facts as timing, not cause:

> CoinDesk reported bitcoin below $42,000, with leveraged traders and bitcoin-backed
> borrowers exposed and the Fear & Greed index at 8 (extreme fear). It reported this
> **alongside** "vague cryptography scares" and falling tech stocks [1].

The same thing happened with a Cointelegraph summary saying bitcoin's plunge
"**triggered** a $25 million margin call" for Trump Media. The answer said Trump Media
"was reportedly hit by a $25 million margin call [3]".

## Problems hit and fixed

- **Empty CoinDesk text.** CoinDesk's feed has a real `<description>` but also empty
  `<dc:description/>` and `<content:encoded/>` tags. feedparser let the empty tags
  overwrite the real summary, so all 25 CoinDesk articles had no text. `ingest.py`
  now removes those empty tags before parsing.
- **RSS only covers about 3 days.** The feeds list only their latest 25–40 items, so
  one run reached back about 3 days, not 7. Each run now merges new articles with
  the saved ones (deduplicated by URL and by near-identical titles) and prunes
  anything older than 7 days.
- **CoinGecko rate limits.** Two runs in quick succession got HTTP 429, and the empty
  ETH result overwrote good saved data. The fetcher now retries with backoff
  (honouring `Retry-After`), pauses between coins, and keeps the last good prices if
  a fetch still fails.
- Smaller fixes:
  - Cointelegraph tracking parameters (`?utm_…`) are stripped from URLs.
  - CoinGecko's "now" price used to overwrite today's 00:00 price, which skewed
    daily moves. Prices now keep their timestamps.
  - Streamlit now binds to localhost only.

## Limitations


- **The published database is public.** The release asset of a public repo can be
  downloaded by anyone, so it republishes the feeds' summaries alongside links.
- **Scheduled runs pause after 60 days without repo activity.** GitHub disables
  schedules in public repos then (uploading a release asset probably doesn't count
  as activity). It emails a warning first; one click re-enables the workflow.
- **Price history is one year.** CoinGecko's free tier refuses ranges past 365 days.

- **Summaries, not articles.** Claude only sees about 150 characters per story, so
  answers are only as detailed as the RSS summaries.
- **The eval set is tied to one data snapshot.** The expected URLs are from
  Dec 2–5, 2026, frozen in `evals/fixtures/`. New questions are needed to evaluate
  newer data (`--live`).
- **Chart notes are hidden on narrow screens.** Below 640 px wide the day bubbles
  would overlap, so CSS hides them and leaves an empty band above the chart. The day
  markers, the day buttons and the timeline cards (which carry the same notes) still
  work. Removing the band would need the page width in Python, which Streamlit
  doesn't provide without an extra component.
- **Structured answers are slower.** JSON output adds about 3 s per answer (9.9 s vs
  6.7 s on average in the evals).
- **The eval is small.** There are 10 questions and a single run, and Claude's
  output varies from run to run.
- **The causal check is a word list.** It catches "triggered" but not, say, "weighed
  on" or "pulled down". It can also flag harmless uses ("due to expire").
- **Raw similarity is a blunt relevance gate**, as the Ethereum ETF failure shows.
- **Two coins, daily prices, three English-language outlets.**

## Next steps

- **Backfill past news with GDELT (researched, not built).** The free DOC 2.0 API can
  filter by domain (coindesk.com, cointelegraph.com, decrypt.co), returns up to 250
  articles per query with no paging (so query one day at a time), and its article
  list only reaches back about 3 months. Results carry URL, title, date and domain,
  but no summary, so backfilled articles would be headline-only. No official rate
  limit is published (community tools use about one request per 5 s). Terms: free
  use with a citation, to be confirmed on GDELT's own site first.

- **Full-text articles:** fetch and extract each article body (respecting robots.txt
  and site terms), then chunk it. That's when chunking starts to matter.
- **LLM-as-judge evals:** score faithfulness (is each sentence supported by its
  cited article?), implied causation that a word list misses, and whether
  no-coverage answers actually say so. Run several samples per question.
- **Harder retrieval questions** that separate the methods, plus several runs per
  question to measure how much answers vary.
- **Deployment:**
  - Containerise the app and schedule `ingest.py` + `index.py` daily (cron or a
    GitHub Action).
  - Host the Streamlit app, for example on Streamlit Community Cloud, with the API
    key as a secret.

## License

MIT. See [LICENSE](LICENSE).
