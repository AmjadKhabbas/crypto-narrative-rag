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
- **Answers:** Claude (`claude-sonnet-5-5`) via the Anthropic SDK
- **UI:** Streamlit

## Architecture

```mermaid
flowchart LR
    subgraph Ingest["ingest.py"]
        RSS["RSS feeds<br/>CoinDesk · Cointelegraph · Decrypt"]
        CG["CoinGecko API<br/>BTC · ETH daily"]
    end
    RSS --> A[("data/articles.json<br/>last 7 days, deduplicated")]
    CG --> P[("data/prices.json")]

    A --> IDX["index.py<br/>one doc per article<br/>MiniLM embeddings + BM25 tokens"]
    IDX --> I[("data/index.json<br/>data/embeddings.npy")]

    Q(["Question + date range"]) --> R
    I --> R["retrieve.py<br/>date filter → BM25 + vector<br/>→ RRF + recency boost"]
    R --> GATE{"top raw<br/>similarity ≥ 0.3?"}
    GATE -- no --> NC["'No relevant coverage found'<br/>(Claude not called)"]
    GATE -- yes --> ANS["answer.py<br/>articles + price table + coverage gaps<br/>→ Claude"]
    P --> ANS
    ANS --> CHK["Checks: causal words,<br/>citation numbers, coverage-gap note"]
    CHK --> UI["app.py (Streamlit)<br/>answer · sources · price chart · retrieved articles"]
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

python ingest.py                  # fetch news + prices into data/
python index.py                   # build the search index
streamlit run app.py              # open http://localhost:8501
```

Each RSS feed only lists its latest 25–40 stories, about three days' worth.
`ingest.py` merges each run with the articles already saved, so run it once a day
(then `index.py`) to keep a full 7 days.

Other entry points:

```bash
python retrieve.py "why is bitcoin down"                 # search only
python retrieve.py --method vector -k 10 "ethereum ETF"  # compare methods
python answer.py "what's the AI connection to the selloff?"
python evals/run_evals.py                                # evals (calls Claude)
python evals/run_evals.py --retrieval-only               # no API calls
```

## Running tests

The unit tests cover deduplication, RRF fusion, date filtering and the answer
checks (causal words, citation numbers). They make no network or Claude calls and
don't load the embedding model.

```bash
pip install -r requirements-dev.txt   # or use the full requirements.txt venv + pytest, ruff
ruff check .
pytest
```

CI (`.github/workflows/ci.yml`) runs both on every push and pull request.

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
   reported alongside").
2. **A check after generation** scans the answer for the banned phrases and flags any
   it finds in the app and the logs. It also checks that every `[n]` citation points
   to a real article.
3. **Coverage gaps are computed in code.** If BTC or ETH moved 5% or more on a day
   with no articles, the prompt says so. If Claude leaves that out, the code adds the
   note itself.

**Citations are built in code, not by the model.** Claude writes `[n]` markers only.
The source list with URLs is built from the retrieved articles, so a link can't be
mistyped or made up.

## Eval results

`evals/questions.json` holds 10 questions written from the actual articles:
- **6 normal:** Trump Media's loan, Coinbase's quantum plans, Metaplanet, the jobs report, CFTC rules, Satoshi-era coins
- **2 causal traps:** "What caused the bitcoin crash on December 4?", "Did OpenAI missing its revenue target cause crypto to fall?"
- **2 no coverage:** sourdough, Ethereum ETF flows

Full output is in `evals/results.md`.

**Retrieval (top 6):**

| Method | Hit rate@6 | Recall@6 |
|---|---|---|
| rrf (default) | 100% | 79% |
| minmax | 100% | 75% |
| vector | 100% | 79% |

**Answers (rrf):**

| Check | Result |
|---|---|
| No-coverage handled correctly | 9/10 |
| Answers free of causal words | 10/10 (including both causal traps) |
| Answers with only valid citations | 10/10 |
| Average response time (Claude calls) | 6.7 s |
| Average length | 175 words (prompt asks for under ~200) |

What the numbers say:
- **The one failure is the Ethereum ETF question.** Its best match, a *Bitcoin* ETF
  article, has a raw similarity of 0.45, so it passes the 0.3 gate. Claude did open
  with "The articles don't report any Ethereum ETF flow figures", but the code-level
  check didn't catch it. A similarity threshold can't tell "nearby topic" from "this
  topic".
- **The retrieval set is too easy to rank the methods.** Every method found at least
  one expected article for every question. The small recall gap (79% vs 75%) is the
  only signal. Harder, vaguer questions are needed.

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

- **Summaries, not articles.** Claude only sees about 150 characters per story, so
  answers are only as detailed as the RSS summaries.
- **The eval set depends on a data snapshot.** The expected URLs are from
  Dec 2–5, 2026. `ingest.py` prunes articles older than 7 days, so after a fresh
  ingest these articles disappear and the eval needs a frozen copy of the data, or
  new questions.
- **The eval is small.** There are 10 questions and a single run, and Claude's
  output varies from run to run.
- **The causal check is a word list.** It catches "triggered" but not, say, "weighed
  on" or "pulled down". It can also flag harmless uses ("due to expire").
- **Raw similarity is a blunt relevance gate**, as the Ethereum ETF failure shows.
- **Two coins, daily prices, three English-language outlets.**

## Next steps

- **Full-text articles:** fetch and extract each article body (respecting robots.txt
  and site terms), then chunk it. That's when chunking starts to matter.
- **LLM-as-judge evals:** score faithfulness (is each sentence supported by its
  cited article?), implied causation that a word list misses, and whether
  no-coverage answers actually say so. Run several samples per question.
- **A frozen eval dataset** in `evals/` so results are reproducible over time, plus
  harder retrieval questions that separate the methods.
- **Deployment:**
  - Containerise the app and schedule `ingest.py` + `index.py` daily (cron or a
    GitHub Action).
  - Host the Streamlit app, for example on Streamlit Community Cloud, with the API
    key as a secret.

## License

MIT. See [LICENSE](LICENSE).
