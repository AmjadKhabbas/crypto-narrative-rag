# Crypto Narrative RAG

Answers "what's driving crypto this week?" from recent news (RSS) plus price data
(CoinGecko). Every answer cites its sources.

## Stack
- Python 3.11
- Streamlit (UI)
- sentence-transformers `all-MiniLM-L6-v2` (dense embeddings)
- rank_bm25 (keyword search)
- anthropic SDK (answer generation)
- feedparser (RSS), requests (CoinGecko)
- python-dotenv (loads `.env`)

## Layout: one module per concern
- `ingest.py`: fetch RSS articles and CoinGecko prices, write them to `./data`
- `index.py`: chunk articles, build the embeddings and BM25 index, save to `./data`
- `retrieve.py`: hybrid search (BM25 + dense) over the index
- `answer.py`: build the prompt from retrieved chunks and price moves, call Claude, return the answer with citations
- `app.py`: Streamlit UI only; no business logic
- `evals/`: eval questions and scripts (retrieval quality, citation accuracy, causation wording)
- `data/`: all stored data, as JSON (git-ignored)

Modules call each other in one direction only: ingest → index → retrieve → answer → app.

## Rules
- **Keep it simple.** Plain functions and the standard library first. No LangChain, LlamaIndex, vector DB or ORM. Add a dependency only when it removes real code.
- **Data lives in `./data` as JSON**, e.g. `data/articles.json`, `data/prices.json`, `data/index.json`. Embeddings may go in a `.npy` file next to the JSON if JSON gets too slow.
- **Secrets:** read `ANTHROPIC_API_KEY` from `.env` via python-dotenv. Never hard-code keys, print them, or commit `.env`.
- **Never claim causation.** Answers say what *coincided* with price moves ("BTC fell 6% over the same days as reports of X [2]"), never that one event *caused* a move. Wording like "because of", "caused by", "drove", "due to" is not allowed for price moves. Answer prompts and evals must enforce this.
- **Always cite.** Every claim about news points to a numbered source with its title, outlet, date and URL. Price figures cite CoinGecko and their time range. If retrieval finds nothing relevant, say so instead of guessing.
- **Recency matters.** "This week" means the last 7 days. Filter articles by publish date before ranking, and show dates in the answer.
- Respect CoinGecko's free-tier rate limits: cache responses in `./data` and avoid needless refetches.

## Commands
- Install: `pip install -r requirements.txt`
- Ingest: `python ingest.py`
- Build index: `python index.py`
- Run app: `streamlit run app.py`
