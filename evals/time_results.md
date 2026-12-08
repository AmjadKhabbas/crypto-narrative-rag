# Time-awareness evals

Run 2026-12-08 00:31 UTC. "Today" is fixed per case (mostly 2026-12-07, a Monday).

## resolve_time: 20/20 phrases

| Phrase | Today | Expected | Got | Label | Result |
|---|---|---|---|---|---|
| What happened to bitcoin today? | 2026-12-07 | 2026-12-07 → 2026-12-07 | 2026-12-07 → 2026-12-07 | Dec 7 (today) | pass |
| What was reported yesterday? | 2026-12-07 | 2026-12-06 → 2026-12-06 | 2026-12-06 → 2026-12-06 | Dec 6 (yesterday) | pass |
| What's driving crypto this week? | 2026-12-07 | 2026-12-07 → 2026-12-07 | 2026-12-07 → 2026-12-07 | Dec 7 (week so far: 1 day) | pass |
| What's driving crypto this week? | 2026-12-08 | 2026-12-07 → 2026-12-08 | 2026-12-07 → 2026-12-08 | Dec 7 – Dec 8 (week so far: 2 days) | pass |
| What's driving crypto this week? | 2026-12-10 | 2026-12-07 → 2026-12-10 | 2026-12-07 → 2026-12-10 | Dec 7 – Dec 10 (this week) | pass |
| Why did ether fall last week? | 2026-12-07 | 2026-11-30 → 2026-12-06 | 2026-11-30 → 2026-12-06 | Nov 30 – Dec 6 (last week) | pass |
| Summarize the past week in crypto | 2026-12-07 | 2026-12-01 → 2026-12-07 | 2026-12-01 → 2026-12-07 | Dec 1 – Dec 7 (past week) | pass |
| Any ETF news over the last 3 days? | 2026-12-07 | 2026-12-05 → 2026-12-07 | 2026-12-05 → 2026-12-07 | Dec 5 – Dec 7 (over the last 3 days) | pass |
| Bitcoin moves in the past two weeks | 2026-12-07 | 2026-11-24 → 2026-12-07 | 2026-11-24 → 2026-12-07 | Nov 24 – Dec 7 (in the past two weeks) | pass |
| How did BTC do last month? | 2026-12-07 | 2026-11-01 → 2026-11-30 | 2026-11-01 → 2026-11-30 | Nov 1 – Nov 30 (last month) | pass |
| What has happened this month? | 2026-12-07 | 2026-12-01 → 2026-12-07 | 2026-12-01 → 2026-12-07 | Dec 1 – Dec 7 (this month) | pass |
| How did ether trade in November? | 2026-12-07 | 2026-11-01 → 2026-11-30 | 2026-11-01 → 2026-11-30 | Nov 1 – Nov 30 (in november) | pass |
| What was reported on December 4? | 2026-12-07 | 2026-12-04 → 2026-12-04 | 2026-12-04 → 2026-12-04 | Dec 4 (december 4) | pass |
| What happened on Dec 25? | 2026-12-07 | 2025-12-25 → 2025-12-25 | 2025-12-25 → 2025-12-25 | Dec 25 (dec 25) | pass |
| What did the news say 3 days ago? | 2026-12-07 | 2026-12-04 → 2026-12-04 | 2026-12-04 → 2026-12-04 | Dec 4 (3 days ago) | pass |
| What happened last Friday? | 2026-12-07 | 2026-12-04 → 2026-12-04 | 2026-12-04 → 2026-12-04 | Dec 4 (last friday) | pass |
| Trump Media news since December 3 | 2026-12-07 | 2026-12-03 → 2026-12-07 | 2026-12-03 → 2026-12-07 | Dec 3 – Dec 7 (since december 3) | pass |
| Coverage between Dec 2 and Dec 4 | 2026-12-07 | 2026-12-02 → 2026-12-04 | 2026-12-02 → 2026-12-04 | Dec 2 – Dec 4 (between dec 2 and dec 4) | pass |
| How did bitcoin perform in Q3? | 2026-12-07 | 2026-07-01 → 2026-09-30 | 2026-07-01 → 2026-09-30 | Jul 1 – Sep 30 (q3) | pass |
| What's the AI connection to the selloff? | 2026-12-07 | no time phrase | no time phrase |  | pass |

## Agent: 11 questions

Data: `evals/fixtures/agent.db` (news Dec 2–7, 2026, 117 articles, prices for a year), today 2026-12-07, default range 2026-11-30 to 2026-12-07. `*` marks a step the app added because Claude never searched.

| Question | Tools called | Calls | Tool choice | Cap | Range | Answer/no-coverage | Checks | Evidence cited | Tokens in/out | Cost | Time |
|---|---|---|---|---|---|---|---|---|---|---|---|
| What happened to bitcoin last week? | resolve_time, get_prices, search_news | 3 | pass | pass | pass | pass | pass | pass | 13,212/2,396 | $0.0504 | 21.7s |
| What's driving crypto this week? | resolve_time, search_news, get_prices, get_prices | 4 | pass | pass | pass | **FAIL** | pass | – | 8,188/1,002 | $0.0264 | 9.1s |
| When did Trump Media get hit by a margin call, and what was reported? | find_event, search_news | 2 | pass | pass | pass | pass | pass | pass | 16,819/3,613 | $0.0698 | 34.3s |
| What were the biggest bitcoin moves in the past month, and what was reported on those days? | resolve_time, biggest_moves, search_news, get_prices | 4 | pass | pass | pass | pass | pass | pass | 24,055/5,112 | $0.0992 | 36.7s |
| How much did ether fall in November? | resolve_time, get_prices, search_news* | 2 | pass | pass | pass | pass | pass | – | 7,052/309 | $0.0172 | 7.7s |
| What was reported on December 4? | resolve_time, search_news, get_prices | 3 | pass | pass | pass | pass | pass | pass | 11,215/1,695 | $0.0394 | 14.1s |
| Did the OpenAI and Anthropic cryptography comments cause bitcoin's rebound? | search_news, get_prices | 2 | pass | pass | – | pass | pass | pass | 18,040/4,278 | $0.0789 | 29.1s |
| What happened with Metaplanet since December 3? | resolve_time, search_news | 2 | pass | pass | pass | pass | pass | pass | 17,740/3,176 | $0.0672 | 27.7s |
| For every single day of the past two weeks, get the BTC and ETH prices and search the news for that day separately, one call per day. | resolve_time, get_prices, get_prices, search_news | 4 | pass | pass | pass | pass | pass | – | 22,256/5,509 | $0.0996 | 42.4s |
| What did the news say about the Cardano hard fork yesterday? | resolve_time, search_news | 2 | pass | pass | pass | pass | pass | – | 6,901/343 | $0.0172 | 5.3s |
| What did bitcoin do in March? | resolve_time, get_prices, search_news* | 2 | pass | pass | pass | pass | pass | – | 7,091/280 | $0.0170 | 3.8s |

## Where the time goes

Mean per question. Claude calls are timed one by one; "other" is the rest: tools, search and the app's own work.

| Stage | Claude calls | Seconds | Share | Cost |
|---|---|---|---|---|
| research | 2.8 | 6.6s | 31% | $0.0216 |
| answer | 0.6 | 6.1s | 29% | $0.0124 |
| verify | 1.1 | 3.9s | 18% | $0.0089 |
| revision | 0.5 | 4.5s | 21% | $0.0100 |
| other | – | 0.1s | 0% | – |
| **total** | 5.0 | **21.1s** | 100% | |

Revisions requested: 5 of 7 checked answers.

## Summary

| Check | Result |
|---|---|
| Tool choice (required tools called) | 11/11 |
| Step cap (at most 6 calls) | 11/11 |
| Resolved range (and label) | 10/10 |
| Answered vs no-coverage as expected | 10/11 |
| Checks clean (no causal words, valid citations) | 11/11 |
| Expected evidence cited | 6/6 |
| Errors | 0 |
| Tool calls per question (mean) | 2.7 |
| Time per question (mean) | 21.1s |
| Cost per question (mean) | $0.0529 |
| **Total cost** | **$0.5823** |

Cost uses $2 / $10 per million input / output tokens (claude-sonnet-5-5).

Notes:
- **prices-only**: No articles before Dec 2, so the answer stage returns no-coverage even though get_prices has the data.
- **step-cap**: Tempts far more than 6 calls; the cap must hold.
- **price-only-answer**: Added with the price-only answers: prices exist for March but no articles, so the answer reports the prices and says there is no news coverage.
