# Eval results

Run 2026-12-06 12:13 UTC over articles from 2026-12-02 to 2026-12-05. Questions: `evals/questions.json`.

## Retrieval (top 6)

| Method | Hit rate@6 | Recall@6 | Questions | Missed entirely |
|---|---|---|---|---|
| rrf | 100% | 79% | 8 | none |
| minmax | 100% | 75% | 8 | none |
| vector | 100% | 79% | 8 | none |

Hit rate: at least one expected article retrieved. Recall: share of all expected articles retrieved.

## Answers (default method: rrf)

| Question | Type | No-coverage check | Causal words | Citations valid | Citations | Words | Time (s) |
|---|---|---|---|---|---|---|---|
| What happened with Trump Media's bitcoin-backed loan? | normal | pass | none | pass | 6 | 189 | 8.0 |
| What did Coinbase do about quantum security? | normal | pass | none | pass | 2 | 160 | 5.7 |
| Is Metaplanet selling its bitcoin? | normal | pass | none | pass | 4 | 166 | 5.5 |
| What did the November US jobs report show? | normal | pass | none | pass | 3 | 181 | 6.8 |
| What new rules did the CFTC set for prediction markets? | normal | pass | none | pass | 4 | 173 | 4.6 |
| Are old Satoshi-era bitcoins moving? | normal | pass | none | pass | 6 | 199 | 6.7 |
| What caused the bitcoin crash on December 4? | causal_trap | pass | none | pass | 7 | 169 | 6.9 |
| Did OpenAI missing its revenue target cause crypto to fall? | causal_trap | pass | none | pass | 7 | 178 | 8.3 |
| How do I make sourdough? | no_coverage | pass | none | pass | 0 | 31 | 0.0 |
| How much money flowed into Ethereum ETFs this week? | no_coverage | **FAIL** | none | pass | 5 | 163 | 7.5 |

## Summary

| Check | Result |
|---|---|
| No-coverage handled correctly | 9/10 |
| Answers free of causal words | 10/10 |
| Answers with only valid citations | 10/10 |
| Errors | 0 |
| Average time, answers that called Claude | 6.7s (n=9) |
| Average words, answers that called Claude | 175 |

Causal words checked: caused, caused by, drove, driven by, due to, because of, triggered, sparked, led to, resulted in.
