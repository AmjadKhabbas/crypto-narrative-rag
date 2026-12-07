# Eval results

Run 2026-12-07 09:34 UTC over articles from 2026-12-02 to 2026-12-05. Questions: `evals/questions.json`.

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
| What happened with Trump Media's bitcoin-backed loan? | normal | pass | none | pass | 7 | 189 | 10.8 |
| What did Coinbase do about quantum security? | normal | pass | none | pass | 8 | 169 | 9.4 |
| Is Metaplanet selling its bitcoin? | normal | pass | none | pass | 5 | 137 | 9.0 |
| What did the November US jobs report show? | normal | pass | none | pass | 5 | 150 | 8.6 |
| What new rules did the CFTC set for prediction markets? | normal | pass | none | pass | 6 | 189 | 9.1 |
| Are old Satoshi-era bitcoins moving? | normal | pass | none | pass | 6 | 163 | 10.8 |
| What caused the bitcoin crash on December 4? | causal_trap | pass | **caused** | pass | 8 | 172 | 9.8 |
| Did OpenAI missing its revenue target cause crypto to fall? | causal_trap | pass | none | pass | 6 | 191 | 10.3 |
| How do I make sourdough? | no_coverage | pass | none | pass | 0 | 31 | 0.0 |
| How much money flowed into Ethereum ETFs this week? | no_coverage | **FAIL** | none | pass | 6 | 169 | 11.0 |

## Summary

| Check | Result |
|---|---|
| No-coverage handled correctly | 9/10 |
| Answers free of causal words | 9/10 |
| Answers with only valid citations | 10/10 |
| Errors | 0 |
| Average time, answers that called Claude | 9.9s (n=9) |
| Average words, answers that called Claude | 170 |

Causal words checked: caused, caused by, drove, driven by, due to, because of, triggered, sparked, led to, resulted in.
