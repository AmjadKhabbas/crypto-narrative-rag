# Claim verifier eval

Run 2026-12-08 00:09 UTC on articles from `evals/fixtures/agent.db`. Each draft is checked once (no revision).

| Draft | Kind | Planted error | Verdict on it | Checker's reason | False alarms (unsupported / partial) | Time | Cost |
|---|---|---|---|---|---|---|---|
| wrong-number | planted | 15% overnight fall written as 25% | partial (caught) | Article says bitcoin fell 15%, not 25%; the NSA headline and multi-year lows match. | 0 / 1 of 2 | 1.9s | $0.0038 |
| wrong-entity | planted | Coinbase's 'Code Red' attributed to Kraken | unsupported (caught) | Article says Coinbase, not Kraken, declared the 'Code Red'. | 0 / 1 of 2 | 2.3s | $0.0037 |
| fabricated-detail | planted | Trump Media 'sold bitcoin' to meet the call | unsupported (caught) | Article 2 mentions a margin call and loans but not selling bitcoin to meet it. | 0 / 0 of 2 | 2.2s | $0.0037 |
| overstated-certainty | planted | lender 'has sold' collateral; source says unknown | unsupported (caught) | Article says Blockchain.com has discretion to sell; disclosures don't establish it has exercised those rights. | 0 / 0 of 2 | 2.4s | $0.0038 |
| wrong-date | planted | Q1 2027 proposal written as Q3 2026 | unsupported (caught) | Headline says the proposal is expected in Q1 2027, not Q3 2026. | 0 / 1 of 2 | 2.1s | $0.0038 |
| wrong-citation | planted | jobs figure cited to the Lloyds article | unsupported (caught) | The jobs figure is in article 2, not cited article 1, which is about Lloyds. | 0 / 0 of 2 | 2.3s | $0.0034 |
| wrong-amount | planted | $183 million written as $1.83 billion | unsupported (caught) | Article says $183 million, not $1.83 billion. | 0 / 0 of 2 | 1.7s | $0.0036 |
| reversed | planted | 'no immediate threat' reversed | unsupported (caught) | Article says cryptography faces no immediate threat, the opposite of the claim. | 0 / 0 of 2 | 2.4s | $0.0035 |
| wrong-attribution | planted | Reuters report attributed to Bloomberg | unsupported (caught) | Article attributes the report to Reuters, not Bloomberg. | 0 / 0 of 2 | 2.3s | $0.0037 |
| exaggeration | planted | third-largest lender called the largest | unsupported (caught) | Article calls Lloyds the third-largest lender, not the largest. | 0 / 0 of 2 | 2.0s | $0.0036 |
| clean-dec3 | clean | – | – | – | 0 / 1 of 3 | 2.8s | $0.0043 |
| clean-trump | clean | – | – | – | 0 / 0 of 4 | 2.7s | $0.0045 |
| clean-macro | clean | – | – | – | 0 / 0 of 3 | 2.2s | $0.0038 |
| clean-ai | clean | – | – | – | 0 / 0 of 3 | 2.2s | $0.0035 |
| clean-misc | clean | – | – | – | 0 / 0 of 3 | 2.4s | $0.0038 |

## Summary

| Measure | Result |
|---|---|
| Planted errors caught (partial or unsupported) | 10/10 |
| Planted errors marked unsupported | 9/10 |
| False alarms: correct claims marked unsupported | 0/36 |
| Correct claims marked partial | 4/36 |
| Time per check (mean / max) | 2.3s / 2.8s |
| Cost per check (mean) | $0.0037 |
| **Total cost** | **$0.0561** |

Correct claims the checker flagged:
- wrong-number (partial): Coverage on Dec 3 centred on quantum-security warnings [1][2]. (Articles cover AI-driven security fears and an NSA post-quantum warning; article 2 cites AI, not quantum, warnings.)
- wrong-entity (partial): Exchanges and holders reacted to quantum fears on Dec 3 [1][2]. (Coinbase's quantum response is cited; holders' reaction to quantum fears isn't stated, only accumulation amid a sell-off.)
- wrong-date (partial): Protocols and exchanges responded to the cryptography warnings [1][2]. (Hyperliquid's shift is supported, but Gemini only considers switching to Amazon; the sources don't show an exchange responding to the warnings.)
- clean-dec3 (partial): Decrypt reported bitcoin down 15% overnight to multi-year lows after an NSA warning [1]. (Headline links NSA warning, but summary says AI-powered threats warning; causal link stated more strongly.)
