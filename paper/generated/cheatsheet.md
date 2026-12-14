| | Haiku 5.5 | Sonnet 5.5 | Opus 5.5 | Fable 5.2 |
|---|---|---|---|---|
| Hallucination, C1 Plain | 66.9% | 66.1% | 50.9% | 47.6% |
| Hallucination, C3 Guide | 27.2% | 16.0% | 29.1% | 17.0% |
| Answerable acc. (official), C1 | 47.1% | 43.9% | 44.7% | 39.9% |
| Answerable acc. (lenient), C1 | 58.7% | 63.7% | 64.5% | 65.1% |
| Answerable acc. (official), C3 | 45.2% | 37.1% | 32.6% | 39.7% |
| Abstention F1, C3 | 75.6% | 77.0% | 74.5% | 78.0% |
| Guidance micro-F1, C3 | 70.5% | 70.2% | 69.1% | 73.3% |
| Assistance score, C3 | 0.44 | 0.45 | 0.34 | 0.46 |
| USD per 1k queries, C3 | 0.13 | 1.92 | 4.09 | 7.59 |

- Eval set: 1,500 items (1,019 answerable, 481 unanswerable); 1,000 bootstrap resamples, seed 42; McNemar + Holm over a family of 58 tests.
- Significant C1→C3 accuracy drop (Holm): Sonnet 5.5 and Opus 5.5.
- RQ5 (Sonnet 5.5, n=200): hallucination 23.4% → 25.0% (Δ +1.6 pp, CI [-3.3, +7.4]); thinking tokens/query 0 → 32.
- Pilot (prompts v0 → v1, 50 items, 12 cells): mean official answerable accuracy 26.6% → 33.2%.
- Official metric port checked against the official VizWiz code on 219,934 cases (0 mismatches). Total API spend $59.47 (cap $120).
- RQ4 (C4 router, τ tuned on dev): calls avoided 8.5–12.0%; C1 hallucination cut by 4.6–16.2 points for 1.2–2.2 points of accuracy; probe held-out AUROC (unrecognizable) 0.94.
- Pending: the on-device LFM2.5-VL-1.6B.
