# Results summary — split=eval, prompts=v1, effort=low

> Missing cells (no records; not in any table): LFM2.5-VL-1.6B C1 (0/1500); LFM2.5-VL-1.6B C2 (0/1500); LFM2.5-VL-1.6B C3 (0/1500)

> Skipped: Haiku 5.5 C4 (0/1500); Sonnet 5.5 C4 (0/1500); Opus 5.5 C4 (0/1500); Fable 5.2 C4 (0/1500); LFM2.5-VL-1.6B C4 (0/1500) (see notes).

All numbers below are filled in by `analysis/report.py` from the tables in `tables/` (none is hand-written). Brackets: 95% percentile bootstrap CIs (1000 resamples, seed 42). Official VizWiz accuracy is the primary accuracy metric.

## Key findings

- **RQ1 (size ladder, C1 Plain; common item set, n=1500 (481 gold-unanswerable)):** hallucination rate (answers on gold-unanswerable items) — Haiku 5.5 0.669 [0.628, 0.712]; Sonnet 5.5 0.661 [0.617, 0.706]; Opus 5.5 0.509 [0.467, 0.551]; Fable 5.2 0.476 [0.434, 0.520]. Along the Claude ladder (Haiku 5.5 → Sonnet 5.5 → Opus 5.5 → Fable 5.2) it decreases monotonically with size. Official answerable accuracy — Haiku 5.5 0.471 [0.442, 0.499]; Sonnet 5.5 0.439 [0.411, 0.466]; Opus 5.5 0.447 [0.420, 0.475]; Fable 5.2 0.399 [0.372, 0.427].
- **RQ2 (prompting; per-model paired items; C1 → C2/C3):** Haiku 5.5: C2 halluc 0.669→0.345, acc 0.471→0.453; C3 halluc 0.669→0.272, acc 0.471→0.452 | Sonnet 5.5: C2 halluc 0.661→0.254, acc 0.439→0.437; C3 halluc 0.661→0.160, acc 0.439→0.371 | Opus 5.5: C2 halluc 0.509→0.331, acc 0.447→0.426; C3 halluc 0.509→0.291, acc 0.447→0.326 | Fable 5.2: C2 halluc 0.476→0.254, acc 0.399→0.438; C3 halluc 0.476→0.170, acc 0.399→0.397. C1 vs C3 McNemar after Holm (family of 42 tests): abstain decisions differ for 4/4 models, binary correctness for 2/4 models.
- **RQ3 (C3 guidance vs crowd flaws, F1 over 7 categories):** Haiku 5.5 micro 0.705 [0.682, 0.728], macro 0.501 (on 445 abstained items); Sonnet 5.5 micro 0.702 [0.681, 0.723], macro 0.507 (on 569 abstained items); Opus 5.5 micro 0.691 [0.666, 0.713], macro 0.489 (on 435 abstained items); Fable 5.2 micro 0.733 [0.712, 0.754], macro 0.546 (on 542 abstained items). Rarest crowd categories on gold-unanswerable items: OTH (support 9), OBS (support 16) — their per-class F1 (and the macro F1) are noisy.
- **Cost and latency (C3_guide; cost from logged cost_usd: batch prices (logged cost_usd); latency from synchronous calls):** Haiku 5.5 $0.13/1000 queries, 1.5 s mean sync latency; Sonnet 5.5 $1.92/1000 queries, 1.1 s mean sync latency; Opus 5.5 $4.09/1000 queries, 1.5 s mean sync latency; Fable 5.2 $7.59/1000 queries, 1.1 s mean sync latency.
- **RQ5 (effort, claude-sonnet-5-5 C3_guide, high − low, paired n=200):** hallucination +0.016 [-0.033, +0.074], abstention F1 +0.014 [-0.026, +0.053], answerable accuracy +0.013 [+0.000, +0.029]; thinking tokens/query 0 → 32; cost/query $0.00190 → $0.00204; McNemar (Holm, 2 tests): abstain_decision p=0.25, correct p=0.25.

## Notes (skipped analyses, data caveats)

- C4 Haiku 5.5: skipped (no tuned tau: results/router/tau_claude-haiku-5-5_dev.json; run `python -m src.router tune --model claude-haiku-5-5`)
- C4 Sonnet 5.5: skipped (no tuned tau: results/router/tau_claude-sonnet-5-5_dev.json; run `python -m src.router tune --model claude-sonnet-5-5`)
- C4 Opus 5.5: skipped (no tuned tau: results/router/tau_claude-opus-5-5_dev.json; run `python -m src.router tune --model claude-opus-5-5`)
- C4 Fable 5.2: skipped (no tuned tau: results/router/tau_claude-fable-5-2_dev.json; run `python -m src.router tune --model claude-fable-5-2`)
- LFM2.5-VL-1.6B (lfm2.5-vl-1.6b): no records on split eval with prompts v1, effort none -- skipped (local model: to be run on Kaggle)
