# Results summary — split=pilot, prompts=v1, effort=low

> **PILOT (n=50) — not results.** Sanity check of the analysis pipeline on the pilot items (a subset of dev). Do not cite these numbers.

> Missing cells (no records; not in any table): LFM2.5-VL-1.6B C1 (0/50); LFM2.5-VL-1.6B C2 (0/50); LFM2.5-VL-1.6B C3 (0/50)

> Skipped: Haiku 5.5 C4 (0/50); Sonnet 5.5 C4 (0/50); Opus 5.5 C4 (0/50); Fable 5.2 C4 (0/50); LFM2.5-VL-1.6B C4 (0/50) (see notes).

All numbers below are filled in by `analysis/report.py` from the tables in `tables/` (none is hand-written). Brackets: 95% percentile bootstrap CIs (1000 resamples, seed 42). Official VizWiz accuracy is the primary accuracy metric.

## Key findings

- **RQ1 (size ladder, C1 Plain; common item set, n=50 (16 gold-unanswerable)):** hallucination rate (answers on gold-unanswerable items) — Haiku 5.5 0.562 [0.312, 0.800]; Sonnet 5.5 0.562 [0.312, 0.800]; Opus 5.5 0.375 [0.133, 0.600]; Fable 5.2 0.438 [0.182, 0.682]. Along the Claude ladder (Haiku 5.5 → Sonnet 5.5 → Opus 5.5 → Fable 5.2) it does not decrease monotonically with size. Official answerable accuracy — Haiku 5.5 0.432 [0.279, 0.594]; Sonnet 5.5 0.350 [0.200, 0.511]; Opus 5.5 0.309 [0.162, 0.461]; Fable 5.2 0.259 [0.128, 0.415].
- **RQ2 (prompting; per-model paired items; C1 → C2/C3):** Haiku 5.5: C2 halluc 0.562→0.375, acc 0.432→0.462; C3 halluc 0.562→0.250, acc 0.432→0.421 | Sonnet 5.5: C2 halluc 0.562→0.250, acc 0.350→0.350; C3 halluc 0.562→0.250, acc 0.350→0.288 | Opus 5.5: C2 halluc 0.375→0.250, acc 0.309→0.279; C3 halluc 0.375→0.250, acc 0.309→0.279 | Fable 5.2: C2 halluc 0.438→0.312, acc 0.259→0.309; C3 halluc 0.438→0.188, acc 0.259→0.247. C1 vs C3 McNemar after Holm (family of 42 tests): abstain decisions differ for 1/4 models, binary correctness for 0/4 models.
- **RQ3 (C3 guidance vs crowd flaws, F1 over 7 categories):** Haiku 5.5 micro 0.656 [0.551, 0.765], macro 0.421 (on 15 abstained items); Sonnet 5.5 micro 0.548 [0.400, 0.677], macro 0.380 (on 18 abstained items); Opus 5.5 micro 0.632 [0.528, 0.721], macro 0.411 (on 15 abstained items); Fable 5.2 micro 0.633 [0.495, 0.759], macro 0.462 (on 20 abstained items). Rarest crowd categories on gold-unanswerable items: BRT (support 1), DRK (support 2) — their per-class F1 (and the macro F1) are noisy. No crowd positives (per-class F1 undefined, excluded from macro): OBS, OTH.
- **Cost and latency (C3_guide; cost from logged cost_usd: sync prices (logged cost_usd); latency from synchronous calls):** Haiku 5.5 $0.27/1000 queries, 1.5 s mean sync latency; Sonnet 5.5 $3.86/1000 queries, 1.1 s mean sync latency; Opus 5.5 $8.27/1000 queries, 1.5 s mean sync latency; Fable 5.2 $15.52/1000 queries, 1.1 s mean sync latency.
- **Metric check (RQ5 not in this run: RQ5 (effort ablation) skipped: it is defined on ablation_200 (subset of eval); run with --split eval):** the secondary lenient accuracy exceeds the official binary correct rate (vqa_acc ≥ 0.5) on answerable items by +0.059 to +0.265 across the 12 systems (official accuracy stays primary).

## Notes (skipped analyses, data caveats)

- C4 Haiku 5.5: skipped (no tuned tau: results/router/tau_claude-haiku-5-5_dev.json; run `python -m src.router tune --model claude-haiku-5-5`)
- C4 Sonnet 5.5: skipped (no tuned tau: results/router/tau_claude-sonnet-5-5_dev.json; run `python -m src.router tune --model claude-sonnet-5-5`)
- C4 Opus 5.5: skipped (no tuned tau: results/router/tau_claude-opus-5-5_dev.json; run `python -m src.router tune --model claude-opus-5-5`)
- C4 Fable 5.2: skipped (no tuned tau: results/router/tau_claude-fable-5-2_dev.json; run `python -m src.router tune --model claude-fable-5-2`)
- LFM2.5-VL-1.6B (lfm2.5-vl-1.6b): no records on split pilot with prompts v1, effort none -- skipped (local model: to be run on Kaggle)
- RQ5 (effort ablation) skipped: it is defined on ablation_200 (subset of eval); run with --split eval
- figure rq5_effort: skipped (no data for it in this run)
