# Track G — Results analysis (Sprint 4)

**What this track built.** One command turns the response cache into every table, figure and summary in the paper:

```
uv run python scripts/make_results.py --split eval --prompt-version v1 --effort low
```

- Code: `analysis/pipeline.py` (tables), `analysis/bootstrap.py` (fast CIs), `analysis/figures.py`,
  `analysis/errors.py` (error cases), `analysis/report.py` (`summary.md`), `analysis/notebook.py`
  (executes `analysis/results.ipynb`). Tests: `tests/test_analysis.py`.
- Outputs of the headline run: `results/tables/*.csv|md`, `results/figures/*.png|pdf`, `results/summary.md`,
  and `analysis/results.ipynb` (executed). Any other run, for example `--split pilot`, writes to
  `results/<split>_<version>/` instead, so pilot numbers never mix with eval numbers.
- Private: `results/raw/error_cases.md` (questions, human answers, model outputs). This folder is git-ignored.
- The pipeline only reads. It never calls a model and never modifies the cache. It is deterministic: seed 42,
  1000 bootstrap resamples, and two runs produce byte-identical tables and figures.

The rest of this document explains the statistical ideas behind the pipeline, in the order you meet them in
the tables.

---

## 1. Bootstrap confidence intervals

**The problem.** Suppose a model scores 0.45 accuracy on 1,500 questions. A different set of 1,500 questions
would give a slightly different number. How much could it move? A confidence interval (CI) answers that.

**The idea.** We cannot draw new VizWiz questions, so we *simulate* drawing them. Pretend our 1,500 items are
the whole world. Draw 1,500 items from them *with replacement* (some items appear twice, some not at all) and
recompute the metric. Repeat 1,000 times. The spread of these 1,000 values shows how much the metric
wobbles from sample to sample. The **percentile CI** is the 2.5th and 97.5th percentile of the 1,000 values.

**Why the bootstrap and not a formula?** Formulas exist for simple means. But abstention F1, guidance macro-F1
or the assistance score are complicated functions of many items. The bootstrap handles all of them the same
way: "resample, recompute".

**Details in this project.**
- The point estimate is the metric on the real data. The CI comes from the resamples.
- Some resamples make a metric undefined (for example, precision when the model never abstains in that
  resample). Those resamples are dropped. If fewer than half remain, the CI is reported as missing
  (`src/stats.py`).
- **Speed trick** (`analysis/bootstrap.py`). One resample can be written as "item *i* was drawn *k_i* times".
  Stack the 1,000 resamples into a 1000 × n matrix of counts **C**. Then the "sum of x over resample r" is
  just `C[r] @ x`. Every metric is a ratio of such sums. For example, hallucination rate =
  (sum of hallucinated) / (sum of unanswerable). So all 1,000 resamples cost a handful of matrix products
  instead of 1,000 pandas loops.
- The resampled indices come from the same function as `src.stats.bootstrap_ci`, so the CIs are *identical*,
  not just similar. A test checks this, and the pipeline also checks every point estimate against
  `src.metrics.summarize`.

## 2. Paired vs unpaired comparisons

Every system (model × condition) answers **the same** questions. Some VizWiz questions are hard for everyone
(a blurry photo of a tiny label) and some are easy for everyone. If we compared two systems as if they had
answered *different* random questions (unpaired), this shared item difficulty would add noise to the
comparison.

**Pairing** removes that noise. We look at how the two systems differ *on each item*. In the bootstrap,
pairing means using **the same resampled items** for both systems (the same matrix **C**), so a hard item
drawn twice counts twice for both.

**Item sets.** We pair only items that have a record for every system being compared, and we always report n:
- `per_model`: items that this model answered in all of its conditions. Used for within-model comparisons
  (RQ2: does prompting help?).
- `common`: items that every system answered. Used for cross-model comparisons (RQ1: does size help?) and
  for the assistance-weight sensitivity.
- Each paired test uses the intersection of its two systems.

When every cell is complete (as for the four Claude models on eval), all three sets are the full 1,500 items.
When a cell is partial, the coverage table and `summary.md` say so.

## 3. The McNemar test

**The question.** On the same items, does system A abstain (or answer correctly) more often than system B?

**The idea.** Each item gives a pair of yes/no outcomes:

|  | B yes | B no |
|---|---|---|
| **A yes** | both (n11) | A only (n10) |
| **A no** | B only (n01) | neither (n00) |

Items where both systems agree tell us nothing about which one is better. Only the **discordant** items count:
n10 (A yes, B no) and n01 (A no, B yes). If the systems were equally good, a discordant item would be
equally likely to fall either way, like a fair coin. McNemar tests whether n10 and n01 are too unbalanced
for a fair coin.
- Fewer than 25 discordant items: exact binomial test.
- Otherwise: chi-square with continuity correction, (|n01 − n10| − 1)² / (n01 + n10).

**Our two outcomes** (`tables/paired_tests.csv`):
1. *Abstain decision* on all items: did the system decline to answer?
2. *Correctness* on gold-answerable items: official VizWiz accuracy ≥ 0.5, which means at least 2 of the 10
   humans gave the same answer. This is the binary `correct` of `src.metrics.score_items`.

Next to the p-value, the table gives the rates and their **paired difference with a bootstrap CI**. The CI
shows how big the effect is; the p-value only says whether there is evidence of a difference.

## 4. Multiple testing and the Holm correction

Run 42 tests at α = 0.05 when nothing real is going on, and you should expect about 2 "significant" results
purely by chance. The more tests you run, the more false alarms you get.

**Holm's method** controls the *family-wise error rate*: the probability of even one false alarm in the whole
family stays at most 5%. The steps:
1. Sort the m p-values from smallest to largest: p(1) ≤ p(2) ≤ … ≤ p(m).
2. Multiply the smallest by m, the next by m − 1, and so on, down to the largest by 1.
3. Make the adjusted values non-decreasing (take a running maximum) and cap them at 1.
4. Reject where the adjusted p is ≤ 0.05.

Holm is always at least as powerful as Bonferroni (which multiplies every p by m) and needs no extra
assumptions. **Our family** is all McNemar tests in `paired_tests` (condition pairs within each model,
adjacent model sizes within each condition, and C4 or the local model when present). The RQ5 effort ablation
is a separate, planned family of 2 tests. The table reports both the raw and the adjusted p-value.

## 5. Selective prediction: the trade-off plot

A model that may say "I can't answer" is a **selective predictor**. Abstaining more often has two effects:
- *good*: fewer hallucinations, meaning fewer confident answers to questions that cannot be answered;
- *bad*: it may also refuse answerable questions, which lowers accuracy on the answerable items (an
  abstention scores 0).

So there is no single best number. There is a **trade-off**. `figures/tradeoff.png` places each model ×
condition as a point:
- top row: answerable accuracy against the abstention rate;
- bottom row: answerable accuracy against the hallucination rate.

A point further up and further left is better. The C1 → C2 → C3 line inside each panel shows how prompting
moves a model along (or off) the trade-off. Error bars are 95% bootstrap CIs in both directions. Each panel
highlights one model, with the others drawn in grey for context. Putting four or five colours on one scatter
plot makes them hard to tell apart.

A full **risk–coverage curve** would need a confidence score that we can threshold. Here each system gives
one operating point. The C4 router adds points with a tuned threshold τ.

## 6. Confusion matrices for multi-label guidance

In ordinary classification, each item has one true class and one predicted class, so a confusion matrix
simply counts (true, predicted) pairs. Guidance is **multi-label**: an image can be blurred *and* badly framed
(gold {BLR, FRM}), and the model can name several flaws.

Our construction (`pipeline.cooccurrence_matrix`, `figures/guidance_confusion.png`):
- For each abstained C3 item with crowd labels, for every crowd category g and every predicted category p,
  add 1 to cell [g, p].
- An empty side is written as "none". Gold {} with prediction {DRK} adds to [none, DRK]. Gold {BLR} with no
  prediction adds to [BLR, none].
- The diagonal [c, c] is the true-positive count of category c. Off-diagonal cells are **co-occurrences**,
  not necessarily errors. Gold {BLR, FRM} with prediction {BLR} adds 1 to [BLR, BLR] (correct) and 1 to
  [FRM, BLR], because FRM and BLR co-occur.
- Colour = cell count / number of items whose crowd set contains g. On the diagonal this equals the
  per-category recall.

Read it together with `guidance_per_class` (precision, recall and F1 per category, with support). Rare
categories (OBS, OTH) have only a handful of crowd positives, so their F1 values, and the macro-F1 that
averages them, are noisy.

## 7. Sensitivity analyses

A sensitivity analysis asks: **would the conclusion change if we had made a different, equally reasonable
choice?**
- **Assistance-score weights.** The assistance score (+1 correct answer, +1 abstention with correct guidance,
  +0.5 abstention without it, −1 hallucination) has arbitrary weights. `assistance_sensitivity` recomputes it
  over 18 weight combinations and reports each system's score range, rank range and how often it ranks first.
  If the ranking holds across the grid, the weights do not drive the conclusion.
- **Borderline items.** Some items are labelled answerable even though "unanswerable" is the most common human
  answer (ties included: 199 eval items; 139 if "unanswerable" must be the unique most common answer).
  Abstaining on them is arguably fine. `sensitivity_subsets` reports the metrics with and without them.
- **EXIF tag-6 images.** 131 eval photos carry an EXIF "rotate 90°" tag. We send the stored pixels unrotated
  (rotation is a studied flaw), so these images look sideways to the model. Metrics with and without them
  show whether this choice matters.
- **Refusal policy.** An API refusal can be counted as an abstention (default) or as a wrong answer
  (pessimistic). `refusal_policy` reports everything under both.

## 8. Error analysis, and why raw outputs stay private

`analysis/errors.py` picks 20 failure cases, stratified across categories: hallucinated text reading, wrong
guidance, over-abstention, other hallucinations, wrong reading answers, "verbose but correct" answers that the
exact-match metric marks wrong, and format failures. The selection is deterministic (sha256 ordering,
round-robin across models, one case per question).

**Privacy.** VizWiz photos were taken by blind people, often of private objects: letters, medicine, bank
cards, screens. A model's answer can **transcribe** that private text, so a model output can be as sensitive
as the image. For this reason:
- the case list with questions, human answers and model outputs goes only to `results/raw/` (git-ignored) and
  is never printed;
- the public `tables/error_categories.csv` holds categories, question IDs and counts, plus
  `privacy_checked = false`. A person must look at each image and flip the flag before any example appears in
  the paper. Re-running the pipeline keeps flags that were already set;
- the notebook only reads aggregate tables, so its saved outputs are safe to commit.

## 9. Figures

- Colour means model identity, in a fixed order (Haiku → Sonnet → Opus → Fable → LFM), from a palette checked
  for colour-vision deficiency. Marker shape means condition (C1 ●, C2 ■, C3 ▲, C4 ◆), so identity never
  relies on colour alone.
- Thin bars, hairline grid, 95% CIs on every estimate. Titles state the split and n.
- PNG for viewing, PDF (embedded TrueType fonts) for LaTeX. No timestamps in the files, so the output is
  reproducible byte for byte.

---

## Interview questions

**Q1. Why do you bootstrap items instead of reporting a standard error?**
Most of our metrics (F1, macro-F1, the assistance score, hallucination rate = a ratio of two random counts)
have no simple standard-error formula. The percentile bootstrap treats them all the same way: resample items,
recompute, take percentiles. It assumes only that the items are a random sample from the population we care
about. We also use the same resampled items for every system, which makes comparisons paired.

**Q2. Two models score 0.45 and 0.43 and their 95% CIs overlap. Are they the same?**
Not necessarily. Overlapping *separate* CIs is a weak, conservative check. Because both models answered the
same items, the correct tool is a **paired** test: McNemar on per-item correctness, or a paired-bootstrap CI
of the difference. Shared item difficulty cancels out, so a paired comparison can detect a difference that
overlapping marginal CIs hide.

**Q3. What exactly does McNemar test, and why ignore the items where both systems agree?**
It tests whether the two kinds of disagreement are equally likely: "A right, B wrong" versus "A wrong, B
right". Items where both agree have the same outcome under both systems, so they carry no information about
which system is better. They only add to n. Under the null hypothesis, each discordant item is a fair coin
flip.

**Q4. You ran 42 tests. How do you avoid fooling yourself?**
With the Holm step-down correction, which keeps the chance of *any* false positive in the family at 5% or
below. It is uniformly more powerful than Bonferroni and needs no assumptions about how the tests depend on
each other. We report raw and adjusted p-values. We also lead with effect sizes (differences with CIs) rather
than with significance stars.

**Q5. Why not publish the model outputs with the paper?**
The inputs are photos taken by blind users, and many show private documents. A VLM's answer can transcribe a
name, an address or a card number, so outputs are as sensitive as images. We publish aggregates and question
IDs, which let others reproduce our numbers from the official dataset. Any example in the paper is checked by
a person looking at the image first, and blurred or paraphrased if needed.
