# Track C — Prompts, parsing, metrics and statistics (Sprint 2)

What this track built: the three prompts (C1 Plain, C2 Abstain, C3 Guide) in `configs/prompts_v0.yaml`,
a robust parser for model outputs (`src/prompts.py`), every evaluation metric (`src/metrics.py`) and
the statistics used to compare systems (`src/stats.py`). This page explains each concept from scratch.

---

## 1. VQA accuracy (the official VizWiz/VQA metric)

Every VizWiz question was answered by **10 crowd workers**. Their answers often differ ("soda", "coke",
"coca cola"), so there is no single right answer. The VQA metric gives a model answer credit according
to **how many humans gave the same answer**:

    acc = min( #humans who gave this answer / 3 , 1 )

**Why divide by 3?** If at least 3 of the 10 people independently said the same thing, the answer
is treated as fully correct. Fewer matches earn partial credit: the answer is plausible but less
agreed on.

**Why average over subsets?** The official code repeats the computation 10 times, each time leaving
one human out (the "10 choose 9" subsets), and averages. The model is then judged exactly like a
human whose answer is compared with the other 9. If `k` of the 10 humans match, the score is:

| k matching humans | 0 | 1 | 2 | 3 | ≥4 |
|---|---|---|---|---|---|
| accuracy | 0 | 0.3 | 0.6 | 0.9 | 1.0 |

The value for k=2, worked out: 2 subsets leave out a matching human (1 match left, so 1/3 each). The
other 8 subsets keep both matches (2/3 each). The mean is (2·1/3 + 8·2/3)/10 = 0.6.

**Where our code comes from.** The VizWiz challenge publishes example evaluation code (`API.zip`,
linked from vizwiz.org). Its `vqaEval.py` is a modified copy of the VQA API's `vqaEval.py`
(GT-Vision-Lab/VQA on GitHub, BSD 2-clause license). We ported the VizWiz version faithfully, keeping
the license notice. What we verified by reading the source:
- The **prediction is always normalized**. The **10 human answers are compared as they are**,
  because VizWiz already stores them normalized: only 4 of the 43,190 val answers would change.
- Leave-one-out is done by position, as described above.
- We kept known quirks exactly. The "period" regex was meant to be a lookbehind but is a
  lookahead. At most 32 periods are removed, because `re.UNICODE` (=32) is passed as the count.
  The VizWiz contractions table uses the curly apostrophe ’ in 112 of 120 entries. So the
  prediction "dont" becomes "don’t", which does not match a human "don't".
- All six normalization tables and regexes were compared with the official file by parsing it
  without executing it. They are identical.

## 2. Answer normalization

Before comparing, the model's answer is cleaned:
1. Punctuation `; / [ ] " { } ( ) = + \ _ - > < @ ` , ? !` is removed or turned into a space. If the
   text has a comma between digits ("1,000"), the punctuation is removed without a space, giving "1000".
2. Periods are removed unless followed by a digit ("3.5" stays).
3. The text is lower-cased. Number words up to ten become digits ("two" → "2", "none" → "0").
   Articles (a, an, the) are dropped. Some contractions are restored ("cant" → "can't").

Example: `"The Coca-Cola."` → `"coca cola"`. Normalization cannot shorten a sentence. "It is a can
of Coca-Cola" will never equal "coca cola". That is why every prompt asks for **one to three words,
not a full sentence**. Otherwise a correct model would score about 0.

## 3. Abstention as selective prediction

A model that may say "I can't answer" is doing **selective prediction**. It answers some questions
and abstains on the rest. Two numbers describe it:
- **Coverage**: the share of questions it answers.
- **Selective accuracy** (`accuracy_when_answering`): accuracy on the questions it chose to answer.

Abstaining more usually raises selective accuracy but lowers coverage. In VizWiz, about a third of
the questions (1,385 of 4,319 in val) are labelled unanswerable. There, the ideal behaviour is to
abstain, and in our project, to explain how to retake the photo.

How we decide that a model abstained:
- **C2/C3**: `can_answer == false` in the JSON.
- **C1** (free text): a documented phrase detector. Strong phrases such as "unanswerable" always
  count. Weaker phrases ("can't tell", "too blurry", "not visible") count unless the model then
  commits to a guess ("hard to tell, but it looks like soup"). A hedged guess is an answer.
  Quoted text is ignored, so a label that *reads* "unreadable" is not an abstention. Brand names
  like "I Can't Believe It's Not Butter" are not abstentions either. A reply that is *only* a
  refusal ("No, I can't.", "I cannot", "Sorry, I can't.") also counts. This is a heuristic: check it
  on the pilot outputs.

## 4. Precision, recall, F1 (for abstention)

Treat "the question is unanswerable" as the positive class and "the model abstained" as a positive
prediction:

|  | gold unanswerable | gold answerable |
|---|---|---|
| model abstained | TP (right to abstain) | FP (over-abstention) |
| model answered | FN (**hallucination**) | TN |

- **Precision** = TP / (TP + FP): when the model abstains, how often was that right?
- **Recall** = TP / (TP + FN): of the unanswerable questions, how many did it catch?
- **F1** = 2TP / (2TP + FP + FN), the harmonic mean of the two. It is high only if both are high.

**Hallucination rate** = answered unanswerable questions / all unanswerable questions. This equals
**1 − abstention recall**. A model that never abstains has hallucination rate 1. Its precision is
undefined (0/0), and we report it as NaN rather than invent a value.

## 5. Micro vs macro F1 (for guidance)

In C3 a model can name several flaws at once (blurry *and* dark), so guidance is a **multi-label**
problem over 7 categories (BLR, FRM, OBS, DRK, BRT, ROT, OTH). The predicted categories are the
flaws listed plus the flaws implied by the guidance actions. All MOVE_* actions count as framing (FRM).
- **Micro F1** pools all decisions (every item × category) and computes one F1. Frequent categories
  dominate it.
- **Macro F1** computes F1 per category, then takes the plain average. Each category weighs the same,
  so rare flaws matter as much as blur (44% of val images) or framing (59%). The rare ones are
  OTH 0.7%, OBS 3.2%, DRK 5.5% and BRT 6.0% (see `docs/dataset_card.md`).

Example: predictions {BLR}, {BLR, FRM}, {DRK}, {} against gold {BLR}, {FRM}, {BRT}, {OBS}.
- Micro: TP 2, FP 2, FN 2, so F1 = 0.5.
- Macro: the per-category F1 values are BLR 2/3, FRM 1, DRK 0, BRT 0, OBS 0, so macro F1 = 1/3.
- ROT and OTH never occur, so their F1 is undefined and they are left out (and listed).

"Present" crowd flaws use the dataset's own rule: at least 2 of 5 workers (see `docs/dataset_card.md`).

**Correct guidance for one item** (used in the assistance score) means an item-level F1 of at
least 0.5 between the predicted and the crowd flaw sets. The advice must mostly address real
problems, and naming all 7 flaws does not pay (F1 = 0.25 when only one is real).

## 6. Assistance score and sensitivity analysis

A single "how helpful" number per system. The default weights are:
- +1 × VQA accuracy for an answer to an answerable question;
- +1 for abstaining on an unanswerable question with correct guidance;
- +0.5 for abstaining there without correct guidance;
- −1 for a hallucination.

The weights are value judgments, so we recompute the score over a **grid of weights** (e.g.
hallucination −0.5/−1/−2) and check that the ranking of systems holds (`assistance_sensitivity`,
`sensitivity_summary`). A conclusion that flips when a weight changes slightly is not robust.

## 7. Bootstrap confidence intervals

Our numbers come from ~1,500 questions, not from every possible question. The **bootstrap**
estimates how much a metric would move with a different sample:
1. Draw 1,500 questions *with replacement* from our 1,500, so some repeat and some are left out.
2. Recompute the metric.
3. Repeat 1,000 times (seed 42). The 2.5th and 97.5th percentiles of the 1,000 values form the 95%
   CI (the "percentile" method).

A **paired bootstrap** compares two systems on the same questions. Each resample uses the same
question indices for both systems, and we record the difference. This removes the noise from
question difficulty, which both systems share.

## 8. McNemar's test

Use it to ask whether two systems differ on a yes/no outcome (e.g. "correct?" or "abstained?") for
the *same* items. Only the **discordant pairs** matter:
- n10: A yes, B no
- n01: A no, B yes

If the systems were equally good, a discordant item would be equally likely to go either way, like
a fair coin.
- Few discordant pairs (< 25): an **exact binomial test**. Example: 6 vs 0 gives p = 2 × (1/2)^6 = 0.031.
- More pairs: the chi-square version (|n01 − n10| − 1)² / (n01 + n10). Example: 10 vs 25 gives
  14²/35 = 5.6, so p ≈ 0.018.

## 9. Holm correction

Running many tests (models × conditions × metrics) makes some p < 0.05 by luck. **Holm** controls
the chance of *any* false positive (the family-wise error rate):
1. Sort the m p-values from smallest to largest.
2. Multiply the i-th smallest by (m − i + 1), and never let an adjusted value drop below the one
   before it.
3. Reject the hypotheses whose adjusted p is still below 0.05.

Example: p = [0.01, 0.04, 0.03, 0.005] becomes adjusted [0.03, 0.06, 0.06, 0.02]. Holm is uniformly
more powerful than Bonferroni and needs no independence assumption.

## 10. Prompt-format robustness and JSON repair

We ask C2/C3 for strict JSON, but models (especially a 1.6B local model) sometimes:
- wrap it in ```json fences;
- add chatty text;
- use Python's `True`/`None`;
- use single quotes;
- leave trailing commas;
- run out of tokens mid-object.

The parser first tries strict JSON. It then applies a **repair cascade**:
1. strip the fences;
2. cut out the first balanced `{...}`, closing truncated brackets;
3. apply safe textual fixes (only the five known keys are ever quoted);
4. try `ast.literal_eval`, which reads Python literals and never runs code.

Flaw and guidance words are normalized ("blurry" → BLR, "move back" → MOVE_BACK). Unknown words
are dropped *and recorded*, never silently lost. Every record carries `parse_ok` and `repaired`.

**A parse failure is never hidden.** We report the parse-failure rate per model × condition. By
default, a failure counts as an *answer* whose text is the raw output. So a broken response on an
unanswerable question counts as a hallucination, which is conservative. The alternatives (apply
the C1 detector, or exclude the item) are available for a sensitivity check.

Why it matters: without repair, a model can look "worse" just because of formatting. With silent
repair or silent dropping, results look better than they are. Both repair rate and failure rate
belong in the paper.

**Refusals and truncations.** The API reports *why* a response ended (`stop_reason`).
- **Refusal** (the model declined): never dropped. It is counted separately and scored under two
  rules, and both are reported:
  - "refusal = abstention" (the user got no answer);
  - "refusal = wrong answer": accuracy 0, and a hallucination if the question was unanswerable.
    This is the pessimistic bound.
  If a conclusion holds under both rules, refusals do not drive it.
- **Truncation** (`max_tokens`: the output was cut off): scored as parsed, because the JSON repair
  can often close the object, and counted separately.

## 11. Lenient accuracy (a secondary metric)

**The problem.** The official metric gives credit only when the model's cleaned answer is *exactly*
a string the humans typed. It was designed for older VQA models that pick one short answer from a
fixed list. Generative models like Claude write their own words, and are often more specific than
the crowd. In the pilot, a model said "whole kernel corn" where 7 people said "corn", and "ExpoEcho
banner" where 3 people said "expo echo". Both answers are right, and both score **0**.

**What we added.** `lenient_correct` in `src/metrics.py`, reported as `acc_lenient` next to the
official `acc_answerable`. The official accuracy stays the main metric. An answer counts as
leniently correct if it matches a human answer that **at least 2 of the 10 people** gave:
- **exactly**, or
- **by containment**: one occurs inside the other as whole words. "corn" is inside "whole kernel
  corn", but "corn" is *not* inside "popcorn", because "popcorn" is one word; or
- **with spaces removed**: "expo echo" becomes "expoecho", which is a whole word of "expoecho banner".
  This needs at least 4 letters and must line up with word boundaries, so "salt" never matches
  "unsalted butter".

Three guards stop the obvious mistakes:
- **Yes/no and numbers must match exactly.** Otherwise "not sure, no" would count as "no", and
  "2 or 3" would count as "2".
- **Negations.** "not expired" never counts as "expired".
- **"unanswerable" is never a match.** Abstaining never earns lenient credit either.

**Risks: why it stays secondary.** Containment cannot tell harmless detail from extra wrong
content:
- "red and blue" gets credit for "red";
- "corn or peas" gets credit for "corn";
- "ice cream" gets credit for "ice", and "soup" for "chicken noodle soup".

Longer answers have more chances to contain a crowd word. In the pilot, a long transcription of a
whole screen got credit because it included the crowd's one-word answer "next". So the metric
favours wordy models. Each item is scored 0 or 1, so compare it with the share of officially
"correct" items (at least 2 exact matches), not with the soft 0.3/0.6/0.9 scores. In the pilot those
two official numbers were almost equal, so nearly all of the gap came from containment. Always show
both metrics and read a sample of the items that only the lenient metric credits.

---

## Interview questions and answers

**Q1. Why does VQA accuracy use min(#matches/3, 1) instead of exact match with one answer?**
A. Open-ended questions have several acceptable answers, and humans disagree. Asking for agreement
with at least 3 of 10 annotators rewards answers that several people independently gave. Partial
credit (0.3, 0.6, 0.9) handles answers fewer people gave. Averaging over the 10 leave-one-out
subsets scores the model exactly like a human annotator judged against the other nine.

**Q2. Your model never abstains. What are its abstention precision, recall and hallucination rate?**
A. Recall = 0, because it catches no unanswerable question. The hallucination rate is 1, since
hallucination = 1 − recall. Precision is 0/0, undefined, and I report it as NaN rather than 0 or 1.
F1 = 2TP/(2TP+FP+FN) = 0. That is why I report recall/hallucination and precision together: a model
can trade one for the other.

**Q3. When would you prefer macro F1 over micro F1 for the guidance labels?**
A. When rare categories matter. In VizWiz val, obstruction is present in 3.2% of images and "other"
in 0.7%, while framing (59%) and blur (44%) are common. Micro F1 is dominated by blur and framing,
so a model that never predicts obstruction (for example, a finger over the lens) loses almost
nothing. Macro F1 weights each category equally and exposes that. I report both, plus per-class F1 with support.

**Q4. Why a paired bootstrap / McNemar test instead of comparing two independent CIs?**
A. Both systems answer the same questions, so their errors are correlated: hard images are hard for
everyone. Independent CIs ignore this and are too conservative. Resampling the same items for both
systems (paired bootstrap), or counting only discordant items (McNemar), removes the shared
difficulty and tests the difference itself. With many comparisons, I apply Holm to control the
family-wise error rate.

**Q5. A small model often outputs broken JSON. How do you keep that from biasing the comparison?**
A. Three things. First, a deterministic repair cascade for format-only problems (code fences, Python
literals, trailing commas, truncation), with a `repaired` flag. Second, explicit accounting: the
parse-failure and repair rates are reported for every model and condition. Third, a pre-registered
policy for failures: by default they count as non-abstaining answers, which is conservative for
hallucination claims, plus sensitivity analyses that use the C1 phrase detector or exclude the
items. If a conclusion changes across policies, I say so.

**Q6. Your model's official VQA accuracy is low, but its answers look right when you read them. What do you do?**
A. First I check *why* exact match fails. In our pilot, Claude gave correct but more specific
answers ("whole kernel corn" when the crowd said "corn"), which exact match scores 0. I keep the
official metric as the primary result, because it is comparable with prior work. I add a
pre-defined secondary metric that accepts containment at the word level, and I report both. I
also guard the cases where containment is clearly wrong: yes/no and numbers must match exactly,
negations block a match, and "unanswerable" never matches. Then I read a sample of the items that
only the lenient metric credits, to check that it measures verbosity and not wrong answers.

**Q7. What can go wrong with a containment-based ("lenient") accuracy?**
A. It over-credits answers that contain the right word plus something wrong: "red and blue" for
"red", "corn or peas" for "corn", or "ice cream" for "ice". It rewards length, so a model that
writes long answers can score higher just by mentioning more words. A careless version also
matches inside words ("salt" in "unsalted") or flips meaning ("not expired" for "expired"). That
is why we match whole words only, block negations, require exact matches for yes/no and numbers,
and keep the metric secondary, next to the official one.
