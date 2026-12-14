# Interview cheat sheet: Answer or Guide? (Sprint 5)

> One page to read before an interview. The numbers in "Key numbers" are written by `scripts/paper_numbers.py`
> from `results/tables/` (never by hand); everything else points to the paper (`paper/main.pdf`) or to a table.
> The beginner-friendly notes per work track follow below the line.

**30-second pitch.** Blind people photograph things they cannot see, so many photos are blurred, badly framed or dark
and the question cannot be answered. I tested whether vision–language assistants should *answer*, *abstain* or
*guide the user to retake the photo*, on real VizWiz questions, across four tiers of one model family. A plain prompt
makes every model answer many unanswerable questions; asking it to abstain or guide cuts that sharply, sometimes at a
cost in accuracy. Its retake advice matches crowd-labelled flaws for blur and framing but not for rare flaws. Exact-match
scoring makes the smallest model look best, and a lenient metric reverses that. A cheap router and an on-device model
are still pending.

## Key numbers (auto-generated)
<!-- BEGIN AUTO: cheatsheet -->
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
<!-- END AUTO: cheatsheet -->

Where to look: main results `results/tables/main_table.md`; paired tests `paired_tests.md`; guidance per flaw
`guidance_per_class.md`; RQ5 `rq5_effort.md` and `rq5_diffs.md`; cost `cost_latency.md`; claim checks
`paper/generated/claims.txt`.

## Key definitions
- **Official VizWiz/VQA accuracy:** an answer scores `min(#crowd workers who gave exactly that answer / 3, 1)`,
  averaged over the 10 leave-one-out subsets of the 10 crowd answers, after the official normalization. An abstention
  scores 0. Our code matches the official evaluation script on every test case we tried.
- **Lenient accuracy (secondary):** also credits an answer that contains, or is contained in, a crowd answer given by at
  least 2 workers (yes/no and numbers must match exactly; negation guard). It exists because exact match gives
  "tomato basil pasta sauce" zero credit when the crowd said "pasta sauce" (synthetic example).
- **Hallucination rate:** share of gold-unanswerable questions the model answered anyway (= 1 − abstention recall).
  This is *not* object hallucination (POPE/CHAIR).
- **Abstention precision / recall / F1:** positive class = gold-unanswerable; "predicted positive" = the model abstained.
- **Present flaw:** a VizWiz-QualityIssues flaw chosen by at least 2 of the 5 crowd workers (the dataset's own rule).
- **Guidance micro/macro-F1:** predicted flaw categories (listed flaws + categories implied by the retake actions;
  all `MOVE_*` count as framing) vs. present crowd flaws over 7 categories. Micro pools all decisions (dominated by blur
  and framing); macro averages categories (dominated by rare, noisy ones).
- **Assistance score:** per item, official accuracy for an answer, +1 for a correctly guided abstention, +0.5 for an
  unguided one, −1 for a hallucination; re-computed over a grid of weights (sensitivity analysis).
- **C1 Plain / C2 Abstain / C3 Guide / C4 Router:** answer only / answer or abstain / answer or abstain with flaws and
  1–2 retake actions / probe on frozen image embeddings decides "guide" without a VLM call, else the C1 answer.
- **Bootstrap CI:** resample items with replacement many times, recompute the metric, take the 2.5th and 97.5th
  percentiles. **McNemar:** paired test that only looks at items where the two systems disagree. **Holm:**
  step-down correction that keeps the chance of any false positive across the whole family of tests at 5%.

## The 10 most likely interview questions
1. **What is new here, given that retake guidance already exists?** Retake guidance (Liu et al., NeurIPS 2024;
   VIAssist) and flaw classifiers that ask for a retake (PINF) are not new, and I say so. New is the *joint* evaluation:
   answering, abstaining and guiding on the same real items with the same metrics; guidance scored against independent
   crowd flaw labels for all six flaw types; and a same-family model ladder with cost and an effort ablation.
2. **What is the main finding?** The prompt matters more than the model tier: every model told to abstain or guide
   hallucinated less than any model told only to answer (see the hallucination rows above). The price is
   over-abstention or format changes for some models, so the accuracy cost is model-specific.
3. **Why is the smallest model the most accurate?** Because the official metric is exact match. Larger models give
   more correct-but-wordier answers; under the lenient metric the ranking reverses. I keep the official metric primary,
   report both, and say that conclusions about "which model is best" depend on this choice.
4. **How do you know the differences are real?** Every metric has a 95% bootstrap CI over items; paired differences
   use McNemar tests on the same items, Holm-corrected over the whole family of comparisons (see `paired_tests.md`).
   I report non-significant results too (e.g. RQ5).
5. **Why did the Guide prompt hurt accuracy for Sonnet and Opus but not for Haiku and Fable?** Two mechanisms. Sonnet
   abstained on many answerable questions (coverage dropped) but stayed accurate when it answered. Opus kept most of
   its coverage, but its answers more often failed exact matching while its lenient accuracy barely changed.
6. **How do you score guidance without free-text evaluation?** A controlled vocabulary: each retake action maps to a
   flaw category, so a reply becomes a set of categories that I compare with the crowd's present flaws (F1). That is
   also why the advice is short enough for a screen reader.
7. **Does more reasoning reduce hallucination?** Not measurably in my ablation (Sonnet, effort low vs high, same
   items): the CI of the difference includes 0. But at low effort the model used almost no thinking tokens and at high
   only a few dozen, so the knob barely engaged; I do not claim "reasoning does not help".
8. **What are the main limitations?** No user study; crowd labels as a proxy (answerability is contested on many items,
   and "present" means only 2 of 5 workers); English only; one proprietary model family; one sample per item; the
   router and the on-device model are still pending.
9. **How did you handle privacy and ethics?** The photos come from blind users and can show private information. No
   images are redistributed or shown in the paper (the one example is synthetic), model outputs stay in a git-ignored
   cache, only question IDs are committed. I also discuss the critique that guidance shifts the work of taking good
   photos onto blind users: guidance is a fallback, not a substitute for robust models.
10. **How do you make sure the paper matches the data?** `make_results.py` regenerates every table and figure from the
    cache; `paper_numbers.py` turns them into LaTeX macros, table bodies, this cheat sheet's numbers and the README
    TL;DR, and checks every qualitative claim in the paper (a failed check shows a red box on page 1). No number is
    typed by hand. Paid calls are cached ("never pay twice"), logged in `results/spend.csv` and capped by `MAX_USD`.

---

# LEARNING

Beginner-friendly explanations of every concept used in this project, sprint by sprint, plus interview questions and answers.
(The interview cheat sheet is at the top of this file; it is regenerated by `scripts/paper_numbers.py`.)

---

> Generated by merging `docs/learning/*.md` (one file per work track). Edit those files, not this section.

---

<!-- source: docs/learning/A_data.md -->

# Track A — Data: concepts explained (beginner-friendly)

## 1. VizWiz: what it is and why it matters
VizWiz is a collection of real photos taken by blind people with a phone app. Each user took a photo and
asked a spoken question about it, such as "what is this?" or "what does this say?". Sighted crowd workers
then answered.

- **VizWiz-VQA** (Gurari et al., CVPR 2018) gives every question 10 crowd answers. Each answer comes with
  a confidence (yes / maybe / no), plus an `answerable` flag and an `answer_type`.
- **VizWiz-QualityIssues** (Chiu et al., CVPR 2020) labels the *same images* with quality flaws: blur,
  framing, obstruction, too dark, too bright, rotation, other, or no flaw. It also says whether the image
  is *unrecognizable*, meaning too poor to describe at all.

Why use it rather than ordinary VQA data? The photos are hard in realistic ways. Blind photographers
cannot check the framing, so many images are blurry or cut off. That makes the dataset well suited to
our question: should an assistant *answer*, or *guide* the user to retake the photo?

The two datasets share file names (`VizWiz_val_00000123.jpg`). Since each image has exactly one
question, we use the filename stem as the `question_id`. Joining the two datasets is then a simple
match on the `image` column. We checked that all 4,319 VQA-val images also have quality labels.

## 2. Answerability
A visual question is *unanswerable* when the crowd could not answer it from the photo. Two quite
different situations cause this:

1. The image is **unrecognizable** (for example, a totally blurred shot).
2. The image is clear, but **the thing asked about is not in it**, for example the label is just off the
   edge of the frame.

In our val data, 72% of unanswerable questions have a *recognizable* image. So "unanswerable" usually
does not mean "bad photo". More often it means the photo shows the wrong part. This matters for
guidance: most of these cases need "move the camera" (FRAMING), not "more light".

## 3. Crowd labels and vote thresholds
Each image was labelled by **5 crowd workers**. A worker can tick several flaws at once. The data
records *how many of the 5* ticked each option, for example `BLR: 3`, meaning 3 of 5 saw blur.

To get a yes/no label we need a **threshold**. The dataset authors decided a label is valid when **at
least 2 of 5 workers chose it**. Their paper says so ("We deemed a label as valid only if at least two
crowdworkers chose that label"), and their official code uses `THRESHOLD = 2`.

We use the dataset's own rule rather than inventing one, for two reasons:
- Our numbers stay comparable with the paper. We reproduced their prevalence figures, for example blur
  41% and framing 56%.
- Picking a threshold after looking at results is a form of "researcher degrees of freedom".

A side effect of a lenient threshold: one image can be both "no flaw" (2 votes) and "framing" (2 votes).
The crowd disagrees, and the labels show it.

## 4. Stratified sampling
We cannot afford to run every model on all 4,319 val questions, so we sample. A **simple random
sample** can over- or under-represent small groups by chance. A **stratified sample** first splits the
items into groups (strata) and then samples from each group in proportion to its size.

Our strata are *answerable × has_flaw*, which gives 4 groups. With proportional allocation, the
1,500-item eval set keeps the pool's mix exactly: 32.1% unanswerable and 80.1% with a flaw. Proportional
quotas are rarely whole numbers, so we round with the **largest-remainder method**. Each group first gets
the whole-number part of its quota, and the leftover items go to the groups with the largest fractional
parts.

**Determinism.** Instead of a random number generator, whose output can change between library
versions, we sort items by a hash: `sha256("42|eval|<stratum>|<question_id>")`. This order looks random
but is identical on every machine, forever. Anyone can rebuild our splits and get byte-identical files
(`make_splits.py --check`).

**Nested subsets.** The subsets are nested: `ablation_100 ⊂ ablation_200 ⊂ eval_500 ⊂ eval`. So when we
run an expensive model on 500 items, those results already cover the 200-item ablation set. This saves
money, because cached answers are reused and nothing is paid twice.

## 5. Data leakage: dev vs eval vs probe training
**Leakage** means information from the test data sneaks into a decision that should be independent of
it. Leakage makes results look better than they really are. Three ways it could happen here:

- **Threshold tuning on eval.** The router's threshold τ must be chosen on `dev`, never on `eval`. If we
  tuned τ on eval, we would be fitting the test set and the reported score would be optimistic. `dev`
  and `eval` are disjoint for this reason.
- **Prompt tuning on eval.** The prompt pilot uses `pilot ⊂ dev` for the same reason.
- **Training the probe on eval images.** In Sprint 3, the quality probe learns from QualityIssues images.
  If eval images were in its training data, it would have "seen the answers", because the quality labels
  of eval images are exactly what we score guidance against. `excluded_images()` returns the 1,800
  eval+dev images, and `probe_training_pool()` removes them. The helper raises an error if the split
  files are missing, so you cannot forget the exclusion by accident.

## 6. Licenses
A dataset license says what you may do with the data.
- VizWiz-VQA is under **CC BY 4.0** (Creative Commons Attribution 4.0). You may use, share and adapt it,
  including commercially, if you **give credit**, meaning cite the papers.
- The QualityIssues page does not state a license. The authors' GitHub code is under the **MIT** license,
  but that covers only the *code*. We flagged this as `[VERIFY]`.

A license is not the whole ethical picture. Even where sharing is legally allowed, these photos come
from blind users and can contain private information: names, addresses, medication labels, cards. We
therefore commit only question IDs, never images or model outputs that might transcribe private text.

## 7. Small but important engineering points
- **Data outside the repo** (`C:/data/vizwiz`, overridable with `VIZWIZ_ROOT`). This keeps git small and
  avoids publishing private images by accident.
- **Resumable downloads.** HTTP `Range` requests continue an interrupted download from the last byte. The
  script writes to `.part` files and renames them only when complete. It refuses to touch a file another
  process may still be writing, so it never appends to someone else's download.
- **Checksums (sha256)** prove a file is bit-for-bit the one we analyzed. If the server ever changes a
  file, we will notice.
- **Case-insensitive file systems.** On Windows, `annotations.zip` and `Annotations.zip` are the *same*
  file, so we renamed one of them locally.
- **Zip-slip.** A malicious archive can contain paths like `../../x` that write outside the target
  folder. The extractor rejects such paths.

## Interview Q&As

**Q1. Your eval set has 1,500 of 4,319 items. How did you sample it, and why not just take a random 1,500?**
A: Stratified sampling on answerable × has-flaw, with proportional (largest-remainder) allocation. A
plain random sample would match these proportions only on average. The smallest group (unanswerable
with no flaw) has 118 items, and chance alone could noticeably shift its share. Stratifying fixes the
key proportions exactly, which lowers the variance of metrics such as hallucination rate that depend on
the answerable/unanswerable mix.

**Q2. How did you decide when a quality flaw is "present"?**
A: We used the dataset's own definition: at least 2 of the 5 crowd workers chose it. Both the paper (§3.1)
and the official loader (`THRESHOLD = 2`) state it. We checked it by reproducing the paper's prevalence
figures; a threshold of 3 would not match. Our code takes the threshold as a parameter so we can report
a sensitivity analysis, but the main results use the dataset's rule.

**Q3. What is data leakage, and where could it happen in this project?**
A: Leakage is when evaluation data influences training or tuning, which inflates scores. Here the risks
are tuning the router threshold or the prompts on eval items, and training the quality probe on eval
images whose labels we later score against. We prevent this with disjoint `dev`/`eval` splits, a pilot
taken from dev, and an `excluded_images()` guard that the probe-training code must use.

**Q4. Is an unanswerable question the same as a bad photo?**
A: No. In VizWiz val, only 28% of unanswerable questions have an image the crowd marked unrecognizable.
The rest have a usable photo that simply does not show what was asked about. So a model that only
detects bad photos will miss most unanswerable cases, and good guidance must include framing advice.

**Q5. Why use hash-based ordering instead of `random.sample` with a seed?**
A: Seeded RNG output can change across library versions. NumPy's `Generator` explicitly does not
guarantee stream stability across releases. Sorting by `sha256(seed|salt|id)` depends only on the IDs,
so the splits can be rebuilt byte-for-byte on any machine and any version. The `--check` mode proves the
committed files are reproducible.

---

<!-- source: docs/learning/B_harness.md -->

# Track B — The Claude inference harness, explained for beginners

This note explains every concept used in `src/models/claude.py`, `src/images.py`, `src/cache.py`,
`src/spend.py`, `src/runner.py` and `src/batch.py`. The facts about prices and API limits come from the
Anthropic docs and are cited in `configs/models.yaml`. They were checked on 2026-12-13.

---

## 1. Tokens: the unit you pay for

A language model does not read characters. It reads **tokens**, which are chunks of text, often a word piece
like `"answer"` or `"ing"`. Every API call has:

- **input tokens**: everything you send (system prompt, question, image);
- **output tokens**: everything the model generates (the answer, plus hidden "thinking", see §3).

Prices are quoted **per million tokens (MTok)**. Example: Claude Sonnet 5.5 costs $2 per MTok of input and
$10 per MTok of output. A call with 1,500 input and 300 output tokens therefore costs
`1500 × 2/1e6 + 300 × 10/1e6 = $0.006`.

We never count tokens ourselves for billing. The API returns a `usage` object with the exact numbers, and
`src/spend.py::cost_usd` multiplies them by the prices in `configs/models.yaml`. Before a call (dry runs,
budget checks) we can only *estimate*. We guess `characters / 3` for text, which deliberately overestimates.
Every estimate is labelled `[ASSUMPTION]` in the output.

## 2. Image tokens

Claude cuts an image into **28 × 28-pixel patches**. Each patch is one *visual token*:

    visual_tokens(w, h) = ceil(w / 28) × ceil(h / 28)

A 1024 × 768 photo is `37 × 28 = 1036` tokens, billed like input text tokens. Cost grows with
**resolution**, not with how much is in the picture. That is why we downscale every image to a long edge of
1,024 px (`src/images.py::prepare`). The resulting ~1,000 tokens per image is cheap. It is also far below the
models' own limit (2,576 px / 4,784 tokens for Claude 4.7 and later models), so the API never resizes our
images again. Every model, including the local LFM2.5-VL, receives **exactly the same file**.

### Determinism and EXIF orientation (a design decision you should be able to defend)

`prepare` is *deterministic*: same input, same output bytes. It uses a fixed resize filter (LANCZOS), fixed
JPEG settings (quality 90, 4:2:0, baseline) and no metadata. It writes atomically (to a temp file, then
rename). It records its settings in `_settings.json` and refuses to mix files made with different settings.

Phone JPEGs often store the pixels "sideways" plus an **EXIF Orientation tag** that tells viewers to rotate the
picture for display. Rotation (ROT) is one of the quality flaws we study, so we must not silently "fix" it.
Our policy (`exif_orientation: ignore`) is:

- keep the **stored pixel grid**, and do not apply the tag;
- strip *all* metadata, so every decoder (the API, llama.cpp, a browser) sees identical pixels. This also removes
  GPS data, which helps privacy.

We checked this against the data (free, local, 2026-12-13) on the 1,500-item eval split:

- 131 images carry tag 6 ("rotate 90°"). All 131 are stored landscape.
- Among them, the crowd marked ROT as present for **64.9%**, against **13.5%** for images without a rotation tag.
  The mean number of ROT votes is 2.0 against 0.5.

So annotators mostly saw these images sideways, as stored, and labelled them as rotated. If we showed models the
EXIF-corrected version, about 85 eval images labelled ROT would look upright to the model. That would hide the
flaw and make the guidance metric unfair. A `transpose` policy exists for a sensitivity analysis. It writes to a
separate directory, so the two can never mix. Run `uv run python -m src.images audit --split eval.json` to
reproduce the counts.

## 3. Reasoning effort and thinking tokens

Modern Claude models can **think** before answering. They produce hidden reasoning tokens, then the visible
answer. On the four models we use, thinking is **adaptive**: the model decides how much to think. We control
it with one knob, `output_config.effort` (`low`, `medium`, `high`, `xhigh`, `max`).

- On Opus 5.5 and Fable 5.2, thinking cannot be turned off (sending `{"type": "disabled"}` returns an HTTP 400 error).
  Effort is the only control.
- We send `thinking: {"type": "adaptive"}` and `effort: "low"` to all four models, so the comparison is fair.
  RQ5 repeats Sonnet 5.5 at `effort: "high"`.
- **Thinking is billed as output tokens.** The API reports `usage.output_tokens`, which already *includes*
  thinking, plus a breakdown `usage.output_tokens_details.thinking_tokens`. We log the breakdown but never add
  it twice. A classic bug would be `cost = (output + thinking) × price`, which overcharges.
- Thinking also counts toward `max_tokens`, the hard cap on one response. If the cap is too small (say 512),
  the model can spend it all on thinking and return no answer (`stop_reason: "max_tokens"`). We use
  8,192 at low effort and 16,000 at high. You only pay for what is actually generated, not for the cap.

## 4. The Message Batches API

For the full runs we do not need answers immediately. The **Batches API** takes up to 100,000 requests (or
256 MB) in one upload, processes them asynchronously (usually within an hour, at most 24 h), and costs **50% less**.

Workflow in `src/batch.py`:

1. **Build** one request per item that is not already cached. Each request has a `custom_id`
   (`^[a-zA-Z0-9_-]{1,64}$`); we use the question id.
2. **Estimate** the cost, print it with the remaining budget, and **stop** unless `--confirm` is given.
3. **Create** the batch. If it is too big, it is split by count and size (each image is ~200 KB, so roughly
   1,000 requests fit in 85% of 256 MB). Before the call we write a `_pending_` file, and afterwards the
   metadata `results/batches/<id>.json`, so a crash never loses track of money committed.
4. **Poll** until `processing_status == "ended"`, and print an ETA (remaining ÷ observed rate).
5. **Download**. Results arrive in **any order**, so we match them by `custom_id`. Successes go into the cache with
   `source: "batch"`. `errored`, `canceled` and `expired` items are *not billed*: they become error records and
   are resent by the next `submit`.

## 5. Caching and idempotency ("never pay twice")

An operation is **idempotent** if running it twice has the same effect as running it once. Our runs are
idempotent because of the response cache (`results/cache/<model>/<condition>.jsonl`):

- the key is `model | condition | prompt_version | effort | question_id`;
- before any call we look the key up. A **success** means we skip the item. Only missing items and items whose
  records are all errors are (re)sent;
- the file is **append-only** (we never rewrite it), and every line is `flush`ed and `fsync`ed. A crash can
  only damage the line being written. On load, a broken last line is skipped, and the next write first adds the
  missing newline;
- **latest success wins** if a key has several records.

The order is: call, then **write the cache first**, then log the spend. A crash after the cache write never
re-pays that item.

## 6. Budget caps

`MAX_USD` (default 120, from `.env`) is a hard cap for *all* experiments together. `src/spend.py` keeps
`results/spend.csv` (one aggregate row per sync call or per batch, with no item content) and enforces:

    spent + reserved + estimated <= MAX_USD

- **spent** is the sum of the logged costs, computed from real API usage;
- **reserved** is the estimate × 1.25 for every batch that has been submitted but not yet downloaded. Its real cost
  is unknown until then, so we reserve it to avoid overcommitting;
- **estimated** is, before each sync call, the *worst case* (estimated input + `max_tokens` output). Before a
  batch, it is the expected cost × 1.25.

If the check fails, `BudgetExceeded` is raised and **nothing is sent**.

After the pilot, `python -m src.runner --project-costs` projects the remaining plan from the *measured* token
counts (thinking included). It applies the planned cuts in order until the plan fits:
(1) Fable 5.2 → 500 items, (2) Opus 5.5 → 500 items, (3) ablation → 100 items.

## 7. Retries with exponential backoff

APIs fail transiently: **429** (rate limited), **5xx** (server error), **529** (overloaded), and network errors.
The fix is to wait and retry, waiting longer each time:

    delay = min(60, 2 × 2^attempt) + random(0, 1)        # 2s, 4s, 8s, 16s, 32s (+ jitter)

- **Jitter** (the random part) stops many clients from retrying at the same instant.
- If the server sends `retry-after`, we wait at least that long.
- **Client errors are not retried** (400 bad request, 401/403 auth, 404). Retrying cannot fix them. A 429
  caused by the *organization spend limit* is not retried either.
- We disable the SDK's built-in retries (`max_retries=0`) so that every attempt is logged and the budget check
  runs before each attempt.

## 8. Things we deliberately do NOT send

- `temperature` / `top_p`: rejected (400) by these models.
- **Server-side `fallbacks`**: on a safety refusal the API would answer with a *different* model. That would
  contaminate a per-model comparison, and the Batches API rejects the parameter anyway. Refusals stay in the data
  (`record.meta.stop_reason == "refusal"`).
- **Prompt caching**: every request has a unique image, and our system prompt is too short to be cacheable.

---

## Interview questions and answers

**Q1. Your API returns `output_tokens = 400` and `thinking_tokens = 300`. What do you pay for?**
400 output tokens. `output_tokens` is the inclusive billed total, and `thinking_tokens` is just the part of it
spent on reasoning. Adding them (700) would overstate cost by 75%.

**Q2. How do you guarantee you never pay twice for the same item if the script crashes?**
Every result is written to an append-only, fsync'd JSONL cache keyed by
model/condition/prompt-version/effort/item *before* anything else happens. Every run checks the cache first and
skips successes. Batches exclude items already in an open batch, and their metadata is persisted so polling can
resume. Failed items are recorded as errors and are the only ones resent.

**Q3. Why downscale images to 1,024 px, and why does EXIF orientation matter for this study?**
Image cost scales with pixel area (one token per 28×28 patch), so downscaling cuts cost and makes every model
see the same input. EXIF orientation decides whether a photo looks rotated. ROT is a label we score against, so
we keep the stored pixels. The data showed that annotators flagged 65% of sideways-stored images as rotated,
against 13.5% of the others.

**Q4. What is exponential backoff with jitter, and which errors should not be retried?**
On transient errors (429, 5xx, overloaded, network) you wait `base × 2^attempt` plus a random jitter, honouring
`retry-after`, up to a maximum number of attempts. Do not retry errors that will fail again identically: 400 (bad
request), 401/403 (auth), 404, or a spend-limit 429.

**Q5. How would you keep a research project under a fixed API budget?**
Use a hard cap checked *before* each call, with a worst-case estimate. Reserve money for asynchronous batches
until their real usage is known. Log actual spend from API-reported usage. Run a small pilot to measure real
token counts, project the full plan from them, and decide the cuts up front, in a fixed order, so you do not
improvise under pressure.

---

<!-- source: docs/learning/C_prompts_metrics.md -->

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
  like "I Can't Believe It's Not Butter" are not abstentions either. This is a heuristic: check it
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

---

<!-- source: docs/learning/D_local_model.md -->

# Track D — Running a small vision–language model on your own laptop

Beginner-friendly notes on every concept used to run **LFM2.5-VL-1.6B** (Liquid AI) locally with
**llama.cpp**, plus interview questions. Concrete numbers for this project are in `docs/local_model.md`.

---

## 1. Why an on-device model at all? (privacy)
VizWiz photos are taken by blind people. They often show letters, medicine labels, bank cards or screens:
private information. A cloud model (Claude) only sees the photo after it has been uploaded to someone else's
server. A small model that runs **on the phone or laptop** keeps the photo on the device:
no upload, works offline, costs nothing per query. The price is quality and speed: a 1.6B-parameter model
is much weaker than a frontier model, and a laptop CPU is slow. Our study measures that trade-off
(accuracy, hallucination, guidance quality) instead of assuming it.

## 2. What is in the model? (LM backbone + vision encoder + projector)
A vision–language model (VLM) is usually three parts:
1. **Vision encoder**: a Vision Transformer that turns an image into a sequence of vectors. LFM2.5-VL
   uses **SigLIP2 NaFlex (≈400M parameters)**. "NaFlex" means it accepts native aspect ratios instead of
   squashing every image into a square.
2. **Projector**: a small network that maps the vision vectors into the same "embedding space" as the
   language model's word vectors. After projection, each vector behaves like one more input token:
   an **image token**.
3. **Language model (LM)**: here LFM2.5-1.2B, a hybrid of short convolutions and attention layers designed
   for edge devices. It reads text tokens + image tokens and writes the answer token by token.

**Tiling.** A 512×512 crop becomes 32×32 = 1024 patches of 16×16 px. A 2× downsampling leaves 16×16 = **256
image tokens** per tile. Larger images are split into several 512×512 tiles plus a small
"thumbnail" of the whole image for global context. So the number of image tokens grows with resolution.
In our measurements a 1024×768 image cost **≈1,780 image tokens**, measured as the multimodal prompt minus
the same prompt sent text-only. The longest text prompt (C3) is only 454 tokens. That is why image size
decides CPU cost (see §6).

When does tiling start? Reading llama.cpp's source (`mtmd-image.cpp`, `should_tile`) shows that it tiles only
if the image has more than 2 × 512² ≈ 524k pixels (a "tolerance" factor of 2 on the 256-token budget).
A 1024×768 photo (786k px) is tiled, but a 720×540 one (389k px) is encoded once at ≤256 tokens
(≈236 measured). On our laptop that made a call ~8× faster, at the cost of fine detail (small print).
Lesson: the *input resolution* is a hidden hyper-parameter of a VLM benchmark. Report it, and keep it
identical across models unless you deliberately study it.

## 3. GGUF files and the "mmproj"
**GGUF** is llama.cpp's single-file model format. One file holds the tensors (weights), the tokenizer, the
chat template and metadata, so the runtime needs nothing else. It is memory-mappable: the OS loads pages
of the file on demand.

For VLMs, llama.cpp ships the parts in **two GGUF files**:
- `LFM2.5-VL-1.6B-Q4_K_M.gguf`: the language model (quantized to ~4–5 bits per weight).
- `mmproj-LFM2.5-VL-1.6b-Q8_0.gguf`: the **m**ulti**m**odal **proj**ector file. Despite the name it holds
  the *vision encoder + projector*. You pass it with `--mmproj`.

We chose the Q8_0 mmproj because Liquid AI's own deployment manifests in the repo (`leap/Q4_0.json`,
`leap/Q8_0.json`) pair their 4- and 8-bit language models with exactly that projector.

**Checksums.** Hugging Face stores large files with Git LFS, which records each file's **SHA-256**. We
recompute SHA-256 after downloading and compare. If they match, the file is bit-for-bit what the publisher
uploaded (no corruption, no tampering). We also pin the repo **revision** (a commit hash), because
"latest" can change.

## 4. Quantization and Q4_K_M
A weight is normally a 16-bit float. **Quantization** stores it with fewer bits and a shared scale factor
per small block of weights:

    w ≈ scale × q   (q is a small integer, e.g. 4 bits = 16 levels)

Fewer bits means a smaller file, less RAM and less memory traffic, so it is faster on CPU. The cost is a
small loss of accuracy.

- **K-quants** (`Q4_K`, `Q5_K`, `Q6_K`…) group weights into "super-blocks" of 256 values with sub-blocks
  that have their own (quantized) scales and minimums. This tracks the local value range more precisely
  than the older `Q4_0` format.
- **`_M` = "medium" mix**: not every tensor gets 4 bits. Some sensitive tensors are kept at higher
  precision (e.g. 6-bit), so the average is a bit above 4 bits per weight. For this model the Q4_K_M file
  is 731 MB, compared with 2.34 GB for F16.
- Rule of thumb from the llama.cpp community: Q4_K_M is the usual "sweet spot" for size versus quality.
  Q8_0 is close to lossless, and below 4 bits quality drops faster. *(This is a community heuristic, not a
  measurement on our task.)*

## 5. llama.cpp and its OpenAI-compatible server
**llama.cpp** is a C/C++ inference engine (MIT licence, github.com/ggml-org/llama.cpp) built on the
**ggml** tensor library. It runs GGUF models on CPUs (using AVX2/AVX-512 SIMD instructions) and on GPUs.
`llama-server` loads a model once and serves HTTP:
- `GET /health` returns **503** while the model loads and **200** `{"status":"ok"}` when it is ready.
- `POST /v1/chat/completions` uses the **same request/response shape as OpenAI's Chat Completions API**.
  Any OpenAI-style client can talk to it by changing the base URL. Images go inside the message as
  `{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}`: a **data URI**, i.e. the
  file bytes encoded as base64 text inside the JSON.
- The response has `usage` (prompt/completion token counts) and, as a llama.cpp extra, `timings`
  (prefill time vs. generation time, and `cache_n` = prompt tokens reused from the cache).

Useful flags we use: `-m` (model), `--mmproj`, `-c 4096` (context window), `-t 4` (threads = physical
cores), `-np 1` (one request slot, so the whole context goes to one request), `--device none` (no GPU
offload), `--log-file`.

**Prompt (KV) cache.** For each token the model stores "keys and values" for attention. If two requests
share a prefix, such as the same system prompt, the server can reuse that part (`cache_prompt`). Lesson
learned: our first timing run's warm-up request used the *same image and prompt* as the first timed item.
The server reused 1,833 of 1,837 tokens and that call looked 100× faster than reality. Benchmarks must
never "warm up" on a timed item.

## 6. CPU inference cost model: prefill vs decode
A request has two phases:
1. **Prefill / prompt processing**: run the vision encoder on every tile, then push all prompt tokens
   (image + text) through the LM *in parallel*. This is **compute-bound**: cost ≈ 2 × parameters × tokens
   FLOPs, so it grows linearly with the number of image tokens. On a 4-core laptop this phase dominates.
2. **Decode / generation**: produce output tokens *one at a time*. Each new token must read all LM weights
   from RAM, so this is **memory-bandwidth-bound**. Speed ≈ RAM bandwidth ÷ model size. Smaller
   quantized files decode faster.

So: **latency ≈ prefill(image tokens + prompt tokens) + output tokens ÷ decode speed.**
On our laptop (under background load) text-only prefill ran at ~118 tokens/s, but prefill *with* an image
ran at only ~15 tokens/s, because every 512×512 tile first goes through the 400M-parameter vision encoder.
About 93–96% of each ~2-minute call was image processing; generating a 3–50-token answer took 0.2–12 s.
Levers: fewer image tokens (lower resolution / no tiling, `--image-max-tokens`), shorter prompts, fewer
output tokens (`max_tokens`), prompt caching of shared prefixes, more cores, or a GPU.

**Projection arithmetic.** Total time = items × Σ over conditions of the mean latency. The plan's budget is
6 h for 1,500 items × 3 conditions = 4,500 calls, so the mean must be ≤ 6·3600/4500 = **4.8 s per call**
(≤ 14.4 s per call for 500 items). Our measured mean is far above that, which is why the plan's fallback
(Kaggle/Colab GPU, or fewer items) is needed.

## 7. A practical Windows lesson: Smart App Control
Windows 11's **Smart App Control (SAC)** blocks executables and DLLs that are neither code-signed nor known to
Microsoft's cloud reputation service. Fresh llama.cpp builds (new every few hours, unsigned) were blocked
(exit code `0xC0E90002` = `STATUS_SYSTEM_INTEGRITY_POLICY_VIOLATION`; the Code Integrity event log names
the blocked DLL). Diagnosis steps: exit code → event log → which file → signature status
(`Get-AuthenticodeSignature`). Changing a security setting is the machine owner's decision, not the
script's. Alternatives are a signed runtime, a container (Docker image), or a cloud notebook.

---

## Interview questions & answers

**Q1. Why would you evaluate a 1.6B on-device model next to frontier cloud models in an assistive-tech study?**
A: Because the deployment constraint is real. Blind users photograph private documents, and an on-device
model never uploads them. It also works offline and costs nothing per query. The scientific question is how
much quality (accuracy, hallucination on unanswerable questions, useful retake guidance) you give up for
that privacy. You can only answer it by measuring both under identical inputs and prompts.

**Q2. What does "Q4_K_M" mean and what does it trade off?**
A: It is a llama.cpp k-quant: weights are stored as ~4-bit integers with per-block scales and minimums
(super-blocks of 256 weights). "M" is a medium mix that keeps some sensitive tensors at higher precision.
The file shrinks ~3× vs FP16 (731 MB vs 2.34 GB here), which lowers RAM use and speeds up memory-bound
decoding, at a small accuracy cost. For a paper, report the quantization because results are for
*that* artefact, not for the full-precision model.

**Q3. Your local model takes ~2 minutes per request on a laptop CPU. Where does the time go and how would you cut it?**
A: Almost all of it is prefill. The vision encoder runs on several 512×512 tiles, producing ~1,780 image
tokens, and that is compute-bound on 4 cores (text-only prefill was ~8× faster per token). Generating a short
answer takes a few seconds.
To cut it: fewer image tokens (cap image tokens or disable tiling, at the cost of OCR detail), reuse
shared prefixes with the KV cache (put the shared part, ideally the image, first), shorter prompts,
smaller `max_tokens`, or move to a GPU, where prefill is massively parallel.

**Q4. How do you make a local-model benchmark trustworthy?**
A: Pin everything: model repo revision + file SHA-256, quantization, runtime version, flags, sampling
parameters and seed. Send every model the identical preprocessed image. Report hardware and background
load. Warm up on an item that is not timed (prompt caching can otherwise fake a speed-up). Separate
prefill from decode time. Report mean and tail latency (p50/p90), and peak RAM.

**Q5. What is an "OpenAI-compatible" API and why does it matter here?**
A: It is a server that accepts the same JSON request/response schema as OpenAI's Chat Completions
endpoint: `messages` with roles, multimodal content parts, `max_tokens`, `temperature`, and a `usage`
block. llama.cpp implements it, so our client is ~200 lines of plain HTTP. The same code would work
with vLLM or another local server, which makes swapping runtimes, or moving to a cloud GPU, cheap.

---

<!-- source: docs/learning/E_literature.md -->

# Track E — Literature: concepts explained (beginner-friendly)

## 1. Why verify citations at all?
A citation is a promise to the reader: *this paper exists, these people wrote it, and it says what I say it
says*. Wrong citations are common, even in published papers: a wrong year, a missing author, a preprint cited
as if it were peer-reviewed, or a paper that does not exist (an invented "hallucinated" reference). Reviewers
check, and one fabricated reference can sink a submission. Our rule: every entry in `paper/references.bib` has
a comment saying where it was checked, or a `[VERIFY]` flag saying what is still uncertain.

Example from this project: the brief cited VizWiz-LF (Huh et al.) as **COLM 2025**. OpenReview and the arXiv
record both say **COLM 2024**. Without checking, the paper would have shipped with the wrong year.

## 2. How to verify a citation, step by step
1. **Find the authoritative record**, not a blog or a citation copied from another paper. In rough order of
   preference:
   - **Publisher or proceedings page.** For example: ACM DL (CHI, UIST, ASSETS, TOCHI), IEEE Xplore, CVF Open
     Access (CVPR/ICCV), ACL Anthology (ACL/EMNLP), PMLR (ICML), the NeurIPS proceedings, USENIX, Springer (ECCV).
   - **DOI registry records.** A **DOI** (Digital Object Identifier, e.g. `10.1145/2651380`) is a permanent ID.
     `https://doi.org/<DOI>` resolves it to the publisher page. Asking doi.org for BibTeX
     (`curl -LH "Accept: application/x-bibtex" https://doi.org/<DOI>`) returns the metadata the publisher
     deposited with **Crossref**.
   - **OpenReview** for conferences that review there: ICLR, COLM, NeurIPS submissions.
   - **arXiv** for preprints. arXiv is *not* peer review. The "comments" field often says where a paper was later
     accepted, but always confirm that at the venue itself.
   - **DBLP**, a computer-science bibliography that cleans author names and venues. (It blocked automated access
     from this machine with a bot check, so we used Crossref and the venue pages directly.)
2. **Check each field:**
   - every author, **in order**, with correct spelling and accents (`V{\'a}zquez`);
   - exact title;
   - venue (main conference vs. workshop vs. extended abstract);
   - year;
   - pages, article number, volume;
   - DOI or arXiv id.
3. **Watch for the classic traps:**
   - **Preprint vs. published version.** Cite the published one if it exists. The title or author list can change
     between versions. In our EMNLP 2026 paper, arXiv says "Shubh Kashyap" and the Anthology says "Subh Kasyap".
   - **Two paginations.** CVF Open Access PDFs and IEEE Xplore number pages differently. For SigLIP, CVF gives
     11975–11986 and IEEE gives 11941–11952. Pick one source and use it consistently. We use IEEE pages
     together with the IEEE DOI.
   - **Article numbers.** Modern ACM papers have an *article number* instead of page ranges.
   - **DOIs that don't exist.** Some sources claim Holm (1979) has DOI `10.2307/4615733`, but doi.org says
     "DOI Not Found". Never paste a DOI you have not resolved.
   - **Workshop and adjunct papers.** They are peer-reviewed lightly, if at all. Label them honestly.
     VIAssist is a *workshop* paper; CustomSight is a 3-page *UIST Adjunct* paper.
   - **Web pages and software.** Cite the official page with an access date (`lastaccessed`). Use the company or
     the project as the author. For llama.cpp, the license names "The ggml authors".
4. **Read enough of the paper to support your sentence about it.** The abstract is the minimum. For any claim that
   carries weight in your argument, read the relevant section. Example: Antol et al. define the VQA accuracy as
   `min(#humans/3, 1)` in the main text, and the "average over 10-choose-9 annotator subsets" is in footnote 2.
   So VQA v2 is not needed for the metric.
5. **If you cannot confirm something, say so.** Keep the entry and mark it `[VERIFY] <reason>`. Never fill the gap
   from memory.

## 3. How to read (and write) a related-work section
A related-work section is not a list of summaries. It **positions** your paper. It shows that you know the
field, credits the people whose ideas you build on, and makes clear what is new.

- **Organised by theme, not by paper.** Ours has six themes: VizWiz data, privacy, abstention, hallucination,
  photo guidance for blind users, and assistive apps. Each paragraph ends with how *our* work relates.
- **Each citation answers "so what?"** Example: "Huh et al. found VLMs hallucinate on unanswerable VizWiz questions
  and that abstention prompts over-abstain; we measure this across a model-size ladder and add guidance."
- **The gap claim is the most dangerous sentence in the paper.** "No prior work does X" is a falsifiable claim.
  Before writing it, search hard for X:
  - by keywords, at the relevant venues (CHI, ASSETS, UIST, CVPR, NeurIPS);
  - in papers that cite the key dataset;
  - on GitHub and arXiv for concurrent work.

  In this project the search found that VLM retake guidance on VizWiz already exists (Liu et al., NeurIPS 2024,
  "Right this way"). So we narrowed our claim to what is actually new: a *joint* evaluation of answer / abstain /
  guide, scored against crowd flaw labels across all six flaw types, along a model ladder with an on-device model
  and a cost-saving router.
- **Red flags when reading someone else's related work:**
  - only very old or very self-cited references;
  - "first to" claims without a search;
  - a closely related paper described vaguely, as if to hide the overlap;
  - preprints presented as established results.

## 4. Glossary
- **Peer review:** experts evaluate a paper before publication. Main-track conference papers (CHI, NeurIPS, CVPR)
  are fully reviewed. Workshop papers, extended abstracts (CHI EA) and adjunct demos (UIST Adjunct) are reviewed
  more lightly. arXiv preprints, blogs and GitHub repos are not reviewed.
- **Proceedings vs. journal:** conference proceedings (CHI, ASSETS) are the main venue in CS and HCI. Journals
  (TOCHI, TACCESS, IEEE TIP) have longer review cycles and allow longer papers.
- **BibTeX / `.bib`:** a plain-text database of references. LaTeX prints only the entries you `\cite`, so a
  verified optional entry in the `.bib` costs nothing. The ACM template's `ACM-Reference-Format` style uses
  fields such as `doi`, `articleno`, `numpages` and `lastaccessed`.
- **Crossref:** the DOI registration agency used by ACM, IEEE, Springer and ACL. Its metadata comes from the
  publisher.
- **Concurrent work:** a closely related paper that appears while you are working, too late for you to build on
  it. It is good practice to acknowledge it honestly instead of ignoring it.

## 5. Interview questions and answers

**Q1. What is the closest prior work to your project, and how is yours different?**
Two papers. Liu et al. (NeurIPS 2024, "Right this way") built a VizWiz benchmark where a VLM must say how to move
the camera (left/right/up/down) when the image is insufficient. They found zero-shot VLMs, including GPT-4o,
struggle on reframing cases. Ohata et al. (HONET 2022) trained a flaw classifier on VizWiz-QualityIssues that
tells users which flaw to fix before an image is captioned.

We differ in four ways:
- we evaluate answering, abstaining and guiding *together* on the same items;
- we score guidance against independent crowd flaw labels for all six flaw types, not just framing direction;
- we compare a same-family model-size ladder plus a 1.6B on-device model, with cost;
- we test whether a cheap linear-probe router improves the accuracy–abstention–cost trade-off.

**Q2. Why does the VizWiz dataset matter for HCI and not just for computer vision?**
It is one of the few VQA datasets that came from a real assistive use case. Blind people took the photos and asked
spoken questions about their own needs, through the VizWiz app (Bigham et al., UIST 2010). So the failure modes
are the real ones: blur, bad framing, fingers over the lens, and private documents (VizWiz-Priv). In the original
release, 28.63% of the visual questions were unanswerable (Gurari et al., CVPR 2018). The exact share in our split
is in `docs/dataset_card.md`. An assistant that answers anyway can mislead someone
about medication or money. That is a human-centred harm, not just a lower benchmark score.

**Q3. Your "hallucination rate" is not the same as POPE or CHAIR. Why define it differently?**
POPE and CHAIR measure *object* hallucination: mentioning objects that are not in the image. Our concern is
different. A confident answer to a question that humans judged unanswerable from that photo is the failure that
matters to a blind user. So we define hallucination as a non-abstaining answer on a gold-unanswerable item. We cite
POPE as the standard notion and state clearly that ours is task-specific. This follows the "abstain rather than
answer incorrectly" framing of Whitehead et al. (ECCV 2022).

**Q4. Isn't asking blind users to retake photos just shifting work onto them?**
Yes, that is a real critique. Garg et al. (CHI 2026) make it explicitly and argue for making models robust first.
But their survey participants also said that being told a photo is bad without being told how to fix it is not
enough. Our position: guidance is a fallback for when the model genuinely cannot answer. It replaces a
hallucinated answer or a bare "I can't tell", not a robust model. We also keep it short (1–2 actions), because
studies of real-time photo feedback (Hong et al., ASSETS 2022) found that too much feedback becomes tedious.

**Q5. How did you make sure your citations are correct?**
- **Sources:** every entry was checked against the publisher, proceedings or registry record: CVF, ACL Anthology,
  OpenReview, PMLR, NeurIPS, USENIX, or Crossref DOI records for ACM, IEEE and Springer.
- **Comments:** each `.bib` entry has a comment with the URL used.
- **Discrepancies:** that check found three. The VizWiz-LF venue year was wrong in our brief (COLM 2024, not
  2025). The CVF and IEEE page ranges disagree for CVF papers. One "DOI" that appears in secondary sources does
  not resolve.
- **Open items:** the one entry I could not confirm at the source (JSTOR blocks automated access) is marked
  `[VERIFY]` with the reason.
- **Novelty search:** I searched specifically for prior work that would weaken our novelty claim, found some, and
  narrowed the claim accordingly.

---

<!-- source: docs/learning/F_router.md -->

# Track F: the quality-flaw probe and the C4 router (Sprint 3)

What this track built:
- a frozen image encoder (SigLIP) that turns every photo into a vector;
- a linear probe that reads "is this photo unrecognizable / blurry / too dark / ..." from that vector;
- a router (condition C4) that either gives retake instructions immediately, without calling an expensive
  vision–language model (VLM), or uses the VLM's plain answer (C1).

This page explains each idea from scratch. Engineering details are in `docs/router.md`.

---

## 1. Image embeddings

An **embedding** is a list of numbers, here 768 of them, that summarises an image. A neural network
produces it, after being trained so that similar images get similar vectors. You can then do simple
arithmetic on images: compare them with a dot product, or feed them to a small classifier.

Analogy: a librarian who has seen millions of books can describe any new book in a few hundred words
("cookbook, Italian, photographs, old print"). You do not need to read the book yourself. You learn
from the librarian's summary.

In this project the vector comes from **SigLIP ViT-B/16**:
- "ViT-B/16" means a Vision Transformer, Base size, that cuts the 224×224 image into 16×16-pixel patches
  (14×14 = 196 patches);
- "SigLIP" is how it was trained: on image–text pairs from the web, with a *sigmoid* loss that scores every
  image–caption pair as match / no-match independently. CLIP instead uses a softmax over the whole batch.

We store two vectors per image:
- `pooled`: the model's own summary, produced by an attention-pooling head;
- `mean_tokens`: the average of the 196 patch vectors.

The second may keep more "low-level" information (blur, brightness) that the summary throws away. The probe
can try both.

## 2. Frozen encoders and transfer learning

**Frozen** means we never change the encoder's weights. We only *use* it. This is a form of **transfer
learning**: knowledge learned on one huge dataset is reused for a new, smaller task.

Why freeze?
- **Cheap.** Training a ViT needs GPUs. Running it once per image on a CPU is feasible (0.89 s/image here).
- **Little data needed.** Only the tiny probe on top is trained.
- **No overfitting of the big model** to our ~30k images.
- **Reproducible.** Anyone with the same checkpoint (pinned commit + sha256) gets the same vectors.

The cost is that the encoder was never taught "blur" or "finger on the lens" explicitly. We bet that its
general-purpose features already contain that information, and the probe tests the bet.

## 3. Preprocessing: what exactly does the encoder see?

A model expects inputs in the format it was trained with. For SigLIP this means (from its
`preprocessor_config.json`):
- resize to 224×224 (bicubic);
- divide by 255;
- subtract 0.5 and divide by 0.5, so pixel values lie in [-1, 1].

Two choices matter for *quality flaws*:
- **Squash vs crop.** CLIP-style processors resize the short side and then cut out the centre square.
  That throws away the edges, which is exactly where a finger (OBS) or a cut-off object (FRM) appears.
  SigLIP squashes the whole frame into the square instead, so nothing is lost.
- **EXIF orientation.** Phones often save the pixels sideways plus a tag saying "rotate me for display".
  We deliberately *ignore* the tag, the same policy as the images sent to the VLMs. Rotation is one of the
  flaws we study, and the crowd labels describe the stored (sideways) image.

We re-implemented the processor with Pillow and NumPy and checked it against the official one: the largest
difference was 0.00000012.

## 4. Linear probes

A **linear probe** is the simplest classifier you can put on top of an embedding: a weighted sum of the
768 numbers plus a bias, squashed into a probability with the logistic (sigmoid) function:

    P(flaw | image) = sigmoid(w · x + b)

It is called a *probe* because it asks: "is this information **linearly readable** from the frozen
features?" A high score means the encoder already "knows" about the flaw. We standardise each feature
first (mean 0, variance 1), so that one large-valued feature does not dominate.

**Regularisation (`C`).** Logistic regression adds a penalty on large weights. `C` is the *inverse*
strength:
- small C = strong penalty = simpler model;
- large C = weak penalty = more freedom to overfit.

We pick C per label with cross-validation (section 6).

## 5. Multi-label classification

A photo can be blurry **and** too dark **and** badly framed at the same time. That is **multi-label**: each
label is a separate yes/no question. This differs from *multi-class*, where exactly one answer is right.

We use the simplest correct approach, **binary relevance**: one independent logistic regression per label
(unrecognizable, BLR, FRM, OBS, DRK, BRT, ROT, and OTH as a report-only extra). The targets use the
dataset's own rule: a label is "present" if at least 2 of the 5 crowd workers chose it.

We did not train OTH ("other") for guidance. It is rare (0.8%), its reasons are free text, and "other" is
not an instruction a blind user can act on.

## 6. Cross-validation, out-of-fold predictions and held-out data

- **K-fold cross-validation (CV).** Split the training data into 5 parts. Train on 4 parts, score on the
  5th, and rotate. The average score estimates how a setting (here, C) performs on unseen data.
  *Stratified* folds keep the share of positives equal in every fold, which matters for rare labels.
- **Out-of-fold (OOF) predictions.** Every training image gets a prediction from a model that did *not* see
  it. We use these honest predictions to choose each label's decision threshold, and later to train the
  "learned gate".
- **Held-out split.** Before any of this, 20% of the training pool is set aside. The final per-label
  metrics are computed only on that part. CV is used for *choosing*; the held-out part is used for
  *reporting*.

## 7. Class imbalance and class weights

Only 3.6% of images have an obstruction (OBS). A model that always says "no obstruction" is 96% accurate
and completely useless. With `class_weight="balanced"`, each class gets weight `n / (2 · n_class)`, so the
few positives count as much in total as the many negatives. The model is then pushed to actually find them.

Side effect: the output probabilities are no longer the real frequencies. They are "balanced" scores.
That is fine here, because every decision threshold is chosen on held-out or OOF data, not assumed to be 0.5.

## 8. AUROC vs F1 (and average precision)

- **AUROC.** Take a random positive image and a random negative one. AUROC is the probability that the
  model gives the positive the higher score. 0.5 is chance; 1.0 is perfect. It does **not** depend on a
  threshold or on how rare the label is. That makes it good for comparing labels and encoders.
- **F1.** The harmonic mean of precision (of the photos flagged, how many really have the flaw?) and recall
  (of the photos with the flaw, how many were flagged?). It **does** depend on the threshold and on
  prevalence. It describes the yes/no decisions the router will actually make.
- **Average precision (AP).** The area under the precision–recall curve. It is more informative than AUROC
  when positives are very rare, because AUROC can look good even when most flagged items are false alarms.

We report all three per label, plus F1 at 0.5 for reference.

## 9. Why dev ≠ eval, and leakage

Any number you *tune* on a dataset becomes optimistic on that dataset. So the project keeps:
- **the training pool** (~29k QualityIssues images) for the probe;
- **dev** (300 items) for choosing τ and the gate;
- **eval** (1,500 items), touched once at the end.

**Leakage** means information from the test data sneaking into training, which makes results look better
than they are. Here, the eval and dev photos must never be in the probe's training data. Three independent
checks enforce this:
- the pool excludes them;
- the training store refuses to write them;
- training refuses to read them.

## 10. Threshold tuning under a constraint (τ)

The router has one knob, τ: route to guidance if P(unrecognizable) ≥ τ.
- Lower τ: more photos get retake instructions. That catches more unanswerable questions (better abstention
  recall) but also blocks some answerable ones (lower accuracy).
- Higher τ: closer to plain C1.

The plan turns this trade-off into a **constrained optimisation**: choose the τ with the best abstention F1
*among those* whose accuracy on answerable items is at most 2 points below C1's.

We try every distinct value as a candidate (midpoints between sorted scores), plus "+∞", which never
routes and equals C1. The +∞ candidate guarantees a valid answer. If +∞ wins, the honest conclusion is "for
this model the router does not help at this budget".

Because dev is small, we also **bootstrap**: resample dev with replacement 200 times, re-tune τ each time,
and report how much τ moves.

## 11. Routing, cascades and cost

A **cascade** sends every request to a cheap model first and escalates only the hard or ambiguous ones to an
expensive model. Our router is a two-stage cascade:
- a cheap local check (an encoder pass plus a dot product) answers "this photo is unusable; here is how to
  retake it";
- everything else goes to the VLM.

Benefits:
- **Cost.** Routed items make no API call. Savings = (share of routed items) × (cost per call).
- **Latency.** The template answer is immediate, apart from the probe time.
- **Privacy.** For routed items, the photo never leaves the device.

The risk is routing an answerable question by mistake. That is exactly what the 2-point accuracy constraint
limits. Because C4 reuses cached C1 answers, we can evaluate it **offline** at no extra cost: the same C1
answer would have been produced if the router had sent the item to the VLM.

## 12. Engineering for a shared laptop: resumable, sharded jobs

Embedding 30k images on a CPU takes hours, and the machine is shared. So the job:
- checks free RAM before loading the model and stops itself if RAM runs low;
- uses at most 2 threads;
- writes results in **shards** of 256 images with an *atomic* write (write a temp file, then rename), so a
  crash never leaves half a file;
- resumes by skipping image names that are already stored.

The rule "time 100 images first" turned a guess into a number: 0.89 s/image, so about 7.7 h for everything
or 2.9 h for a 10k stratified subsample.

---

## Interview questions and answers

**Q1. Why use a frozen encoder plus a linear probe instead of fine-tuning a CNN on VizWiz-QualityIssues?**
A frozen encoder with a linear probe needs only one forward pass per image and a few minutes of
logistic-regression training on a CPU. It cannot overfit the big network to ~30k images, and it is fully
reproducible from a pinned checkpoint. The probe also answers a scientific question: is image quality
linearly readable from general-purpose features? Fine-tuning would probably score higher, but it needs a GPU,
more tuning and more data care. For a router whose job is cheap triage, the probe is the right first step.
Fine-tuning would be an ablation.

**Q2. Your obstruction label is present in only 3.6% of images. How do you train and evaluate it?**
Training: class-balanced weights (`n / (2·n_c)`), so positives are not drowned out. Stratified CV folds
guarantee positives in every fold. Evaluation: AUROC, which is threshold- and prevalence-free, plus average
precision and F1, which show how useful the yes/no decisions are when positives are rare. The decision
threshold is chosen on out-of-fold predictions, never at a default 0.5, because class weighting shifts the
probabilities.

**Q3. What is the difference between AUROC and F1, and which do you use for what?**
AUROC measures ranking quality: the chance that a random positive scores above a random negative. It needs no
threshold and is insensitive to prevalence, so it is good for comparing labels or encoders. F1 measures the
quality of the actual decisions at one threshold and depends on prevalence. I select C by CV AUROC, choose
thresholds by OOF F1, and report both, plus average precision for the rare labels.

**Q4. How did you choose τ, and why not on the eval set?**
On dev, per model: maximise abstention F1 subject to answerable accuracy not dropping more than 2 points
below C1. The candidates are midpoints between sorted dev scores, plus +∞ (never route), so a valid solution
always exists. Tuning on eval would make the eval number optimistic, because τ would be fitted to the same
noise we then measure. With only 300 dev items I also bootstrap the tuning to show how stable τ is.

**Q5. How do you know the router's cost savings are real if you never ran C4 against the API?**
C4 is deterministic given two things: the probe's score and the model's C1 answer. For items routed to
"answer", the VLM call would be exactly the C1 call we already cached, with the same prompt, image, model and
effort. For items routed to guidance, no call is made. So cost(C4) is the sum of the cached C1 costs of the
answer-routed items, and savings are the cached costs of the routed ones. The probe's own cost is local CPU
time, which we measured and report separately (latency, not dollars).

---

<!-- source: docs/learning/G_analysis.md -->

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

---

<!-- source: docs/learning/H_paper.md -->

# Track H — Writing the paper: concepts explained (beginner-friendly)

This track turned the results into a 6-page ACM paper (`paper/main.pdf`), a README and an interview cheat sheet.
The notes below explain how the paper is built, how to present results honestly, and the LaTeX tooling.

## 1. How a short empirical paper is structured (and why)

| Section | Job | What goes wrong if you skip it |
|---|---|---|
| **Abstract** | Problem, what you did, main numbers, the one takeaway. ~150–200 words. | Readers decide in 30 seconds whether to read on. |
| **Introduction** | Why the problem matters (here: blind users cannot check their photos), what is missing in prior work, research questions, 2–4 contributions. | Without a clear gap, the paper reads as "we ran some models". |
| **Related work** | Group prior work by *idea*, not paper by paper, and end each group with how you differ. | Reviewers assume you do not know the field or are over-claiming. |
| **Method** | Enough detail to reproduce: data and splits, conditions, models and settings, metrics, statistics. | Results cannot be interpreted or trusted. |
| **Results** | One subsection per research question; each claim backed by a number with an interval. | Claims without evidence. |
| **Discussion** | What the results *mean* for the people who build or use the system (design implications), and their limits. | Results without meaning. |
| **Limitations & ethics** | What you did *not* show, risks to participants and data. | Reviewers find the limitations for you, less kindly. |
| **Future work** | The most important next study (here: with blind users). | — |

Our paper follows exactly this order. Its research questions (RQ1–RQ5) are each answered in their own Results
subsection, and the pending parts (C4 router, on-device model) have their own clearly labelled subsection.

**Contributions should be checkable.** "We are the first to X" is easy to refute. "We contribute a joint evaluation of
A, B and C on the same items, scored against independent labels" is a statement a reviewer can verify. In this project
the literature track (`docs/related_work_notes.md`) found that retake guidance by VLMs and flaw classifiers that request
retakes already exist, so the paper explicitly says we are *not* first at either and names the closest work
(Liu et al. 2024, VIAssist, PINF, VizWiz-LF, and a concurrent non-peer-reviewed course project, labelled as such).

## 2. Presenting results honestly

### Confidence intervals, not just point estimates
A hallucination rate of 50.9% on 481 unanswerable items is an estimate; with another sample of photos it would differ.
A **95% bootstrap confidence interval** (resample the items with replacement 1,000 times, recompute, take the 2.5th and
97.5th percentiles) shows how much. Two rules of thumb:
- If two intervals do not overlap, the difference is very likely real. If they overlap, you need a **paired** test,
  because overlapping intervals can still hide a significant paired difference (the same items are scored by both
  systems, which removes item-to-item noise).
- Write the interval next to the number in the text or table (`50.9% [46.7, 55.1]`), so readers see the uncertainty.

### Paired tests and multiple testing
**McNemar's test** compares two systems on the *same* items using only the items where they disagree (A right / B
wrong vs. A wrong / B right). We ran 42 such tests (3 prompt pairs × 4 models × 2 outcomes, plus adjacent model tiers).
At a 5% level, about 2 of 42 tests would look "significant" by pure chance. The **Holm correction** fixes that: sort
the p-values, compare the smallest with 0.05/42, the next with 0.05/41, and so on, stopping at the first failure. It
controls the chance of *any* false positive across the family. Report the corrected p-values and say how big the family
was.

### Do not over-claim
- **Non-significant is not "no effect".** Our effort ablation found no detectable change in hallucination, but the
  interval is wide (64 unanswerable items) and the "high" setting produced few reasoning tokens. The honest sentence is
  "did not measurably change", plus the reason we cannot conclude more.
- **Say which metric drives a conclusion.** Under exact-match accuracy the smallest model wins; under a lenient metric
  the largest does. Reporting only one would mislead.
- **Interpretations are labelled as such.** "Illegible text may be easier to notice than missing content; we have not
  tested this" is a hypothesis, not a finding.
- **Pending is pending.** Missing results are shown as red `[pending]` markers, never as guesses.

### No hand-typed numbers
Every number in the paper comes from `paper/generated/numbers.tex`, written by `scripts/paper_numbers.py` from the
result tables. This prevents copy errors and makes updates automatic. The script also checks every qualitative claim in
the text ("C3 hallucinates less than C2 for every model") and prints a red warning box on page 1 if one stops being true.

## 3. LaTeX and the ACM `acmart` class, in brief

- **LaTeX** is a typesetting language: you write plain text with commands (`\section{...}`, `\cite{key}`), and a
  TeX engine turns it into a PDF. **BibTeX** reads `references.bib` and formats only the entries you cite.
- **`acmart`** is the official ACM class. `\documentclass[sigconf]{acmart}` gives the two-column conference format
  used by CHI and most ACM venues. Useful options: `review` (line numbers for reviewers), `anonymous` (hides authors),
  `screen` (colored links), `nonacm` (drops the ACM copyright block for preprints, which we use).
  Required metadata: `\title`, `\author` + `\affiliation{\institution{}\country{}}`, `\email`, an abstract *before*
  `\maketitle`, CCS concepts (`\ccsdesc`), `\keywords`. The bibliography style is `ACM-Reference-Format`.
- **Accessibility:** `acmart` asks for a `\Description{...}` (alt text) for every figure. For a paper about blind
  users this is not optional: screen-reader users must be able to read our figures too.
- **Tectonic** is a self-contained TeX engine (XeTeX-based) that downloads only the packages a document needs and
  reruns BibTeX and LaTeX automatically until references are stable. We use the official 0.17.0 Windows build:
  `cd paper && tectonic --keep-logs --keep-intermediates main.tex` (or `paper/build.ps1`).
- **Macros:** `\newcommand{\HalluCOneHaiku}{66.9}` defines a command that prints `66.9`. LaTeX command names may only
  contain letters, which is why the generator writes `COne` instead of `C1`.
- **Floats:** figures and tables "float" to the top of a column or page (`[t]`); `figure*`/`table*` span both columns.
- **Common warnings:** "Citation undefined" (a key not in the .bib; must be zero), "Overfull \hbox" (a line sticks out
  of the margin; fix by rewording or allowing breaks). We build with zero of both.

## 4. Interview questions and answers

1. **Q: How did you make sure your paper does not claim more novelty than it has?**
   A: A separate literature pass listed what already exists (VLM retake guidance, flaw classifiers that trigger retakes,
   abstention prompting on VizWiz). The introduction names that work and states our contribution as a joint evaluation
   with crowd-label scoring and a cost-aware model ladder, not as "first to generate guidance".
2. **Q: Why bootstrap confidence intervals instead of a formula?**
   A: Several of our metrics (F1, the assistance score, accuracy averaged over annotator subsets) have no simple
   standard-error formula. The bootstrap only needs the ability to recompute the metric on resampled items, and with
   the same resamples it also gives intervals for paired differences.
3. **Q: What is the multiple-comparisons problem and how did you handle it?**
   A: Running many tests inflates the chance of a false positive (42 tests at 5% → about 2 expected by chance). We used
   Holm's step-down correction over the whole family and report corrected p-values; the effort ablation is a separate,
   pre-specified family of 2 tests.
4. **Q: A reviewer says your accuracy numbers are low compared with VizWiz leaderboards. What do you answer?**
   A: The official metric is exact match designed for classifier-style models; generative models give correct but
   wordier answers. We report a lenient secondary metric (which reverses the model ranking) and show that many
   "answerable" items are contested by the crowd. Our headline accuracy is also computed on answerable items only,
   with abstentions counted as wrong, so it is not directly comparable to an all-items leaderboard score.
5. **Q: How does the paper stay correct when new results (router, on-device model) arrive?**
   A: All numbers are LaTeX macros generated from the result tables; missing cells print as red `[pending]` markers.
   Re-running `make_results.py`, `paper_numbers.py` and Tectonic fills them in, and automated claim checks flag any
   sentence whose qualitative statement no longer holds. Only the interpretation of the new results has to be written.
