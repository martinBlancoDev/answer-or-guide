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
