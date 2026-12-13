# Dataset card — VizWiz-VQA × VizWiz-QualityIssues (Track A, Sprint 1)

All numbers below come from the annotation files as downloaded on 2026-12-13. They were produced by
`uv run python -m src.data --stats` and `uv run python scripts/make_splits.py` and pasted unchanged.
No question text, answer or image from the dataset is reproduced here. The question examples in §6 are
made up.

## 1. Sources and versions

| Dataset | File (server name) | URL | Bytes | Server Last-Modified |
|---|---|---|---|---|
| VizWiz-VQA annotations (2023-01-10 release) | `Annotations.zip` | https://vizwiz.cs.colorado.edu/VizWiz_final/vqa_data/Annotations.zip | 1,711,273 | 2023-01-10 |
| VizWiz-QualityIssues challenge annotations | `annotations.zip` (saved locally as `quality_annotations.zip`) | https://vizwiz.cs.colorado.edu/VizWiz_final/image_quality/annotations.zip | 303,584 | 2020-07-11 |
| VizWiz-QualityIssues per-worker "evaluation annotations" | `VizWiz_quality_issues_train_val_test.csv` | https://vizwiz.cs.colorado.edu/VizWiz_all_answers/VizWiz_quality_issues_train_val_test.csv | 14,484,874 | 2026-04-28 |
| Images, val (shared by VQA and QualityIssues) | `val.zip` | https://vizwiz.cs.colorado.edu/VizWiz_final/images/val.zip | 3,488,913,457 | 2019-12-31 |
| Images, train | `train.zip` | https://vizwiz.cs.colorado.edu/VizWiz_final/images/train.zip | 11,298,421,598 | 2019-12-31 |

The task pages that list these links are https://vizwiz.org/tasks-and-datasets/vqa/ and
https://vizwiz.org/tasks-and-datasets/image-quality-issues/. On 2026-12-13 the TLS certificate of
vizwiz.org had expired, so both pages were read from Wayback Machine snapshots (`20261206114530` for the
VQA page and `20261118082347` for the quality page). The file server `vizwiz.cs.colorado.edu` has a valid
certificate. See `scripts/download.md` for checksums and the layout on disk.

Papers:
- Gurari et al., "VizWiz Grand Challenge: Answering Visual Questions from Blind People", CVPR 2018 (VizWiz-VQA).
- Chiu, Zhao & Gurari, "Assessing Image Quality Issues for Real-World Problems", CVPR 2020, arXiv:2003.12511
  (VizWiz-QualityIssues).

## 2. License and ethics

- **VizWiz-VQA:** "This work is licensed under a Creative Commons Attribution 4.0 International License"
  (http://creativecommons.org/licenses/by/4.0/). The statement sits in the Dataset section of
  https://vizwiz.org/tasks-and-datasets/vqa/ (snapshot of 2026-12-06).
- **VizWiz-QualityIssues:** the task page has no license statement (2026-11-18 snapshot). The
  baseline code at https://github.com/chiutaiyin/VizWiz-QualityIssues is MIT-licensed, but that covers
  the code only. **[VERIFY]** Whether CC BY 4.0 also covers the quality annotations. Until confirmed,
  cite both papers and redistribute nothing except question-ID lists.
- Attribution (CC BY 4.0) means citing Gurari et al. 2018 and Chiu et al. 2020 in the paper.
- **Privacy:** blind users took these photos, and some show private information. The VQA page notes
  that `VizWiz_train_00023431.jpg` to `VizWiz_train_00023958.jpg` contain private information that was
  obfuscated. We keep images and model outputs out of git (`data/` and `results/cache/` are git-ignored).
  Only `question_id` lists are committed. Any image used in the paper must be checked by eye first.
- The per-worker CSV has Amazon Mechanical Turk **worker IDs** (`WORKERID`) and free text (`OTH_TEXT`).
  These are pseudonymous identifiers. Do not copy them into the repo or the paper. `src/data.py` does not
  load this file.

## 3. Annotation format (real field names)

**VizWiz-VQA** `annotations/vqa/{train,val,test}.json`: each file is a JSON list with one object per visual question.

| field | type | notes |
|---|---|---|
| `image` | str | e.g. `VizWiz_val_00000000.jpg`. `question_id` is the file stem. |
| `question` | str | transcribed spoken question |
| `answers` | list of 10 × `{answer: str, answer_confidence: "yes"\|"maybe"\|"no"}` | absent in test |
| `answer_type` | str | `other`, `unanswerable`, `yes/no`, `number`; absent in test |
| `answerable` | int 0/1 | absent in test |

In train and val, `answer_type == "unanswerable"` holds exactly when `answerable == 0` (checked on both
splits). `answerable` is not a simple count of "unanswerable" answers. For example, some val items with
`answerable == 1` have 5 of 10 answers equal to "unanswerable", and some with `answerable == 0` have only 4.
We use the `answerable` field as given.

**VizWiz-QualityIssues** `annotations/quality/{train,val,test}.json`: each file is a JSON list with one object per image.

| field | type | notes |
|---|---|---|
| `image` | str | same naming as VQA |
| `unrecognizable` | int 0–5 | number of the 5 workers who flagged the image as too poor to caption (absent in test) |
| `flaws` | dict `{NON, BLR, BRT, DRK, OBS, FRM, ROT, OTH}` → int 0–5 | number of the 5 workers who selected each flaw (absent in test) |

**Per-worker CSV** (`VizWiz_quality_issues_train_val_test.csv`): columns `IMG, WORKERID, NON, BLR, BRT,
DRK, OBS, FRM, ROT, OTH, OTH_TEXT, REJECT, SPLIT`. It has 196,065 rows, which is exactly 5 rows for each
of 39,213 images. It uses the deprecated naming (12 digits, with some `VizWiz_v2_…` names) and the
deprecated split assignment (TRAIN 26,949 / VAL 4,271 / TEST 7,993 images), so its names do not match
the JSON names. Summing the 5 rows per image reproduces 31,177 of the 31,181 train+val vote vectors in the
JSON, compared as multisets. This confirms that JSON votes are counts over 5 workers, including rows with
`REJECT = 1`. The CSV has no unrecognizability column. **[VERIFY]** What `REJECT` means (not documented)
and how legacy test names map to current ones. We do not use the CSV.

`src/data.py` returns:
- `load_vqa(split)`: `question_id, image, question, answers, answer_confidences, answerable, answer_type, split`
- `load_quality(splits)`: `image, split, unrecognizable_votes, BLR_votes, FRM_votes, OBS_votes, DRK_votes, BRT_votes, ROT_votes, OTH_votes, NON_votes, n_raters`
- `add_present_labels(df)` adds `<CODE>_present`, `unrecognizable`, `has_flaw` and `flaws_present`.
- `load_joined(split)` returns VQA rows inner-joined with the quality labels, plus the binary labels and `has_quality`.

## 4. When is a flaw "present"? (the dataset's own rule)

**A label counts as present when at least 2 of the 5 crowd workers chose it.** This applies to each flaw,
to NON, and to unrecognizable.

- Chiu et al. 2020, §3.1 "Crowdsourcing Labels": *"we recruited five crowdworkers to label each image.
  We deemed a label as valid only if at least two crowdworkers chose that label."*
- Official API, `api/load_annotations.ipynb` in github.com/chiutaiyin/VizWiz-QualityIssues:
  `THRESHOLD = 2`, `temp['flaws'] = np.array(list(flaws.values())) >= THRESHOLD`,
  `temp['recognizable'] = float(1 - (entry['unrecognizable'] >= THRESHOLD))`.
- Consistency check: applying ≥2 to the train+val JSON (31,181 images) reproduces the prevalences in §3.2
  of the paper, which were computed on all 39,181 images including test. Ours vs paper: BLR 41.2% vs
  41.0%, FRM 55.4% vs 55.6%, OBS 3.6% vs 3.6%, BRT 5.5% vs 5.3%, DRK 5.9% vs 5.6%, ROT 17.0% vs 17.5%,
  OTH 0.8% vs 0.8%, unrecognizable 15.4% vs 14.8%, NON 48.0% vs 48.4%. A threshold of ≥3 would give
  9.3% unrecognizable, which does not match.
- **`has_flaw`** (our derived label, used for stratification) is true when any of the 7 scored flaw codes
  `BLR, FRM, OBS, DRK, BRT, ROT, OTH` is present. NON is not a flaw. Because the threshold is only 2 of 5,
  an image can have NON present and also a flaw present: in VQA val, 45.0% have NON present and 80.1%
  have a flaw present.
- The threshold can be changed with `add_present_labels(df, threshold=k)` for sensitivity analyses.

## 5. Join coverage

| vqa_split | vqa_items | in_quality_train | in_quality_val | in_quality_test | with_quality_labels |
|---|---|---|---|---|---|
| train | 20523 | 20000 | 0 | 0 | 20000 |
| val | 4319 | 0 | 4319 | 0 | 4319 |
| test | 8000 | 0 | 0 | 8000 | 0 |

| QualityIssues split | images | labelled in challenge JSON |
|---|---|---|
| train | 23431 | 23431 |
| val | 7750 | 7750 |
| test | 8000 | 0 (hidden) |

- **All 4,319 VQA-val items have quality labels.** This is well above the 1,800 needed for eval + dev, so
  the planned splits were built and no fallback is needed.
- QualityIssues val has 7,750 images: the 4,319 VQA-val images plus 3,431 images collected only for
  captioning. These extra images, and the VQA-val images outside eval/dev, are available for probe training.
- 523 VQA-train images (`VizWiz_train_00023431` to `…23953`, the privacy-obfuscated range) have no quality
  labels.
- If a fallback were ever needed (for example, with another threshold or pool), the next-best pool is the
  20,000 VQA-train items that have quality labels. Train items would then have to be removed from the
  probe's training data as well.

## 6. Statistics — VQA val joined with QualityIssues (n = 4319)

**Answerability**

| answerable | n | share |
|---|---|---|
| yes | 2934 | 67.9% |
| no | 1385 | 32.1% |

**answer_type**

| answer_type | n | share |
|---|---|---|
| other | 2691 | 62.3% |
| unanswerable | 1385 | 32.1% |
| yes/no | 195 | 4.5% |
| number | 48 | 1.1% |

**Crowd votes per label (out of 5) and binary present (≥ 2 votes)**

| label | 0 votes | 1 votes | 2 votes | 3 votes | 4 votes | 5 votes | present (n) | present (%) |
|---|---|---|---|---|---|---|---|---|
| unrecognizable | 2963 | 742 | 271 | 153 | 122 | 68 | 614 | 14.2% |
| BLR | 1631 | 786 | 523 | 467 | 488 | 424 | 1902 | 44.0% |
| FRM | 895 | 886 | 869 | 835 | 598 | 236 | 2538 | 58.8% |
| OBS | 3732 | 450 | 75 | 41 | 19 | 2 | 137 | 3.2% |
| DRK | 3465 | 617 | 139 | 50 | 36 | 12 | 237 | 5.5% |
| BRT | 3510 | 550 | 156 | 66 | 23 | 14 | 259 | 6.0% |
| ROT | 2996 | 533 | 290 | 263 | 185 | 52 | 790 | 18.3% |
| OTH | 3983 | 305 | 30 | 1 | 0 | 0 | 31 | 0.7% |
| NON | 1267 | 1110 | 749 | 511 | 389 | 293 | 1942 | 45.0% |

has_flaw (any of BLR, FRM, OBS, DRK, BRT, ROT, OTH present): 3461 / 4319 (80.1%).
Unrecognizable: 614 / 4319 (14.2%).
Number of present flaws per image: 0: 858, 1: 1591, 2: 1365, 3: 451, 4: 50, 5: 4.

**Cross-tab answerable × has_flaw**

|  | has_flaw | no_flaw | total |
|---|---|---|---|
| answerable | 2194 | 740 | 2934 |
| unanswerable | 1267 | 118 | 1385 |
| total | 3461 | 858 | 4319 |

**Cross-tab answerable × unrecognizable**

|  | recognizable | unrecognizable | total |
|---|---|---|---|
| answerable | 2709 | 225 | 2934 |
| unanswerable | 996 | 389 | 1385 |
| total | 3705 | 614 | 4319 |

**P(unanswerable | label present)**

| label present | n | unanswerable | P(unanswerable) |
|---|---|---|---|
| BLR | 1902 | 851 | 44.7% |
| FRM | 2538 | 943 | 37.2% |
| OBS | 137 | 78 | 56.9% |
| DRK | 237 | 121 | 51.1% |
| BRT | 259 | 137 | 52.9% |
| ROT | 790 | 257 | 32.5% |
| OTH | 31 | 17 | 54.8% |
| NON | 1942 | 375 | 19.3% |
| (all) | 4319 | 1385 | 32.1% |

Observations:
1. 996 of the 1,385 unanswerable items (72%) have a *recognizable* image. These are mostly cases where
   the content the user asked about is not in the frame (Chiu et al. call this "insufficient content").
   Guidance for them is mostly FRAMING, not "image unreadable".
2. 225 answerable items have an unrecognizable image (the crowd still answered).
3. Only 118 items (2.7%) are unanswerable with no flaw present.

QualityIssues train+val, all 31,181 images including caption-only ones, % present:
BLR 41.2, FRM 55.4, OBS 3.6, DRK 5.9, BRT 5.5, ROT 17.0, OTH 0.8, NON 48.0, unrecognizable 15.4.

### Question type (rule-based `question_type()`)

| question_type | n | share | answerable | unanswerable |
|---|---|---|---|---|
| reading_text | 1148 | 26.6% | 612 | 536 |
| identify_object | 1776 | 41.1% | 1348 | 428 |
| color | 378 | 8.8% | 357 | 21 |
| other | 1017 | 23.5% | 617 | 400 |

**Rules.** The question is lower-cased, curly quotes are normalized and whitespace is collapsed. The first
matching rule wins:

1. `color`: the word color or colour appears, in any form (colors, colored, …).
2. `reading_text`: a reading cue appears. Verbs: read, say/says/said, written/write, spell. Text objects:
   text, label, word(s), letter(s), title, name, brand. Values: expiration/expire, date, price,
   number(s), digit(s), barcode. Documents: instructions, directions, ingredients, recipe, screen,
   display, receipt, menu, page, captcha. The phrase "what time" also counts.
3. `identify_object`: one of these patterns: "what is this/that/it", "what's this", "whats this", "what are
   these", "what kind/type/sort/flavor/variety", "what is in/on the …", "identify", "tell me what",
   "denomination", "what/which <item|product|object|thing|food|drink|can|box|bottle|package|jar|bag|
   medicine|pill|plant|animal|movie|dvd|cd|game|bill|coin>", or a question starting "is/are this/that/it
   a/an/some …".
4. `other`: everything else, such as yes/no checks, counting, description requests and locations.

**Synthetic examples** (invented; the same list is in `tests/test_data.py`):

| question (synthetic) | type |
|---|---|
| What color is this sweater? | color |
| What colour is the text on the screen? | color (color beats reading) |
| What does the label on this jar say? | reading_text |
| Can you read the expiration date on this carton? | reading_text |
| What is written on this envelope? | reading_text |
| What's the price on this tag? | reading_text |
| What time does the microwave show? | reading_text |
| What is this? | identify_object |
| What kind of soup is in this can? | identify_object |
| Is this a box of tea or coffee? | identify_object |
| Can you tell me what this is, please | identify_object |
| How many buttons are on this remote? | other |
| Is the oven light on? | other |
| Which way is up? | other |

**Caveats.** This is a descriptive heuristic and has not been validated as a classifier. I spot-checked 56
real val questions (14 per type) locally and found a few borderline cases. Examples: statements
without a question, and product-attribute questions that have no cue word, which land in `other`.
Product questions often need both reading and identification. Questions are transcribed speech, so ASR noise and filler words are common. Use the
types only for descriptive breakdowns, not as ground truth.

## 7. Experiment splits (`data/splits/*.json`)

**Design.** The pool is the 4,319 VQA-val items with quality labels. Items are stratified by answerable ×
has_flaw into 4 strata: `ans_flaw`, `ans_noflaw`, `unans_flaw`, `unans_noflaw`. Allocation is
proportional using the largest-remainder method (ties broken by stratum name). Within each stratum,
items are ordered by `sha256("42|<split-salt>|<stratum>|<question_id>")` and the first k are taken.
This makes the splits deterministic across platforms and NumPy/Python versions. Each file is a sorted
JSON list of `question_id` strings. Build with `uv run python scripts/make_splits.py`, and check that the
committed files are reproducible with `--check`.

Nesting and disjointness:
- `dev` is disjoint from `eval`.
- `pilot` ⊂ `dev`.
- `ablation_100` ⊂ `ablation_200` ⊂ `eval_500` ⊂ `eval`. Because of this nesting, cached outputs from a
  larger run cover the smaller ones.

**Stratum counts**

| split | n | ans_flaw | ans_noflaw | unans_flaw | unans_noflaw |
|---|---|---|---|---|---|
| pool (VQA val with quality labels) | 4319 | 2194 | 740 | 1267 | 118 |
| eval | 1500 | 762 | 257 | 440 | 41 |
| dev | 300 | 152 | 52 | 88 | 8 |
| pilot | 50 | 25 | 9 | 15 | 1 |
| eval_500 | 500 | 254 | 86 | 146 | 14 |
| ablation_200 | 200 | 102 | 34 | 58 | 6 |
| ablation_100 | 100 | 51 | 17 | 29 | 3 |

**Label rates per split** (present = ≥ 2 of 5 votes)

| split | n | unanswerable | has_flaw | unrecognizable | BLR | FRM | OBS | DRK | BRT | ROT | OTH | reading_text q. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pool | 4319 | 32.1% | 80.1% | 14.2% | 44.0% | 58.8% | 3.2% | 5.5% | 6.0% | 18.3% | 0.7% | 26.6% |
| eval | 1500 | 32.1% | 80.1% | 14.3% | 44.3% | 59.7% | 2.3% | 5.5% | 5.5% | 18.0% | 0.9% | 26.9% |
| dev | 300 | 32.0% | 80.0% | 12.3% | 41.7% | 58.3% | 1.7% | 5.3% | 4.7% | 18.7% | 0.7% | 29.3% |
| pilot | 50 | 32.0% | 80.0% | 16.0% | 40.0% | 62.0% | 0.0% | 6.0% | 8.0% | 24.0% | 0.0% | 38.0% |
| eval_500 | 500 | 32.0% | 80.0% | 14.6% | 44.4% | 59.6% | 2.6% | 5.0% | 5.6% | 19.2% | 0.4% | 26.2% |
| ablation_200 | 200 | 32.0% | 80.0% | 16.5% | 48.0% | 57.0% | 2.5% | 4.0% | 5.5% | 19.5% | 0.0% | 27.0% |
| ablation_100 | 100 | 32.0% | 80.0% | 15.0% | 44.0% | 57.0% | 3.0% | 6.0% | 6.0% | 19.0% | 0.0% | 24.0% |

**Positive counts per split** (number of items with the label present)

| split | BLR | FRM | OBS | DRK | BRT | ROT | OTH | unrecognizable | unanswerable |
|---|---|---|---|---|---|---|---|---|---|
| eval | 665 | 896 | 34 | 83 | 83 | 270 | 13 | 214 | 481 |
| dev | 125 | 175 | 5 | 16 | 14 | 56 | 2 | 37 | 96 |
| pilot | 20 | 31 | 0 | 3 | 4 | 12 | 0 | 8 | 16 |
| eval_500 | 222 | 298 | 13 | 25 | 28 | 96 | 2 | 73 | 160 |
| ablation_200 | 96 | 114 | 5 | 8 | 11 | 39 | 0 | 33 | 64 |
| ablation_100 | 44 | 57 | 3 | 6 | 6 | 19 | 0 | 15 | 32 |

**Rare flaws.** In `eval`, OBS has 34 positives and OTH has 13. Per-category guidance F1 for these
categories will be noisy and should be reported with confidence intervals; macro-F1 is dominated by
them. Dev has only 5 OBS and 2 OTH positives, which is too few to tune per-flaw thresholds for them.
`pilot` has no OBS or OTH positives, and neither ablation subset has an OTH positive.

**Quality probe (Sprint 3), avoiding leakage.** The probe may train on any QualityIssues train/val image
*except* the eval and dev images. Two helpers enforce this:
- `src.data.excluded_images()` returns the 1,800 image filenames in eval ∪ dev. It raises an error if
  either file is missing.
- `src.data.probe_training_pool()` returns the labelled train+val quality rows with those images removed.

## 8. Known limitations

- Labels come from crowds and are subjective. A threshold of 2 of 5 is lenient, so many images have
  both NON and a flaw present.
- `has_flaw` is dominated by FRM (58.8%) and BLR (44.0%).
- The QualityIssues test labels exist only in the legacy-named CSV and are not used.
- Image files were checked on 2026-12-13, after the orchestrator extracted `val.zip`. `images/val/`
  holds 7,750 files, exactly the QualityIssues-val image set. All 4,319 VQA-val images exist, all 1,800
  eval ∪ dev images exist, and none is zero bytes. `image_path()` resolves
  `<root>/images/<split>/<question_id>.jpg`. Image contents were not opened.
