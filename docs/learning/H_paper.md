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
