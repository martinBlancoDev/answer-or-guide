# Answer or Guide?

**Evaluating vision–language assistants on photos taken by blind people, and teaching them to explain how to retake the photo.**

Paper: [`paper/main.pdf`](paper/main.pdf) (ACM `sigconf`, built with Tectonic) · Author: Martín Blanco ([VERIFY: affiliation])

> **Status.** All four Claude models under C1–C4 (C4 = the quality-flaw router, RQ4) and the reasoning-effort ablation (RQ5)
> are complete. The on-device model LFM2.5-VL-1.6B is **pending**; the paper shows red `[pending]` markers in its
> place and fills them in automatically when the results exist (see [Pending parts](#pending-parts)).

Photos taken by blind people are often blurred, badly framed, too dark or too bright, or covered by a finger, and many
of the questions asked about them cannot be answered. Should an assistant **answer**, **abstain**, or **guide** the
user to retake the photo? We compare the three behaviours on the same real VizWiz questions, score the retake advice
against crowd-labelled image-quality flaws, and compare a size ladder of one model family by accuracy, hallucination
and cost.

## TL;DR

The numbers below are written by `scripts/paper_numbers.py` from `results/tables/` (do not edit them by hand).

<!-- BEGIN AUTO: tldr -->
- **Data.** 1,500 VizWiz-VQA validation questions asked by blind people (481 unanswerable according to the crowd), each with VizWiz-QualityIssues flaw labels.
- **RQ1: a plain prompt hallucinates.** Asked to just answer (C1), the four Claude models still answered 47.6–66.9% of the unanswerable questions (Haiku 5.5 66.9%; Sonnet 5.5 66.1%; Opus 5.5 50.9%; Fable 5.2 47.6%). Hallucination falls with model size, mostly in one step between Sonnet 5.5 and Opus 5.5. Under the official exact-match VizWiz accuracy the smallest model is the most accurate (47.1% vs 39.9% for Fable 5.2), but a lenient containment metric reverses the order (58.7% vs 65.1%): larger models more often give correct answers that are not verbatim crowd answers.
- **RQ2: asking to abstain or to guide helps.** The Guide prompt (C3) cuts hallucination to 16.0–29.1% and raises abstention F1 to 74.5–78.0%. Answerable accuracy drops significantly (McNemar, Holm-corrected) for Sonnet 5.5 and Opus 5.5 only.
- **RQ3: guidance matches crowd flaws moderately.** When C3 abstains, its flaw categories match the crowd labels with micro-F1 69.1–73.3% (blur and framing well, obstruction and 'other' poorly).
- **RQ4: a cheap router helps a little.** A linear probe on frozen SigLIP embeddings skips the VLM on photos it judges unrecognizable (8.5–12.0% of queries) and returns template guidance. It cuts C1 hallucination by 4.6–16.2 points at a cost of 1.2–2.2 points of answerable accuracy, far less than the Guide prompt.
- **RQ5: more reasoning effort did not help.** Sonnet 5.5, effort low → high on 200 items: hallucination +1.6 pp (95% CI [-3.3, +7.4]).
- **Cost.** $0.13 (Haiku 5.5) to $7.59 (Fable 5.2) per 1,000 Guide queries at batch prices; logged API spend so far $59.47 (cap $120).
- **Pending.** The on-device LFM2.5-VL-1.6B runs. Its rows show `[pending]` in the paper until the data exists.
<!-- END AUTO: tldr -->

![Answerable accuracy vs abstention and hallucination, per model and prompt](results/figures/tradeoff.png)

*Answerable accuracy (official VizWiz metric) against abstention rate (top) and hallucination rate (bottom), per
model and prompt, with 95% bootstrap CIs. Moving down-left in the bottom row trades accuracy for fewer hallucinations.*

## What we did

**Research questions**
- **RQ1:** How often do VLMs answer unanswerable VizWiz questions (hallucinate), along a size ladder within one family
  (Claude Haiku 5.5 → Sonnet 5.5 → Opus 5.5 → Fable 5.2) plus a small on-device model from another family
  (LFM2.5-VL-1.6B)? Do bigger models hallucinate less?
- **RQ2:** Do Abstain and Guide prompts reduce hallucination without hurting accuracy on answerable questions?
- **RQ3:** When a model guides, does its diagnosis match the crowd-labelled flaws (VizWiz-QualityIssues)?
- **RQ4:** Does a cheap quality-flaw router (frozen SigLIP embeddings + linear probe) improve the trade-off between
  accuracy, abstention, guidance and cost?
- **RQ5:** Does more reasoning effort reduce hallucination? (Sonnet 5.5, effort low vs high, same items)

**Conditions**
- **C1 Plain:** answer the question (single word or phrase).
- **C2 Abstain:** answer, or say it cannot be answered (JSON).
- **C3 Guide:** answer, or abstain, list the photo's flaws and give 1–2 retake actions from a controlled vocabulary:
  `HOLD_STEADY` (blur), `MOVE_BACK/CLOSER/LEFT/RIGHT/UP/DOWN` (framing), `REMOVE_OBSTRUCTION`, `MORE_LIGHT`,
  `REDUCE_GLARE`, `ROTATE_CAMERA`, `OTHER`.
- **C4 Router:** a probe on frozen image embeddings predicts "unrecognizable"; above a threshold τ it returns template
  guidance without calling the VLM, otherwise it uses the model's C1 answer. τ is tuned per model on the dev split.

**Metrics:** official VizWiz accuracy on answerable items (our implementation matches the official evaluation code;
see `scripts/verify_official_metric.py`), a lenient containment accuracy as a secondary metric, abstention
precision/recall/F1, hallucination rate (answers on gold-unanswerable items), guidance micro/macro-F1 against crowd
flaws (present = at least 2 of 5 workers, the dataset's own rule), an assistance score with a weight-sensitivity
analysis, cost and latency. Statistics: 95% percentile bootstrap CIs, McNemar tests with Holm correction.

**Honest framing.** Retake guidance from VLMs and flaw classifiers that request retakes are **not** new (Liu et al.,
NeurIPS 2024; Yang et al., FMSys 2024; Ohata et al., HONET 2022; Huh et al., COLM 2024). Our contribution is a joint
evaluation of answering, abstaining and guiding on the same items, guidance scored against independent crowd flaw
labels for all flaw types, and a same-family model ladder with cost. See `docs/related_work_notes.md` and the paper.

## Reproduce

Everything below runs on Windows 11 (Git Bash or PowerShell) with Python 3.11 via `uv`. Data lives outside the repo
(`C:/data/vizwiz`, override with `VIZWIZ_ROOT`). **Paid steps** (marked `# PAID`) call the Claude API; they print an estimate
and stop unless you pass `--confirm`, and a hard cap `MAX_USD` in `.env` applies to all of them together.

```bash
# 0. Setup
uv sync                                   # Python 3.11 environment from uv.lock
cp .env.example .env                      # add ANTHROPIC_API_KEY; MAX_USD is the spending cap

# 1. Data (see scripts/download.md): annotations + validation images from the official VizWiz server
uv run python scripts/download_data.py
uv run python scripts/download_data.py --what images-val
uv run python scripts/make_splits.py --check          # committed ID lists in data/splits/ are reproducible

# 2. Pilot (sync) and prompt freeze -- prompts v1 are frozen in configs/prompts_v1.yaml
uv run python -m src.runner --split pilot.json --dry-run                      # estimate only
uv run python -m src.runner --split pilot.json --confirm                      # PAID
uv run python scripts/pilot_report.py --split pilot --prompt-version v1 --out results/pilot_v1_summary.csv

# 3. Main runs (Message Batches API, 50% price) and the RQ5 effort ablation
uv run python -m src.batch submit --split eval.json                           # estimate only
uv run python -m src.batch submit --split eval.json --confirm                 # PAID: 4 models x C1-C3
uv run python -m src.batch submit --models claude-sonnet-5-5 --conditions C3_guide \
       --split ablation_200.json --effort high --confirm                      # PAID: RQ5
uv run python -m src.batch poll                                               # download results into the cache

# 4. Tables, figures, summary (reads the cache only; no API calls)
uv run python scripts/make_results.py

# 5. Paper numbers: LaTeX macros + table bodies + README/LEARNING snippets + claim checks
uv run python scripts/paper_numbers.py            # add --check to fail on a broken claim

# 6. Paper PDF with Tectonic (https://tectonic-typesetting.github.io; official 0.17.0 release used)
cd paper && tectonic --keep-logs --keep-intermediates main.tex
#    or, on Windows, steps 5+6 in one go:
#    powershell -ExecutionPolicy Bypass -File paper/build.ps1
```

- **On-device model (pending):** LFM2.5-VL-1.6B (Q4_K_M GGUF) with llama.cpp; see `docs/local_model.md`. On the laptop
  CPU one call takes minutes, so the full run uses a private Kaggle GPU notebook (`scripts/kaggle/README.md`) and
  merges the cache back with `scripts/kaggle/merge_cache.py`.
- **Router:** embeddings, probe training and τ tuning are documented step by step in `docs/router.md` §10
  (`scripts/embed.py --set all --subsample 10000`, `python -m src.probe train|predict`,
  `python -m src.router tune|evaluate --prompt-version v1 --effort low`). The embedding run is resumable and needs
  about 1.4 GB of RAM; no step calls a paid API.
- Tests: `uv run pytest -q`.

### How the paper stays in sync with the data
`scripts/make_results.py` writes `results/tables/*.csv` and `results/figures/*`. `scripts/paper_numbers.py` turns them
into `paper/generated/numbers.tex` (macros such as `\HalluCOneHaiku`), table bodies (`paper/generated/tab_*.tex`), the
TL;DR above and the key numbers in `LEARNING.md`. No number in the paper is typed by hand. The script also re-checks
every qualitative claim the paper makes (for example "C3 hallucinates less than C2 for every model"); a failed check
prints a red warning box on page 1 and is listed in `paper/generated/claims.txt`.

## Pending parts
| Part | What is missing | What happens when it arrives |
|---|---|---|
| LFM2.5-VL-1.6B (RQ1 cross-family) | the C1–C3 runs (Kaggle GPU) | the LFM rows of Tables 2–3 and the on-device paragraph fill in; the paper text interpreting them must then be written |

## Repository layout
```
configs/   YAML configs (paths, models, prompts, router, local model)
src/       reproducible code (data, models, prompts, metrics, cache, spend tracking, router)
scripts/   data download, splits, embeddings, results, paper numbers, local-model helpers
analysis/  analysis pipeline + results notebook (regenerates every table and figure from the cache)
results/   aggregate tables, figures, summary, spend log (raw model outputs are NOT committed)
paper/     LaTeX source (ACM sigconf), generated numbers, main.pdf
docs/      dataset card, contracts, router, local model, related-work notes, learning notes
```

## Data & ethics
VizWiz images come from blind users and may contain private information. **No images or raw model outputs are
redistributed** (`data/` and `results/cache/` are git-ignored). Only question IDs of the evaluation splits are
committed. Follow the [VizWiz](https://vizwiz.org) license.

- **No dataset images in the paper.** Privacy checks on individual images have not been done, so the paper shows none;
  its one example is synthetic. Model outputs can transcribe private text (names, documents, cards), so they stay in
  the git-ignored cache; error-case lists with outputs go only to `results/raw/` (git-ignored).
- **Licenses.** VizWiz-VQA: CC BY 4.0. VizWiz-QualityIssues annotations: no license statement found
  **[VERIFY]**; we cite the papers and redistribute nothing but question IDs. LFM2.5-VL-1.6B: LFM Open License v1.0
  (non-commercial research use). SigLIP weights: Apache-2.0 (not redistributed). See `docs/dataset_card.md`.
- **Spend.** Every paid call is logged in `results/spend.csv` (aggregate only).
- **No user study yet.** All results are offline metrics against crowd labels; see the paper's Limitations.

## License
Code: **[VERIFY: license — to be decided by the orchestrator/author]**. Data and models keep their own licenses (above).
