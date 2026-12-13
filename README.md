# Answer or Guide?

**Evaluating vision–language assistants on photos taken by blind people, and teaching them to explain how to retake the photo.**

> Status: work in progress. Numbers, figures and the paper PDF will appear here once experiments are run. Nothing below is a result yet.

Photos taken by blind people are often blurred, badly framed, too dark or too bright, or obstructed by a finger. Many of the questions asked about them cannot be answered. This project measures how vision–language models (VLMs) handle such questions (answer, abstain, or **guide the user to retake the photo**), including a small on-device model, and tests a cheap image-quality router.

See [`PROJECT_BRIEF.md`](PROJECT_BRIEF.md) for research questions, conditions and metrics.

## Repository layout
```
configs/   YAML configs (paths, models, prompts)
src/       reproducible code (data, models, prompts, metrics, cache, spend tracking)
scripts/   download instructions and CLI entry points
analysis/  notebooks that regenerate every table and figure from the cache
results/   aggregate results + spend log (raw model outputs are NOT committed)
paper/     LaTeX source (ACM sigconf)
docs/      dataset card, contracts, notes
```

## Data & ethics
VizWiz images come from blind users and may contain private information. **No images or raw model outputs are redistributed** (`data/` and `results/cache/` are git-ignored). Only question IDs of the evaluation splits are committed. Follow the [VizWiz](https://vizwiz.org) license.

## Setup
```bash
uv sync                 # Python 3.11
cp .env.example .env    # add ANTHROPIC_API_KEY
```
Download instructions: `scripts/download.md` (coming in Sprint 1).
