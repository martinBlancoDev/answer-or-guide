# Shared contracts (read before writing code)

This file fixes the interfaces between work tracks so they can be built in parallel.
If you need to change a contract, do NOT edit another track's files — describe the change in your final report.

## Environment
- Windows 11, CPU only (i5-11th gen, 4 cores, 16 GB RAM). Python 3.11 via `uv` (`uv run python ...`, `uv run pytest`).
- New dependency? `uv add <pkg>` (dev-only: `uv add --dev <pkg>`) and mention it in your report.
- Data lives OUTSIDE the repo: `C:/data/vizwiz` (override with env `VIZWIZ_ROOT`). See `configs/paths.yaml`.
- Secrets in `.env` (never committed). `ANTHROPIC_API_KEY`, `MAX_USD=120`.
- Seeds fixed (`seed: 42`). Long jobs: resumable, log to `logs/<job>.log`, print ETA (tqdm).
- Reproducible code in `src/` and `scripts/`; notebooks only in `analysis/`. Configs in `configs/*.yaml`.

## Rules for agents
- NEVER make paid API calls. Test Claude code with mocks/fakes only. The orchestrator gates every spend with the user.
- Do NOT `git commit` / `git push`. The orchestrator reviews and commits.
- Only create/edit files owned by your track (see "Ownership"). Read anything.
- Never fabricate numbers, file names, model IDs, URLs or citations. If unsure, check; if still unsure, mark `[VERIFY]` and say so.
- Write a beginner-friendly explanation of every concept you used + 3–5 interview Q&As to `docs/learning/<track>.md` (the orchestrator merges these into `LEARNING.md`).
- If a "GateGuard" hook blocks a tool call, state the facts it asks for and retry the same call.

## Identifiers
- VizWiz has one question per image. `question_id` = image filename stem, e.g. `VizWiz_val_00000123`.
- Splits: `data/splits/eval.json`, `data/splits/dev.json` = JSON lists of `question_id` (committed; IDs only, no content).
- Conditions: `C1_plain`, `C2_abstain`, `C3_guide`, `C4_router`.
- Flaw codes (VizWiz-QualityIssues): `BLR, FRM, OBS, DRK, BRT, ROT, OTH` (+ `NON` = no flaw). Flaw categories scored: the 7 codes above.
- Guidance vocabulary → flaw category:
  `HOLD_STEADY→BLR`; `MOVE_BACK, MOVE_CLOSER, MOVE_LEFT, MOVE_RIGHT, MOVE_UP, MOVE_DOWN→FRM` (scored at category level FRAMING);
  `REMOVE_OBSTRUCTION→OBS`; `MORE_LIGHT→DRK`; `REDUCE_GLARE→BRT`; `ROTATE_CAMERA→ROT`; `OTHER→OTH`.

## Model interface — `src/models/base.py` (already written)
```python
result: GenerationResult = client.generate(image_path, prompt, system=None, max_tokens=512)
# GenerationResult fields: text, input_tokens, output_tokens, thinking_tokens, latency_ms, cost_usd, model, raw
```
Image preprocessing happens BEFORE `generate` (see `src/images.py`): every model receives the same downscaled file.

## Data — `src/data.py` (Track A)
- `load_vqa(split) -> DataFrame[question_id, image, question, answers(list[str], 10), answer_confidences(list[str]), answerable(bool), answer_type]`
- `load_quality(splits=("train","val","test")) -> DataFrame[image, split, unrecognizable_votes, <flaw>_votes..., n_raters]` + helper giving the binary "present" label per flaw and for unrecognizable (threshold documented in docs/dataset_card.md).
- `load_joined(split="val")` → VQA rows joined with quality labels on `image`.
- `question_type(question) -> {"reading_text","identify_object","color","other"}` (rule-based, documented).
- `image_path(question_id) -> Path` to the ORIGINAL image under `VIZWIZ_ROOT`.

## Images — `src/images.py` (Track B)
- `prepare(image_path) -> Path`: long edge ≤ 1024 px, cached under `VIZWIZ_ROOT/preprocessed/1024/`; deterministic.
- `visual_tokens(w, h) = ceil(w/28) * ceil(h/28)` (logged for Claude).

## Prompts & parsing — `src/prompts.py` (Track C)
- `build(condition, question) -> PromptSpec(system: str|None, user: str, version: str)`
- `parse(condition, text) -> Parsed(can_answer: bool|None, answer: str|None, flaws: list[str], guidance: list[str], confidence: float|None, parse_ok: bool, repaired: bool)`
  - C2/C3 return strict JSON `{"can_answer": bool, "answer": str|null, "flaws": [...], "guidance": [...], "confidence": 0-1}`; robust parser with a repair step.
  - C1 (free text): abstention detected via a documented phrase list.
- Draft prompts in `configs/prompts_v0.yaml`. `configs/prompts_v1.yaml` is created only after the user reviews the pilot.

## Metrics — `src/metrics.py` (Track C)
VQA accuracy (official VizWiz/VQA: min(#match/3,1) averaged over the 10 choose-9 annotator subsets, with official normalization), abstention P/R/F1, hallucination rate, guidance micro/macro F1, assistance score (configurable weights).

## Cache — `src/cache.py` (Track B)
- One JSONL per model+condition: `results/cache/<model_id>/<condition>.jsonl` (gitignored: outputs may transcribe private text).
- Key: `f"{model_id}|{condition}|{prompt_version}|{effort}|{question_id}"`.
- Record: `{key, model, condition, prompt_version, effort, question_id, text, input_tokens, output_tokens, thinking_tokens, latency_ms, cost_usd, source: "sync"|"batch", timestamp, error}`.
- Never pay twice: callers check the cache first; failures (error != null) are retried, successes never.

## Spend — `src/spend.py` (Track B)
- `results/spend.csv` (committed, aggregate only): `timestamp, model, condition, effort, n_items, input_tokens, output_tokens, thinking_tokens, cost_usd, cumulative_usd, source, note`.
- Hard cap `MAX_USD` (default 120). Any batch prints estimated cost + remaining budget and requires explicit confirmation (`--confirm` flag), never automatic.

## Ownership
| Track | Owns |
|---|---|
| A — Data (Sprint 1) | `scripts/download.md`, `scripts/download_*.py`, `scripts/make_splits.py`, `src/data.py`, `docs/dataset_card.md`, `data/splits/*`, `tests/test_data.py` |
| B — Claude harness (Sprint 2) | `src/models/claude.py`, `src/images.py`, `src/cache.py`, `src/spend.py`, `src/batch.py`, `src/runner.py`, `configs/models.yaml`, `tests/test_harness*.py` |
| C — Prompts & metrics (Sprint 2) | `src/prompts.py`, `src/metrics.py`, `configs/prompts_v0.yaml`, `tests/test_prompts.py`, `tests/test_metrics.py` |
| D — Local VLM (Sprint 2) | `src/models/llama_local.py`, `scripts/serve_llama.*`, `docs/local_model.md`, `configs/local_model.yaml`, `tests/test_llama_local.py` |
| E — Literature (Sprint 5 prep) | `paper/references.bib`, `docs/related_work_notes.md` |
| Orchestrator | everything else (`README.md`, `LEARNING.md`, `PROJECT_BRIEF.md`, `docs/CONTRACTS.md`, `src/models/base.py`, `configs/paths.yaml`, `pyproject.toml`) |
