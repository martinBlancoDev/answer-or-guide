# Quality-flaw probe and C4 router (Track F, Sprint 3)

C4 answers RQ4: does a cheap image-quality router improve the trade-off between accuracy, abstention,
guidance and cost? A frozen image encoder turns each photo into a vector. A linear probe predicts
"unrecognizable" and the quality flaws from that vector. If P(unrecognizable) ≥ τ, the router returns
template guidance (English and Spanish) without calling the VLM. Otherwise it uses the model's cached
**C1 Plain** answer. C4 is computed offline from the cache and needs no extra calls on eval.

| File | Role |
|---|---|
| `configs/router.yaml` | encoder pin, preprocessing, embedding store, probe and router settings, EN/ES templates |
| `src/embeddings.py` | image loading and preprocessing, `FrozenEncoder`, the resumable `EmbeddingStore`, leakage guards |
| `scripts/embed.py` | CLI for the embedding runs (`--status`, `--time N`, `--set eval_dev/train_pool/all`, `--verify-preprocessing`) |
| `src/probe.py` | multi-label logistic-regression probe (`train`, `predict`) |
| `src/router.py` | gates, templates, routing, C4 `ItemResult`s, τ tuning, cost model (`plan-calls`, `tune`, `evaluate`, `fit-gate`) |
| `tests/test_probe.py`, `tests/test_router.py` | 36 tests on synthetic data (no weights, no torch import, no images) |

Status on 2026-12-14: done. 1,800 eval/dev images and a stratified 10,000-image subsample of the training pool
are embedded; the probe is trained (held-out AUROC for *unrecognizable* in
`results/probe/metrics_siglip-base-patch16-224_pooled.json`); τ is tuned per Claude model on dev
(`results/router/tau_<model>_dev.json`) and C4 is evaluated on eval (`results/router/c4_<model>_eval_unrec.json`).
The paper's numbers come from these files via `scripts/make_results.py` and `scripts/paper_numbers.py`.
Note: `python -m src.probe` / `python -m src.router` delegate to the imported module, so saved objects are
pickled as `src.probe.QualityProbe` / `src.router.LearnedGate` and load from any entry point.

---

## 1. Encoder: SigLIP ViT-B/16 (224 px), frozen

**Chosen:** `google/siglip-base-patch16-224` at commit `7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed`.
We load only the vision tower (`transformers.SiglipVisionModel`; 92,884,224 parameters, counted on the meta device).

Verified on 2026-12-13:
- **Checkpoint.** `HfApi().model_info(..., files_metadata=True)` lists `model.safetensors` at 812,672,320 bytes,
  with LFS sha256 `2c63cb7d1f2e95ba501893cbb8faeb4ea9a3af295498d35097126228659c2af8`. The file downloaded to
  `C:/data/models/siglip-base-patch16-224/` has the same sha256.
- **License.** Apache-2.0: the Hub tag `license:apache-2.0` and the model card front matter (`license: apache-2.0`).
  The weights stay outside the repo and we do not redistribute them.
- **Weights load completely.** Without the `vision_model.` prefix, the checkpoint's vision keys (208) match
  the model's state-dict keys exactly. The load report lists only the text tower and `logit_scale`/`logit_bias`
  as UNEXPECTED (ignored), and nothing as MISSING.
- **Feature.** In transformers 5.27.1, `SiglipVisionModel.pooler_output` is the attention-pooling (MAP) head
  output, the same tensor `SiglipModel.get_image_features` returns. We store it as `pooled` (768-d). We also
  store `mean_tokens` (768-d), the mean of the final patch tokens after the post-layernorm. Low-level cues such
  as blur or exposure may survive better in token averages than in the semantically trained pooled embedding,
  so the probe can try `--features pooled mean_tokens` at no extra encoder cost.
- **Paper.** Zhai, Mustafa, Kolesnikov, Beyer, "Sigmoid Loss for Language Image Pre-Training", arXiv:2303.15343
  (cited by the model card). Venue ICCV 2023 **[VERIFY]**.

**Why this one** (the plan allowed SigLIP or CLIP ViT-B/16):

| candidate (Hub repo @ commit) | license (Hub) | weights format | preprocessing (checked config) | download |
|---|---|---|---|---|
| **google/siglip-base-patch16-224** @ 7fd15f0 | apache-2.0 | safetensors | **squash-resize 224×224, no crop**, bicubic, mean/std 0.5 | 813 MB |
| openai/clip-vit-base-patch16 @ 57c2164 | no tag; card silent (OpenAI's CLIP GitHub repo is MIT **[VERIFY]**) | `pytorch_model.bin` only (pickle) | resize 224 + **center crop 224** | 599 MB |
| laion/CLIP-ViT-B-16-laion2B-s34B-b88K @ 7288da5 | mit | safetensors (open_clip) | open_clip default resize + center crop **[VERIFY]** | 599 MB |
| google/siglip2-base-patch16-224 @ 75de2d5 | apache-2.0 | safetensors | 224×224 | 1,501 MB |

1. **The whole frame is kept.** CLIP's center crop drops the edges of non-square photos. Those edges are
   exactly where the framing flaw (FRM: part of the object missing) and the finger flaw (OBS) show up.
   SigLIP squashes the full frame to 224×224 instead. The aspect distortion is the same for every image, and
   a linear probe can absorb it.
2. **Same compute as CLIP B/16** (ViT-B, 16-px patches, 224 px: 196 tokens), so speed does not separate the
   candidates. "Smaller/faster" therefore came down to download size and RAM. We pick SigLIP v1 over SigLIP 2:
   SigLIP 2's checkpoint is 1.5 GB because of its large multilingual text tower, while its vision tower is
   the same size.
3. **Safetensors and Apache-2.0.** No pickle loading, a clear license, and support in transformers since 4.37.
   SigLIP 2 or CLIP would be easy ablations: only `configs/router.yaml` changes, and the model class if it is CLIP.

## 2. Preprocessing and what the encoder sees

- **Input = the ORIGINAL file, stored pixel grid, EXIF orientation ignored.** This is the same orientation
  policy as `src/images.py` (`exif_orientation: ignore`). Rotation is a studied flaw (ROT), and Track B showed
  that crowd ROT labels follow the stored grid. Pillow never applies the EXIF tag unless you call
  `ImageOps.exif_transpose`, and we do not call it (`tests/test_probe.py::test_load_image_ignores_exif_orientation`).
  RGBA/LA/P images are composited on white with the same `_to_rgb` used for the VLM inputs.
- **Why not the ≤1024 px copies from `src/images.prepare`?** The encoder downsamples to 224 px anyway. The
  only difference between the two paths is one JPEG q90 re-encode at ≥1024 px, which is invisible at 224 px.
  The orientation policy, the part that matters, is identical. Using originals also avoids writing ~29k extra
  resized copies of private photos to disk. `--source preprocessed` remains available for eval/dev if anyone
  wants the encoder to see byte-identical VLM inputs.
- **JPEG draft decoding** (`jpeg_draft_size: 448`). libjpeg decodes at 1/2, 1/4 or 1/8 scale (DCT scaling),
  as long as both sides stay ≥ 448 px. It is deterministic. On the timing run, decoding took 0.06 s/image.
- **SigLIP processor, re-implemented with PIL + NumPy:** squash-resize to 224×224 with BICUBIC (PIL resample
  3), × 1/255, (x − 0.5)/0.5, then CHW float32. These values come from `preprocessor_config.json` at the pinned
  commit. `scripts/embed.py --verify-preprocessing` compares the result with transformers' own processor
  (`SiglipImageProcessorPil`) on synthetic images. The maximum absolute difference is **1.2e-7** (float
  rounding; one 8-bit grey level is 7.8e-3).

## 3. Embedding sets, leakage guards and storage

| set | images | used for |
|---|---|---|
| `train_pool` | `src.data.probe_training_pool()`: QualityIssues train+val with labels **minus every eval/dev image** = 29,381 (23,431 train + 5,950 val); optional stratified subsample | probe training and its held-out split |
| `eval_dev` | the 1,800 eval ∪ dev images (`src.data.excluded_images(("eval","dev"))`) | applying the router (τ on dev, results on eval) and nothing else |

Leakage is guarded three times:
1. The pool excludes eval/dev by construction.
2. `EmbeddingStore` for `train_pool` refuses to write any excluded name (`LeakageError`), and the `eval_dev`
   store accepts *only* excluded names.
3. `load_set` and `src.probe.assert_no_leak` re-check the names when reading.

Checked on real data: 0 of the 29,381 pool images are in eval ∪ dev, and all 1,800 `eval_dev` items are.

**Store layout** (outside the repo, because embeddings are derived from private photos):
`C:/data/vizwiz/embeddings/siglip-base-patch16-224/<set>/`. It holds `shard_00000.npz` …
(`names`, `pooled` (n×768), `mean_tokens` (n×768), float32), plus `manifest.json` (encoder fingerprint: repo,
revision, preprocessing, source, draft size; appending with different settings is refused) and `failed.jsonl`
(unreadable images, retried on the next run).

**Resumability.**
- Shards of 256 are written atomically (temp file, fsync, `os.replace`), and the stored names are the resume
  index. A crash loses less than one shard.
- Ctrl+C flushes before exiting. The loop also stops cleanly if free RAM falls below 1 GB.
- Training images are processed in a seeded sha256 order, so an interrupted run leaves a random-like sample.
- Run the same command again to continue.

**Subsample** (`--subsample N`). This is proportional stratified sampling over the stratum
"U<unrecognizable>|<rarest present flaw>". Rarity order in the pool (positives): OTH 236 < OBS 1,068 <
BRT 1,627 < DRK 1,744 < ROT 4,985 < BLR 12,041 < FRM 16,211. Allocation uses largest remainder with sha256
order, the same machinery as the experiment splits (`src.data.stratified_sample`). The 10k subsample therefore
keeps every label's pool prevalence, which gives about 360 OBS and about 80 OTH positives.

## 4. Timing (measured) and the full run

Free RAM was checked before any model step, as required. It was 2.41 GB, 2.84 GB and then **3.06 GB**. The
model was loaded only after it reached ≥ 3 GB, and `scripts/embed.py` re-checks the same threshold itself.

**100-image timing** (`uv run python scripts/embed.py --set train_pool --subsample 10000 --time 100`; 2 torch
threads, batch 8, CPU, while the other project was running):

| quantity | measured |
|---|---|
| model load (from disk, cold) | 74.9 s |
| throughput | 100 images in 89.0 s = **0.89 s/image** (decode 0.06 s + forward 0.83 s) |
| free RAM after loading | 1.61 GB (from 3.06 GB: the process takes about 1.4 GB) |

**Projection at 0.89 s/image** (the script prints this table):

| run | images | time |
|---|---|---|
| eval_dev | 1,800 | 0.45 h |
| train_pool, 10k stratified subsample (100 already stored) | 9,900 | 2.45 h |
| train_pool, full | 29,281 | 7.24 h |
| eval_dev + 10k subsample | 11,700 | **2.89 h** |
| eval_dev + full pool | 31,081 | **7.69 h** |

Both runs exceed the plan's "~1 h", so the plan's fallbacks apply. Options for the orchestrator and user:

- **A (recommended, local):** eval_dev plus the 10k stratified subsample, about 2.9 h at the measured rate.
  Run it overnight or when the other project is idle. With `--threads 4` on an idle machine it should be
  faster, but that was **not measured**.
- **B (GPU):** Kaggle/Colab, same code. `scripts/download_data.py --what annotations`, `--what images-val` and
  `--what images-train` download from the official VizWiz server inside the notebook, so nothing of ours is
  uploaded. Then run `scripts/embed.py --set all --device cuda --batch-size 64 --min-free-ram-gb 0`. Bring back
  only the `.npz` shards. Keep the notebook private (the embeddings derive from private photos). Disk, GPU and
  quota limits **[VERIFY]** (see `scripts/kaggle/README.md` from Track D).
- **C:** the full pool locally, about 7.7 h. Only worth it if the probe on 10k is clearly data-limited (compare
  held-out AUROC at 5k vs 10k first).

**The single resumable command for the full run** (not started; waits for the user's go-ahead):

```
uv run python scripts/embed.py --set all --subsample 10000     # option A: eval_dev, then the 10k subsample
uv run python scripts/embed.py --set all                       # option C: eval_dev, then the full 29,381-image pool
```

It refuses to start below 3 GB of free RAM, stops cleanly below 1 GB, logs to `logs/embed.log` and shows a
tqdm ETA. Re-run the same command to resume. `uv run python scripts/embed.py --status` shows progress at any
time without loading the model.

## 5. Probe

- **Labels.** `unrecognizable` plus the 6 actionable flaws BLR, FRM, OBS, DRK, BRT, ROT, as in the plan.
  OTH ("other": 0.8% prevalence, 236 pool positives, free-text reasons, no concrete retake action) is trained
  as an auxiliary head and reported, but it is never used for routing or guidance.
  Consequence: C4 never predicts OTH, so on eval (13 OTH gold positives) its OTH guidance F1 is 0 whenever OTH
  enters the macro average. Report it with support, as for every system.
- **Targets.** The dataset's own rule, present = ≥ 2 of 5 crowd votes (`src.data.add_present_labels`;
  docs/dataset_card.md §4).
- **Model.** One binary classifier per label ("binary relevance"): `StandardScaler` → `LogisticRegression`
  (lbfgs, L2, `class_weight="balanced"`, `max_iter=3000`, `random_state=42`).
- **Hyper-parameter.** `C ∈ {0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1}`, chosen per label by 5-fold stratified CV
  ROC AUC on the probe's training part. Scores are compared at 4 decimals, and ties go to the smaller C.
- **Decision threshold per label.** The F1-maximising threshold on the out-of-fold CV predictions. The router
  uses it to decide which flaws are present.
- **Reported metrics** (per label: AUROC, average precision, F1/precision/recall at the OOF threshold and at
  0.5, prevalence, n_pos) come from a stratified **20% held-out split of the training pool**, built like the
  subsample with sha256 salt `probe_holdout`. They never use eval/dev.
- **Saved probe.** Refit on all stored pool embeddings with the chosen C, with thresholds from a fresh OOF
  pass. The OOF probabilities of that pass are saved for the learned gate (§7).
- **Outputs.** `results/probe/probe_siglip-base-patch16-224_pooled.joblib` and
  `results/probe/metrics_siglip-base-patch16-224_pooled.json` (aggregate numbers only). Per-image
  probabilities go outside the repo to `C:/data/vizwiz/embeddings/siglip-base-patch16-224/predictions/`.
- **Cost.** Measured on a synthetic 8,000×768 matrix (2 BLAS threads): 16.9 s per label for the full C grid,
  so about 3–5 min for all 8 labels on a 10k subsample (CV + held-out + refit). On real embeddings it could
  take somewhat longer because lbfgs converges more slowly (not measured).
- **No probe metrics yet.** Only the 100 timing embeddings exist. A pipeline smoke test on them (80 train /
  20 held-out, written to a scratch folder, not to `results/`) ran end to end. With so few images DRK, BRT and
  OTH were skipped for having < 2 positives, and the numbers are meaningless, so none are reported.

Run after the embeddings exist:
```
uv run python -m src.probe train            # held-out report + saved probe (2 BLAS threads)
uv run python -m src.probe train --features pooled mean_tokens    # feature ablation (separate files)
uv run python -m src.probe predict          # P(label) for the 1,800 eval/dev images
```

## 6. Router (C4)

Per item, from the eval/dev probabilities:

1. `score = P(unrecognizable)` (primary gate `unrec`).
2. If `score ≥ τ`, the item is **routed to guidance** and no VLM call is made. The output is
   `Parsed(can_answer=False, answer=None, flaws, guidance, confidence=score, parse_ok=True)`, the same shape as
   a parsed C3 answer. The flaws are the guidance labels whose probability clears the probe's threshold,
   ordered by logit margin `logit(p) − logit(thr)`, at most 2 (like C3's 1–2 actions). If none clears its
   threshold, the single largest-margin flaw is used. Each flaw maps to one action of the controlled vocabulary
   and one sentence. `validate_settings` checks that every action maps back to its flaw through
   `src.prompts.GUIDANCE_TO_FLAW` and that both languages are present.
3. Otherwise the item is **routed to answer**: the model's cached `C1_plain` record, parsed with
   `parse("C1_plain", text)` exactly as C1 is scored. C1's own abstentions, refusals and stop reasons pass through.

`make_router_items` returns `src.metrics.ItemResult`s, so `score_items`, `summarize`, guidance F1 and the
assistance score are computed by the same code as C1–C3. A test checks that every answer-routed item scores
exactly as under C1. Only answer-routed items need a C1 record, as in deployment.

**Templates** (`configs/router.yaml`; prefix "I can't answer from this photo." / "No puedo responder con esta foto."):

| flaw | action | English | Spanish |
|---|---|---|---|
| BLR | HOLD_STEADY | It looks blurry: hold the phone steady, with both hands if you can, and take the photo again. | Está borrosa: sujeta el teléfono firme, si puedes con las dos manos, y vuelve a tomar la foto. |
| FRM | MOVE_BACK | Part of the object seems to be cut off: move the phone back a little so the whole object fits in the picture. | Parece que parte del objeto queda fuera: aleja un poco el teléfono para que el objeto entero quepa en la foto. |
| OBS | REMOVE_OBSTRUCTION | Something, maybe a finger, is covering the camera: move your fingers away from the lens. | Algo, quizá un dedo, tapa la cámara: aparta los dedos de la cámara. |
| DRK | MORE_LIGHT | It is too dark: turn on a light or move somewhere brighter. | Está demasiado oscura: enciende una luz o ve a un lugar con más luz. |
| BRT | REDUCE_GLARE | There is too much light or glare: tilt the object a little or move away from direct light. | Hay demasiada luz o reflejos: inclina un poco el objeto o aléjate de la luz directa. |
| ROT | ROTATE_CAMERA | The photo seems sideways or upside down: hold the phone upright and level. | La foto parece girada o al revés: sostén el teléfono derecho y nivelado. |
| (none) | — | Please take the photo again. | Por favor, vuelve a tomar la foto. |

FRM always maps to MOVE_BACK. A global embedding cannot tell which direction the object is cut off, and
guidance is scored at the category level (FRAMING), so the direction does not affect guidance F1. Texts are
short and in the second person, because a screen reader will speak them. The Spanish uses the informal "tú".

## 7. τ tuning on dev

Per model (each model has its own C1 baseline):
- Candidates: the minimum dev score (route everything), the midpoints between consecutive distinct dev scores,
  and +∞ (route nothing, which is exactly C1).
- Objective: maximise **abstention F1** (positive class = gold-unanswerable; predicted positive = routed OR C1
  abstained) subject to **answerable accuracy(C4) ≥ answerable accuracy(C1) − 0.02** (2 points of VQA accuracy).
  +∞ always satisfies the constraint, so a solution always exists. If +∞ wins, the router does not fire for
  that model, which is a legitimate finding.
- Ties: higher answerable accuracy first, then the higher τ (route fewer items).
- The sweep is vectorised. `test_sweep_matches_metrics_item_by_item` checks it against
  `score_items`/`abstention_prf`/`answerable_accuracy` at many τ.
- **Stability:** the procedure is repeated on 200 bootstrap resamples of dev. We report the share of resamples
  where the router is off and the 5/50/95th percentiles of τ. The unconstrained best F1 is also reported, to
  show what the constraint costs.
- **Granularity caveat:** dev has 204 answerable items, so one routed answerable item that C1 got fully right
  costs 1/204 ≈ 0.49 points. The 2-point budget therefore allows at most about 4 such items. Expect a high τ.
  The dev set has 37 unrecognizable images and 96 unanswerable items, so per-model τ will be noisy. That is why
  the bootstrap is reported.
- **Dev ≠ eval:** τ, the gate choice and any template choice are fixed on dev. Eval is scored once with those
  choices (`src.router evaluate`).

**Gate exploration** (dev only; the primary method stays `unrec`, per the plan):
- `max`: max(P(unrec), P(OBS), P(DRK), P(BRT)). In VQA val these flaws have the highest P(unanswerable | flaw):
  OBS 56.9%, BRT 52.9%, DRK 51.1% vs 32.1% overall (docs/dataset_card.md §6). Class-weighted probes put each
  label's decision boundary near 0.5, so the scales are roughly comparable.
- `learned`: a logistic regression on the logits of the 7 probe outputs, predicting VQA `answerable == 0`. It is
  fitted on **out-of-fold** probe probabilities of training-pool images that carry a VQA label (VQA train
  20,000 + VQA val outside eval/dev 2,519; fewer if the pool is subsampled). It never sees eval/dev
  (`python -m src.router fit-gate`).
- `python -m src.router tune --model M --gate all` tunes τ for all three gates and writes everything to
  `results/router/tau_<model>_dev.json`. Choosing a non-primary gate for the paper would be a dev-based
  decision and must be reported as such.

## 8. Cost model

C4 calls the VLM only for answer-routed items:
- cost(C4) = Σ of the cached C1 `cost_usd` over answer-routed items;
- savings = cost(C1) − cost(C4);
- fraction of calls avoided = n_routed / n.

When an item has no cached record (projection), it is priced at `per_call_usd`: the mean cached cost, or an
estimate from `configs/models.yaml` via `src.runner.estimate_run`.

Latency per item = probe time + C1 latency if answer-routed. Batch records have no latency, so latency comes
from the sync pilot. The probe's own cost is CPU time, not dollars: the measured 0.89 s/image is the encoder on
this shared laptop, plus a negligible linear layer. `cost_model` reports n_vlm_calls, frac_calls_avoided,
c1_cost_usd, c4_cost_usd, savings_usd, savings_frac and mean latencies. `src.router evaluate` writes them to
`results/router/c4_<model>_eval_<gate>.json`.

## 9. Model calls τ tuning needs (for the orchestrator's budget)

**Needed:** condition `C1_plain`, split **dev** (300 items), for every model, at the same prompt version and
effort as the eval run (`effort=low`, the frozen prompts). C4 on eval needs **no extra calls**: it reuses the C1
eval outputs of the main run.

`uv run python -m src.router plan-calls [--batch]` produces this dry estimate (no network) through
`src.runner.estimate_run`. By the time it was run, the 50-item pilot (prompts `v0`, effort `low`) had been
cached, so the per-item cost is the **measured** mean of the cached pilot calls:

| model | cached C1 dev (v0, low) | missing | est. USD sync | est. USD batch | basis |
|---|---|---|---|---|---|
| claude-haiku-5-5 | 50 | 250 | 0.0379 | 0.0190 | measured (n=50) |
| claude-sonnet-5-5 | 50 | 250 | 0.5635 | 0.2817 | measured (n=50) |
| claude-opus-5-5 | 50 | 250 | 1.2657 | 0.6328 | measured (n=50) |
| claude-fable-5-2 | 49 | 251 | 2.2551 | 1.1276 | measured (n=49) |
| lfm2.5-vl-1.6b (local, free; CPU/Kaggle time per Track D) | 0 | 300 | 0 | 0 | — |
| **total (4 Claude models)** | | **1,001 paid calls** | **4.1222** | **2.0611** | |

(An earlier run before the pilot existed used assumed token counts and gave $12.10 sync / $6.05 batch.)
**If the prompts change after the pilot (`prompts_v1`), the cached v0 items no longer match.** Then all
300 dev items × 4 models are needed, roughly 300/250 of the figures above. Re-run `plan-calls` once the
prompts are frozen. The dev C1 run must use the same prompt version and effort as the eval run, otherwise τ is
tuned on a different C1 than the one C4 reuses on eval.
Commands, after the orchestrator and user approve the spend: `src.runner` or `src.batch` with
`--split dev.json --conditions C1_plain` (they require `--confirm`).

Integration check on the real pilot records (aggregate only, no item content printed), for all four Claude
models (50 pilot items each): C4 with "route nothing" reproduces C1's `summarize` output exactly. The
vectorised sweep's answerable accuracy equals `src.metrics`. "Route all" gives answerable accuracy 0 and
abstention recall 1, as expected.

## 10. Reproduce, in order

```
uv run python scripts/embed.py --download-only           # pinned weights (already done; sha256 above)
uv run python scripts/embed.py --verify-preprocessing    # 1.2e-7 vs transformers
uv run python scripts/embed.py --set all --subsample 10000   # ~2.9 h at the measured rate (needs >= 3 GB free RAM)
uv run python -m src.probe train
uv run python -m src.probe predict
uv run python -m src.router plan-calls                   # then run C1 on dev (paid, gated)
uv run python -m src.router fit-gate                     # optional, exploration
uv run python -m src.router tune --model claude-sonnet-5-5 --gate all   # per model, needs --prompt-version if several
uv run python -m src.router evaluate --model claude-sonnet-5-5 --split eval   # after the eval C1 run
```

## 11. Dependencies added (`uv add`)

`torch` 2.15.0 (PyPI wheel; CPU on Windows), `transformers` 5.27.1, `safetensors` 0.8.0, plus their transitive
packages (tokenizers, kernels, sympy, networkx, jinja2, regex, rich, typer, …; see `uv.lock`). torchvision is
not installed. transformers then falls back to its PIL image processor, which we use only for the
`--verify-preprocessing` check.

## 12. [VERIFY]

- The SigLIP paper venue (ICCV 2023), and the MIT license claim for OpenAI CLIP (comparison only; not used).
- open_clip's default preprocessing for the LAION CLIP B/16 (resize + center crop); comparison only.
- Spanish templates: review by a native speaker. English templates: ideally reviewed with a blind user.
- Throughput with 4 threads, or on an idle machine, was not measured. Kaggle/Colab disk, GPU and quota limits
  were not checked.
- The plan's τ rule is tuned on 300 dev items (37 unrecognizable). Check the bootstrap spread before
  interpreting a per-model τ.
- The QualityIssues annotation license (docs/dataset_card.md §2) also covers the probe trained on those labels.
