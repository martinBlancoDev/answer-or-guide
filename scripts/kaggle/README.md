# Running the LFM2.5-VL-1.6B arm on a Kaggle GPU

The fallback route from the plan, for when the local CPU is too slow (see `docs/local_model.md` §5).
Nothing here has been run yet. It needs **your** Kaggle account. Every step below is for you to do;
items marked [VERIFY] depend on Kaggle's current environment and could not be checked from here.

## What it does and what stays identical to the local run

| Piece | Kaggle | Same as local? |
|---|---|---|
| Code | `git clone` of the public repo at a **pinned commit** | yes, same files |
| Images | `scripts/download_data.py --what images-val` downloads `val.zip` from the **official** `https://vizwiz.cs.colorado.edu/VizWiz_final/images/val.zip` *inside Kaggle*. Annotations are sha256-verified. Nothing of ours is uploaded. | yes |
| Preprocessing | `src/images.prepare` via the runner (long edge 1024, Lanczos, JPEG q90 4:2:0, EXIF "ignore"). `setup` installs the **same Pillow version as `uv.lock` (13.0.0)**, so the JPEG bytes should match. The manifest carries sha256 of 20 preprocessed inputs, and `merge_cache.py` compares them with your local files. | yes (checked at merge) |
| Model | `LiquidAI/LFM2.5-VL-1.6B-GGUF` @ `36fc16bc…`, Q4_K_M + mmproj Q8_0, **sha256-verified** | yes |
| Runtime | llama.cpp tag **b13171** (same as local), CUDA build, `-ngl 99` (all layers + projector on the GPU), one GPU | build differs (CUDA vs CPU), version identical |
| Sampling | from `configs/local_model.yaml`: temp 0.1, min_p 0.15, repeat_penalty 1.05, seed 42, max_tokens 256 | yes |
| Prompts / cache | `python -m src.runner ... --models lfm2.5-vl-1.6b --confirm`, the same runner as locally. Records follow `src/cache.py` (key `lfm2.5-vl-1.6b|<cond>|<prompt_version>|none|<qid>`). | yes |

Outputs (model answers) may transcribe private text from blind users' photos, so **keep the notebook
and its output private**. Never publish them as a dataset. Images, weights and binaries live under `/tmp/aog`,
which is *not* saved as notebook output. Only `results/cache`, `logs/` and the zip are saved.

## 0. Before you start (once)
1. Kaggle account with **phone verification** (needed for GPU + Internet) [VERIFY current rule].
2. The orchestrator pushes the commit that contains `scripts/kaggle/` **and the frozen prompts
   (`configs/prompts_v1.yaml`)**. Use that hash as `COMMIT` below. Prompts must not change between the local
   Claude runs and this run, otherwise `prompt_version` differs and the results are not comparable.
3. Budget: a Kaggle GPU session lasts at most ~12 h, and the weekly GPU quota is ~30 h [VERIFY both].

## 1. Create the notebook
*Create → New Notebook.* In the right panel: **Accelerator = GPU T4 x2** (the T4 is preferred; a P100 also
works via a source build), **Internet = On**, **Persistence = Files only** (optional) [VERIFY option names].

## 2. Cells
```python
# Cell 1: code at the pinned commit
COMMIT = "1da1b3ccdfd06af88c9466025c6aeee037ddc506"  # prompts v1 frozen (2026-12-13)
!git clone -q https://github.com/martinBlancoDev/answer-or-guide.git /kaggle/working/answer-or-guide
%cd /kaggle/working/answer-or-guide
!git checkout -q {COMMIT} && git log -1 --oneline
!nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv
```
```python
# Cell 2: setup (Pillow pin, llama.cpp CUDA, verified GGUF, VizWiz val from the official server)
!python scripts/kaggle/kaggle_run.py setup
```
- llama.cpp: first tries the official prebuilt `llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz` + `cudart-…`
  (sha256 from the GitHub release). It accepts it only if `llama-server --list-devices` shows `CUDA0`.
  That build has real GPU code only for newer GPUs (sm_86/89/120). On a T4 (sm_75) it relies on PTX JIT, which
  needs a driver for CUDA ≥ 12.8. It was built on Ubuntu 24.04, so an older glibc on Kaggle can also stop it.
  If anything fails, the script **builds from source automatically** for the detected GPU:
  ```
  git clone --depth 1 --branch b13171 https://github.com/ggml-org/llama.cpp /tmp/aog/llama.cpp/src
  cmake -S /tmp/aog/llama.cpp/src -B /tmp/aog/llama.cpp/src/build -DCMAKE_BUILD_TYPE=Release \
        -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DGGML_NATIVE=OFF \
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_OPENSSL=OFF
  cmake --build /tmp/aog/llama.cpp/src/build --config Release --target llama-server -j $(nproc)
  ```
  (`75` = T4; use `60` for a P100). The CUDA toolkit (`nvcc`) and `cmake` must exist in the Kaggle image
  [VERIFY]. **Expected build time: ~10–30 min** for one architecture on Kaggle's CPUs. This is an estimate,
  not measured. The script prints the real time. Force this path with `setup --force-build`.
- Downloads: weights 1.3 GB, `val.zip` 3.49 GB from vizwiz.cs.colorado.edu (speed unknown [VERIFY]),
  plus extraction of 7,750 JPEGs. `val.zip` is deleted after extraction (`--keep-zip` keeps it). Peak disk
  use in `/tmp` is ~10 GB.

```python
# Cell 3: timing check on 20 pilot items x 3 conditions (prints latency + projection; no cache writes)
!python scripts/kaggle/kaggle_run.py time --n 20
```
Look at `projection 1500 items x 3 conditions: … h`. If it is above ~10 h, plan several sessions (step 4)
or a smaller split.

```python
# Cell 4: the actual run, resumable. Stops itself before the session limit; every item is cached as it finishes.
!python scripts/kaggle/kaggle_run.py run --split eval.json --max-hours 10.5
# pilot only:  !python scripts/kaggle/kaggle_run.py run --split pilot.json
```
```python
# Cell 5: package -> /kaggle/working/lfm_cache_<UTC stamp>.zip (cache JSONL + manifest.json; no images)
!python scripts/kaggle/kaggle_run.py package
```

## 3. Run it unattended
For the long run use **Save Version → "Save & Run All (Commit)"**. The notebook then runs in the
background, and `/kaggle/working` is saved as the version's output when it finishes [VERIFY]. Download
`lfm_cache_<stamp>.zip` from the version's **Output** tab.

## 4. If one session is not enough (resume)
Each finished item is already in the cache. In a new session/version: **Add Input → Your Work → the
previous notebook version's output**. Then, in Cell 4, add `--resume-from /kaggle/input/<name>/`. The
script finds the earlier `cache/` JSONL, validates it, and the runner skips everything already done.
Run Cell 2 again first, because `/tmp` is empty in a new session.

## 5. Merge into the local cache (on your PC)
```powershell
uv run python scripts/kaggle/merge_cache.py $HOME\Downloads\lfm_cache_<stamp>.zip --split eval.json --dry-run
uv run python scripts/kaggle/merge_cache.py $HOME\Downloads\lfm_cache_<stamp>.zip --split eval.json
```
The merge:
- checks every record against `src/cache.py` (fields, key, model id, effort `none`, known prompt version,
  `source=sync`, `cost_usd=0`, and ids inside the split);
- checks the manifest's weight sha256 and the preprocessed-input hashes against your local preprocessing;
- then appends only **successes for keys you do not already have**. It never overwrites a local answer and
  never prints model outputs. A second merge of the same file adds nothing.

## Troubleshooting
- `setup` cannot see `CUDA0` → the accelerator is not a GPU, or the driver is too old for the prebuilt.
  Re-run with `--force-build`.
- CMake cannot find CUDA → `export PATH=/usr/local/cuda/bin:$PATH` and re-run [VERIFY path].
- The runner aborts with `LlamaServerUnavailable` → check `logs/llama_server.log`.
- A session ended before `package` ran → the JSONL files are still in the saved
  `/kaggle/working/answer-or-guide/results/cache/lfm2.5-vl-1.6b/`. Merge that folder directly
  (`merge_cache.py <folder>`).
