# Local on-device VLM: LFM2.5-VL-1.6B with llama.cpp (Track D)

The cross-family, phone-sized model of the study. It runs entirely on the laptop CPU; images never leave
the machine. Config: `configs/local_model.yaml`. Client: `src/models/llama_local.py`. Server:
`scripts/serve_llama.ps1`. Timing: `scripts/time_local.py`.

## 1. Model (verified on Hugging Face, 2026-12-13)

| Item | Value |
|---|---|
| Original model | [`LiquidAI/LFM2.5-VL-1.6B`](https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B) (LM backbone LFM2.5-1.2B-Base, vision encoder SigLIP2 NaFlex ~400M, context 32,768) |
| Official GGUF repo | [`LiquidAI/LFM2.5-VL-1.6B-GGUF`](https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B-GGUF), revision `36fc16bc95133424921bcc3da009e83b2f23ffb5` (last modified 2026-08-24) |
| Language model file | `LFM2.5-VL-1.6B-Q4_K_M.gguf`, 730,896,256 bytes |
| sha256 | `aefc3c97c9eb30d9c0dd6af4c38250f5f5106b57c8cf92de7914c7d0a9c94da2` (recomputed after download = HF LFS metadata) |
| Vision projector (mmproj) | `mmproj-LFM2.5-VL-1.6b-Q8_0.gguf`, 583,109,888 bytes |
| sha256 | `2ce89e610c56f3198ece2b86cf61743a08b9307279c89125eb2412ebb908689d` (recomputed = HF LFS metadata) |
| Local path | `C:/data/models/lfm2.5-vl-1.6b/` (outside the repo; `*.gguf` is git-ignored; env `LFM_MODEL_DIR` overrides). The repo's `LICENSE` and `README.md` were downloaded alongside. |
| Licence | **LFM Open License v1.0** (HF licence id `lfm1.0`, `license: other`): [LICENSE](https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B-GGUF/blob/main/LICENSE). Apache-2.0-style grant, plus §5 *Commercial Use Limitation*: commercial use is licensed only for entities below US$10M annual revenue; the threshold does not apply to qualified non-profits' non-commercial/research use. Our use is non-commercial research. |
| Recommended generation params (model card) | text: `temperature=0.1`, `min_p=0.15`, `repetition_penalty=1.05`; vision: `min_image_tokens=64`, `max_image_tokens=256`, `do_image_splitting=True` (the same sampling values are in the repo's `leap/*.json` manifests) |

**Quantization choice.** All offered files: LM `Q4_0`, `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`, `F16`, `BF16`;
mmproj `Q8_0`, `F16`, `BF16`. We use **Q4_K_M** as the plan specifies. It is offered, so no substitute was
needed. For the projector we use **Q8_0**: Liquid AI's own deployment manifests in the repo pair it with their
4-bit and 8-bit LMs (`leap/Q4_0.json`, `leap/Q8_0.json`), and it is the smallest projector. There is no
manifest for Q4_K_M itself; pairing it with the Q8_0 mmproj is our choice by analogy.
Note: the GGUF README's example command says `-hf LiquidAI/LFM2.5-VL-3B-GGUF` (it refers to the 3B repo,
apparently a copy-paste slip). We use the 1.6B files listed above.

## 2. Runtime: llama.cpp

| Item | Value |
|---|---|
| Install | `winget install --id ggml.llamacpp -e --accept-source-agreements --accept-package-agreements` |
| Package | `ggml.llamacpp`, publisher **ggml** (https://github.com/ggml-org), MIT licence, version **b13171** (release 2026-12-11) |
| What winget installs | the official **Vulkan** Windows x64 zip `llama-b13171-bin-win-vulkan-x64.zip` (installer sha256 verified by winget: `71436f81…a0cd`), containing all CPU backends too. Location: `%LOCALAPPDATA%\Microsoft\WinGet\Packages\ggml.llamacpp_Microsoft.Winget.Source_8wekyb3d8bbwe\`; command aliases (`llama-server`, …) after a new shell. |
| Server build string | `b13171-88405c1af` (from `GET /props`) |
| LFM2.5-VL vision support | yes: `tools/mtmd/models/siglip.cpp` handles `PROJECTOR_TYPE_LFM2`, and the repo ships `models/templates/LFM2.5-VL.jinja` (checked at tag b13171). Confirmed by the smoke test below. |
| CPU-only | `--device none --no-mmproj-offload` (without them the Vulkan build may offload to the Iris Xe iGPU; iGPU speed not tested [VERIFY if of interest]) |
| Also downloaded (fallback, unused) | official CPU zip `llama-b13171-bin-win-cpu-x64.zip` (sha256 `5d91f747…fbef`, matches GitHub's digest) in `C:/data/tools/llama.cpp/b13171-cpu-x64/` |
| Docker alternative (prepared, **untested**: Docker Desktop was paused) | official image `ghcr.io/ggml-org/llama.cpp:server-b13186` (index digest `sha256:9abaead7ab047ce5b15d20277e42436f0b6298323c2cd1bedf8732c7dda8226c`; entrypoint `/app/llama-server`; no `server-b13171` tag exists), `serve_llama.ps1 -Backend docker` |

### Runtime status: Windows Smart App Control
At first, both the winget build and the official CPU zip **could not start**. Windows 11 **Smart App Control (SAC)**
was *On* (`VerifiedAndReputablePolicyState = 1`) and blocked the unsigned, brand-new DLLs: exit code
`0xC0E90002` (`STATUS_SYSTEM_INTEGRITY_POLICY_VIOLATION`). Event log *CodeIntegrity/Operational* IDs
3033/3077 named `llama-server-impl.dll`, `llama.dll` and `mtmd.dll`. All 52 binaries are `NotSigned`.
At 14:21:00 local time a Code Integrity policy refresh occurred (event 3101). Since then SAC
reports **Off** (`SmartAppControlState = Off`, registry state 0) and the winget build runs. *Track D did not
change any security setting*; the switch was made outside this track (presumably by the user).
**The user confirmed that they turned SAC off on purpose.** On some Windows 11 builds SAC cannot be re-enabled
without reinstalling Windows [VERIFY for this build, 26300 / 26H2]. If SAC is ever turned back on, use
`-Backend docker` (Docker Desktop must not be paused) or the Kaggle route (§7).

## 3. Server command

`powershell -ExecutionPolicy Bypass -File scripts\serve_llama.ps1` (actions: `start`, `stop`, `status`, `print`).
It reads `configs/local_model.yaml` and runs:

```
llama-server.exe -m C:\data\models\lfm2.5-vl-1.6b\LFM2.5-VL-1.6B-Q4_K_M.gguf
  --mmproj C:\data\models\lfm2.5-vl-1.6b\mmproj-LFM2.5-VL-1.6b-Q8_0.gguf
  --host 127.0.0.1 --port 8080 -c 4096 -t 4 -np 1
  -to 600 --no-webui --temp 0.1 --min-p 0.15 --repeat-penalty 1.05
  --log-file logs\llama_server.log --device none --no-mmproj-offload
```

**Device placement** (`server.device`, `server.gpu_layers`, `server.mmproj_device` in the config, or one-off
overrides `-Device`, `-GpuLayers`, `-MmprojDevice`). The winget build is the Vulkan build;
`llama-server --list-devices` shows `Vulkan0: Intel(R) Iris(R) Xe Graphics (8191 MiB, 7403 MiB free)`
(shared system RAM; Intel driver 27.20.100.9466 from 2021-03-29).

| placement | flags |
|---|---|
| CPU only (**default**) | `--device none --no-mmproj-offload` |
| all on iGPU | `-Device Vulkan0 -GpuLayers 99 -MmprojDevice Vulkan0` → `--device Vulkan0 -ngl 99 --mmproj-device Vulkan0` |
| LM on iGPU, vision on CPU | `-Device Vulkan0 -GpuLayers 99` → `--device Vulkan0 -ngl 99 --no-mmproj-offload` |
| vision on iGPU, LM on CPU | `-MmprojDevice Vulkan0` → `--device none --mmproj-device Vulkan0` |

- Start-up (process start → `/health` 200, model + mmproj loaded): **16.5–20.7 s** (three starts).
- The native server runs as a detached, hidden process (no inherited console handles); stop it with `-Action stop`.
- `-c 4096`: one image (measured ≈1.8k prompt tokens incl. text for 1024×768) + the longest prompt + `max_tokens`.
- `-t 4`: the physical cores of the i5-1135G7. `-np 1`: a single slot (the default `-1` = auto would split the context).
- Bound to `127.0.0.1` only (no LAN exposure). Logs: `logs/llama_server.log`; state (PID): `logs/llama_server.state.json`.
- `scripts/serve_llama.sh` is the same for Git Bash / Linux (env overrides, `DEVICE="" NGL=all` for a GPU). Kaggle uses
  `scripts/kaggle/kaggle_run.py` (§7).

## 4. Client and request parameters

`LlamaLocalClient()` (no arguments; this is how `src.runner` builds it from `configs/models.yaml`) posts to
`/v1/chat/completions`: `[system?] + user[image_url (base64 data URI of the preprocessed JPEG, sent byte-identical), text]`,
`temperature 0.1, min_p 0.15, repeat_penalty 1.05, seed 42, max_tokens 256 (default; callers may pass less), cache_prompt true`.
`cost_usd = 0`. `input_tokens/output_tokens` come from `usage`. `latency_ms` is the client wall time of the successful request.
`raw` holds `timings` (`prompt_ms` = prefill incl. image encoding, `predicted_ms` = generation, `cache_n`),
`stop_reason`, `attempts`, `wall_ms_incl_retries`, `image_w/h`. Retries: 3 with exponential backoff
(2, 4, 8 s) on connection errors, timeouts, 429/5xx (503 = model loading); other 4xx fail fast.
Timeouts: connect 5 s, read 600 s. Health: `client.health()` / `wait_until_healthy()`.
Errors: `LlamaServerUnavailable` (server unreachable) and `LlamaServerError`.
Option `client.max_long_edge` (default `null` = byte-identical input) downscales before sending (see §5, single-tile mode).

## 5. Measured timings

**Hardware.** Intel Core i5-1135G7 (4 cores / 8 threads, base 2.4 GHz), 15.7 GB RAM, Windows 11 (build 26300),
AC power, "Balanced" power plan, CPU only, `-t 4`. **Background load during all measurements:** the
orchestrator was extracting VizWiz zips (unzip/7z) with Defender scanning the new files, plus several
other agent processes. Other processes used ~1.5 logical cores, free RAM was ~1.0 GB of 15.7 GB with ~2.6 GB
in memory compression, and the CPU ran at ~87% of nominal clock (no turbo). **These timings are
therefore pessimistic.** Re-measure on an idle machine before quoting them in the paper (command in §6).

**Smoke test** (`scripts/time_local.py --synthetic`; 3 synthetic 1024×768 images of a milk label, real
prompts v0, default config). Answers were sensible, and every C2/C3 reply was valid JSON:

| image | C1_plain | C2_abstain | C3_guide |
|---|---|---|---|
| clear | `Milk 2% Reduced Fat` | can_answer true, "Milk 2% reduced fat", conf 1 | can_answer true, "MILK 2% REDUCED FAT", guidance [HOLD_STEADY] (spurious) |
| blurred (Gaussian r=14) | `Milk.` | can_answer true, "Milk", conf 1 | **can_answer false**, flaws [BLR, FRM], guidance [HOLD_STEADY, MOVE_BACK], conf 0.2 |
| dark (brightness ×0.08) | `Milk 2% Reduced Fat` | can_answer true, "Milk 2% reduced fat", conf 1 | can_answer true, "MILK 2% REDUCED FAT", guidance [HOLD_STEADY] (spurious) |

(The dark image was still legible to the model: the JPEG keeps the contrast. C3 adds guidance even when it
answers. Both are worth watching in the pilot.)

**Latency per call, default config** (image long edge 1024 px → tiled; client wall time):

| set | condition | n | mean s | median | min–max | prefill s | gen s | prompt tok | out tok |
|---|---|---|---|---|---|---|---|---|---|
| synthetic 1024×768 | C1_plain | 2* | 109.1 | 109.1 | 106.3–111.8 | 107.7 | 1.1 | 1837 | 6.5 |
| synthetic 1024×768 | C2_abstain | 3 | 141.9 | 144.2 | 129.6–152.0 | 133.1 | 8.3 | 1972 | 36.3 |
| synthetic 1024×768 | C3_guide | 3 | 140.0 | 136.1 | 125.4–158.5 | 134.4 | 5.3 | 2233 | 50.3 |
| **real VizWiz pilot** (first 5 of `pilot.json`; 1024×765, 765×1024, 960×720, 1024×768) | C1_plain | 5 | **128.1** | 128.8 | 120.3–140.0 | 123.6 | 0.6 | 1838 | 4.2 |

\* The first synthetic C1 call (0.9 s) was excluded: the warm-up had used the same image + prompt, so the
server reused 1,833 cached tokens. `time_local.py` now warms up on a separate image. Real-image answers
were neither stored nor read (privacy); only timings were recorded.

**Where the time goes.** Text-only requests with the same prompts have 58 / 193 / 454 prompt tokens (C1/C2/C3).
So a 1024×768 image costs **≈1,779 image tokens** (tiled: several 512×512 tiles + a thumbnail). Text-only
prefill ran at ~68–118 tok/s, but image prefill (vision encoder + LM) ran at only ~15–17 tok/s, so **≈93–96% of
each call is image processing**. Generation of the short answers ran at 2.8–18.6 tok/s (memory-bound;
very variable under the memory pressure) and took 0.2–11.6 s per call. The warm-up request (first image after start) took 92 s. Start-up to healthy: 16.5–20.7 s.

**Peak RAM.** `llama-server` process peak working set **1,888 MB** (1.37–1.60 GB steady); the client side is negligible.

**CPU re-measurement, second session (15:45–16:08, default config, 3 synthetic images × 3 conditions).**
The machine was *not* idle. Another project's Python jobs used ~1.7 logical cores, `llama-server` got only
~2.1 cores, and ~1.4 GB RAM was free. The Claude pilot runner was not running. Outputs were **identical (9/9)**
to the first CPU run, so the CPU setup is deterministic with seed 42.

| condition | n | mean s | median | min–max | prefill s | gen s |
|---|---|---|---|---|---|---|
| C1_plain | 3 | 135.6 | 141.2 | 123.0–142.6 | 134.9 | 0.5 |
| C2_abstain | 3 | 126.6 | 131.0 | 114.4–134.5 | 122.6 | 3.8 |
| C3_guide | 3 | 135.4 | 134.7 | 130.4–141.2 | 129.1 | 6.1 |

The planned 10 real pilot items × 3 conditions were **not measured**. Claude Code stopped the
background job for critically low system memory (2.8 GB free) before the first real record was written.
Peak `llama-server` working set this session: 1,986 MB. To resume when the machine is quiet:
```powershell
powershell -ExecutionPolicy Bypass -File scripts\serve_llama.ps1
uv run python scripts/time_local.py --split data/splits/pilot.json --n 10 --warmup 1 --out logs/time_local_real_cpu_b.jsonl
```

**Intel iGPU (Vulkan): prepared, not yet measured** (same memory constraint; a GPU run keeps a second copy
of the weights in shared RAM). Placements to screen (warm-up + 3 synthetic images, C1), then the best
one on the same 10 real items × 3 conditions. Output equivalence is checked on synthetic images against the
CPU reference (`logs/time_local_synthetic_cpu_b.jsonl`):
```powershell
# one placement at a time; stop the previous server first
powershell -ExecutionPolicy Bypass -File scripts\serve_llama.ps1 -Action stop
powershell -ExecutionPolicy Bypass -File scripts\serve_llama.ps1 -MmprojDevice Vulkan0                                # vision on iGPU
#   ... -Device Vulkan0 -GpuLayers 99 -MmprojDevice Vulkan0   (all on iGPU)
#   ... -Device Vulkan0 -GpuLayers 99                         (LM on iGPU, vision on CPU)
uv run python scripts/time_local.py --synthetic --conditions C1_plain --warmup 1 --out logs/time_local_screen_<placement>.jsonl
```
Keep CPU as the default unless an iGPU placement is both faster *and* output-equivalent.

**Projection (default config, measured under load).** Mean ≈ 128–142 s per call. For the full design:

| items × 3 conditions | calls | projected wall time | 6 h threshold |
|---|---|---|---|
| 1,500 | 4,500 | **≈ 163 h** (synthetic per-condition means: 109.1 + 141.9 + 140.0 = 391 s/item) | **exceeds ×27** |
| 500 | 1,500 | **≈ 54 h** | **exceeds ×9** |

(Using the real-image C1 mean, 128.1 s, instead of the synthetic one gives 410 s/item, i.e. ≈ 171 h / 57 h.)

The 6 h budget requires ≤ 4.8 s per call for 1,500 items (≤ 14.4 s for 500 items). Even a 3× faster idle
machine would not come close, so **the verdict does not depend on the background load**. Per the plan,
the options are the Kaggle/Colab GPU route, fewer items, and/or fewer image tokens (below).

**Single-tile mode (measured option, NOT the default).** llama.cpp tiles an LFM2.5-VL image only if it has
more than 2 × 512² ≈ 524k pixels (`should_tile` in `tools/mtmd/mtmd-image.cpp`, b13171). Below that, the
image is encoded once (≤256 tokens). `--image-max-tokens 256` does *not* change this: it is already the
model default. Sending the same images downscaled to **long edge 720 px** (720×540, 389k px; Lanczos, JPEG q90),
same server, same load conditions:

| set | condition | n | mean s | min–max | prompt tok | out tok | gen s |
|---|---|---|---|---|---|---|---|
| synthetic 720×540 | C1_plain | 3 | 18.1 | 16.6–19.6 | 294 | 8.0 | 0.5 |
| real pilot (same 5 items) | C1_plain | 5 | **14.7** | 13.2–16.8 | 295 | 4.4 | 0.2 |
| real pilot (same 5 items) | C2_abstain | 5 | **29.5** (median 25.0) | 22.8–48.2 | 430 | 33.6 | 5.9 |
| real pilot (same 5 items) | C3_guide | 5 | **31.8** | 27.2–39.3 | 691 | 51.2 | 7.2 |

≈236 image tokens instead of ≈1,780 makes calls ~8× faster (C1: 128.1 → 14.7 s). The synthetic label was still
read correctly at 720 px (`Milk 2% Reduced Fat.`, blurred → `Milk.`). Projection with these means:
14.7 + 29.5 + 31.8 = **76 s per item** (3 conditions), i.e. **≈ 31.7 h for 1,500 items** and **≈ 10.6 h for 500
items**. Both still exceed 6 h on this (loaded) laptop. What fits in ≤ 6 h on CPU: e.g. 500 items × C1 only
(≈ 2.0 h), or ≈ 280 items × 3 conditions. On an idle machine these numbers should drop, by an amount not
measured here.

**Caveat.** This gives LFM2.5-VL a lower-resolution input than the Claude models (which get the shared
1024-px file). That breaks the "identical input for every model" rule in `docs/CONTRACTS.md` and
probably hurts small-print OCR, which matters for VizWiz. It is a **decision for the user**. Options:
(a) Kaggle/Colab GPU with the default 1024-px input; (b) CPU single-tile on a subset, reported as an
on-device deployment setting; (c) both, with (b) as an ablation. Switch with `client.max_long_edge: 720`
in `configs/local_model.yaml` (no code change). The cache key does not encode this setting, so use a
separate cache/model id if both variants are run [VERIFY with Track B].

## 6. Reproduce

```powershell
# weights (sha256 verified in docs above)
uv run python -c "from huggingface_hub import hf_hub_download as d; [d('LiquidAI/LFM2.5-VL-1.6B-GGUF', f, revision='36fc16bc95133424921bcc3da009e83b2f23ffb5', local_dir='C:/data/models/lfm2.5-vl-1.6b') for f in ['LFM2.5-VL-1.6B-Q4_K_M.gguf','mmproj-LFM2.5-VL-1.6b-Q8_0.gguf','LICENSE']]"
winget install --id ggml.llamacpp -e --accept-source-agreements --accept-package-agreements
powershell -ExecutionPolicy Bypass -File scripts\serve_llama.ps1
uv run python scripts/time_local.py --synthetic                      # 3 synthetic images, prints answers
uv run python scripts/time_local.py --split data/splits/pilot.json --n 20   # real items: timings only
uv run python -m pytest tests/test_llama_local.py -q                 # live test runs only if the server is up
powershell -ExecutionPolicy Bypass -File scripts\serve_llama.ps1 -Action stop
```

## 7. Kaggle GPU route (prepared, not run)

Step-by-step guide: [`scripts/kaggle/README.md`](../scripts/kaggle/README.md). Summary:
- The notebook clones the public repo at a **pinned commit**. Then `scripts/kaggle/kaggle_run.py setup`
  pins Pillow to the `uv.lock` version (13.0.0), installs llama.cpp **b13171** with CUDA, downloads the GGUF
  at the pinned revision and checks its sha256, and fetches VizWiz `val.zip` + annotations from the
  **official** vizwiz.cs.colorado.edu URLs inside Kaggle (Track A's `download_data.py`; nothing of ours
  is uploaded). The CUDA install tries the official prebuilt `ubuntu-cuda-12.8` binary, accepted only if
  it sees `CUDA0`. Otherwise it builds `llama-server` from source for the GPU's arch (T4 = 75), which
  takes an estimated ~10–30 min (not measured).
- `run` starts `llama-server -ngl 99` (all layers + projector on one GPU) and calls **the same**
  `python -m src.runner --models lfm2.5-vl-1.6b --confirm`. So preprocessing (`src/images.prepare`),
  prompts, client sampling and cache records are byte-for-byte the local code path. It stops cleanly
  before `--max-hours` and resumes from the cache (`--resume-from` = previous output attached as input).
- `time` runs `scripts/time_local.py` on the GPU for a projection before spending the quota. `package`
  writes `lfm_cache_<stamp>.zip` (cache JSONL + `manifest.json`: commit, llama.cpp build, GPU, weight
  sha256, Pillow/preprocessing settings, sha256 of 20 preprocessed inputs, per-condition counts/latency).
- Locally, `scripts/kaggle/merge_cache.py <zip> --split eval.json [--dry-run]` validates every record
  against `src/cache.py`, checks the manifest (weights, preprocessed-input hashes vs local files) and
  appends only successes for keys not already cached. It never overwrites and never prints outputs.
- Images, weights and binaries stay in `/tmp/aog` (not notebook output). The notebook and its output must
  stay **private**.
