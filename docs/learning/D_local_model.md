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


## 8. Integrated GPUs, Vulkan and "where does each part run?"
Most laptops have an **integrated GPU (iGPU)**. Here it is the Intel Iris Xe: 80 small compute units that share
the system RAM with the CPU (no separate video memory). llama.cpp can use it through **Vulkan**, a
cross-vendor GPU API (Windows/Linux, Intel/AMD/NVIDIA). The winget package is the Vulkan build, and
`llama-server --list-devices` shows it as `Vulkan0`.

A VLM has two parts that can be placed independently:
- `--device Vulkan0 -ngl 99` puts the **language model's layers** on the GPU (`-ngl` = number of layers;
  99 means "all").
- `--mmproj-device Vulkan0` puts the **vision encoder + projector** on the GPU. `--no-mmproj-offload` keeps
  it on the CPU.

Because image encoding dominated our CPU time (§6), the placement of the vision encoder matters most. Two
cautions: (1) different hardware computes floating-point results in a different order, so outputs can
change slightly even with the same seed. Always compare outputs, not just speed. (2) Old GPU drivers can
have bugs that produce garbage silently.

## 9. CUDA builds, GPU architectures and PTX (for the Kaggle route)
NVIDIA GPUs have a **compute capability** (T4 = 7.5, P100 = 6.0). A CUDA program contains either real
machine code for specific architectures (`sm_75`, "SASS") or a portable intermediate code (**PTX**) that
the driver **JIT-compiles** at first use. The official llama.cpp Linux CUDA binary (b13171) ships real code
for newer GPUs and only PTX for a T4. PTX from CUDA 12.8 needs a recent enough driver, and the binary was
built on a newer Ubuntu (glibc). Hence the Kaggle script's fallback: build `llama-server` from source with
`-DCMAKE_CUDA_ARCHITECTURES=75` (just the GPU you have, which keeps the build shorter).

## 10. Reproducibility across machines, and safe merging of results
Running one arm of an experiment on another machine (Kaggle) is fine *if the inputs and code are provably
the same*:
- **Pin everything**: the repo commit, the llama.cpp tag, the GGUF revision + sha256, the sampling
  parameters, and even the **Pillow version**. JPEG encoding is library code, so a different Pillow can produce
  different bytes for the "same" preprocessing.
- **Prove it**: the Kaggle manifest stores the sha256 of 20 preprocessed inputs. Locally the merge
  recomputes them. Hashes reveal nothing about the private image, but differ if a single byte differs.
- **Merge idempotently**: a record's key (`model|condition|prompt_version|effort|question_id`) identifies
  it. The merge validates the schema, never overwrites an existing answer, and adds nothing the second
  time. That makes it safe to re-run after a partial download.
- **Privacy**: download the public dataset inside the cloud notebook from the official source instead of
  uploading your copy. Keep raw images out of the saved outputs, and keep model outputs private.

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

**Q6. Part of your experiment runs on a free cloud GPU (Kaggle) and part on your laptop. How do you make sure the results are comparable?**
A: Treat the cloud run as the same pipeline on different hardware. Clone the code at a pinned commit and run
the same runner, prompts and client. Download the public dataset inside the notebook from the official
source, so private copies are never uploaded. Pin the model revision + sha256 and the inference-engine
version, and even the image library version, because JPEG bytes depend on it. Record a manifest (commit, GPU,
build, sha256 of a sample of the preprocessed inputs), validate every result record against the cache
schema before merging, and merge idempotently without overwriting. Report that a different backend
(CUDA vs CPU) can change outputs slightly, and quantify it on a small overlap set.
