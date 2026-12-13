# Track B — The Claude inference harness, explained for beginners

This note explains every concept used in `src/models/claude.py`, `src/images.py`, `src/cache.py`,
`src/spend.py`, `src/runner.py` and `src/batch.py`. The facts about prices and API limits come from the
Anthropic docs and are cited in `configs/models.yaml`. They were checked on 2026-12-13.

---

## 1. Tokens: the unit you pay for

A language model does not read characters. It reads **tokens**, which are chunks of text, often a word piece
like `"answer"` or `"ing"`. Every API call has:

- **input tokens**: everything you send (system prompt, question, image);
- **output tokens**: everything the model generates (the answer, plus hidden "thinking", see §3).

Prices are quoted **per million tokens (MTok)**. Example: Claude Sonnet 5.5 costs $2 per MTok of input and
$10 per MTok of output. A call with 1,500 input and 300 output tokens therefore costs
`1500 × 2/1e6 + 300 × 10/1e6 = $0.006`.

We never count tokens ourselves for billing. The API returns a `usage` object with the exact numbers, and
`src/spend.py::cost_usd` multiplies them by the prices in `configs/models.yaml`. Before a call (dry runs,
budget checks) we can only *estimate*. We guess `characters / 3` for text, which deliberately overestimates.
Every estimate is labelled `[ASSUMPTION]` in the output.

## 2. Image tokens

Claude cuts an image into **28 × 28-pixel patches**. Each patch is one *visual token*:

    visual_tokens(w, h) = ceil(w / 28) × ceil(h / 28)

A 1024 × 768 photo is `37 × 28 = 1036` tokens, billed like input text tokens. Cost grows with
**resolution**, not with how much is in the picture. That is why we downscale every image to a long edge of
1,024 px (`src/images.py::prepare`). The resulting ~1,000 tokens per image is cheap. It is also far below the
models' own limit (2,576 px / 4,784 tokens for Claude 4.7 and later models), so the API never resizes our
images again. Every model, including the local LFM2.5-VL, receives **exactly the same file**.

### Determinism and EXIF orientation (a design decision you should be able to defend)

`prepare` is *deterministic*: same input, same output bytes. It uses a fixed resize filter (LANCZOS), fixed
JPEG settings (quality 90, 4:2:0, baseline) and no metadata. It writes atomically (to a temp file, then
rename). It records its settings in `_settings.json` and refuses to mix files made with different settings.

Phone JPEGs often store the pixels "sideways" plus an **EXIF Orientation tag** that tells viewers to rotate the
picture for display. Rotation (ROT) is one of the quality flaws we study, so we must not silently "fix" it.
Our policy (`exif_orientation: ignore`) is:

- keep the **stored pixel grid**, and do not apply the tag;
- strip *all* metadata, so every decoder (the API, llama.cpp, a browser) sees identical pixels. This also removes
  GPS data, which helps privacy.

We checked this against the data (free, local, 2026-12-13) on the 1,500-item eval split:

- 131 images carry tag 6 ("rotate 90°"). All 131 are stored landscape.
- Among them, the crowd marked ROT as present for **64.9%**, against **13.5%** for images without a rotation tag.
  The mean number of ROT votes is 2.0 against 0.5.

So annotators mostly saw these images sideways, as stored, and labelled them as rotated. If we showed models the
EXIF-corrected version, about 85 eval images labelled ROT would look upright to the model. That would hide the
flaw and make the guidance metric unfair. A `transpose` policy exists for a sensitivity analysis. It writes to a
separate directory, so the two can never mix. Run `uv run python -m src.images audit --split eval.json` to
reproduce the counts.

## 3. Reasoning effort and thinking tokens

Modern Claude models can **think** before answering. They produce hidden reasoning tokens, then the visible
answer. On the four models we use, thinking is **adaptive**: the model decides how much to think. We control
it with one knob, `output_config.effort` (`low`, `medium`, `high`, `xhigh`, `max`).

- On Opus 5.5 and Fable 5.2, thinking cannot be turned off (sending `{"type": "disabled"}` returns an HTTP 400 error).
  Effort is the only control.
- We send `thinking: {"type": "adaptive"}` and `effort: "low"` to all four models, so the comparison is fair.
  RQ5 repeats Sonnet 5.5 at `effort: "high"`.
- **Thinking is billed as output tokens.** The API reports `usage.output_tokens`, which already *includes*
  thinking, plus a breakdown `usage.output_tokens_details.thinking_tokens`. We log the breakdown but never add
  it twice. A classic bug would be `cost = (output + thinking) × price`, which overcharges.
- Thinking also counts toward `max_tokens`, the hard cap on one response. If the cap is too small (say 512),
  the model can spend it all on thinking and return no answer (`stop_reason: "max_tokens"`). We use
  8,192 at low effort and 16,000 at high. You only pay for what is actually generated, not for the cap.

## 4. The Message Batches API

For the full runs we do not need answers immediately. The **Batches API** takes up to 100,000 requests (or
256 MB) in one upload, processes them asynchronously (usually within an hour, at most 24 h), and costs **50% less**.

Workflow in `src/batch.py`:

1. **Build** one request per item that is not already cached. Each request has a `custom_id`
   (`^[a-zA-Z0-9_-]{1,64}$`); we use the question id.
2. **Estimate** the cost, print it with the remaining budget, and **stop** unless `--confirm` is given.
3. **Create** the batch. If it is too big, it is split by count and size (each image is ~200 KB, so roughly
   1,000 requests fit in 85% of 256 MB). Before the call we write a `_pending_` file, and afterwards the
   metadata `results/batches/<id>.json`, so a crash never loses track of money committed.
4. **Poll** until `processing_status == "ended"`, and print an ETA (remaining ÷ observed rate).
5. **Download**. Results arrive in **any order**, so we match them by `custom_id`. Successes go into the cache with
   `source: "batch"`. `errored`, `canceled` and `expired` items are *not billed*: they become error records and
   are resent by the next `submit`.

## 5. Caching and idempotency ("never pay twice")

An operation is **idempotent** if running it twice has the same effect as running it once. Our runs are
idempotent because of the response cache (`results/cache/<model>/<condition>.jsonl`):

- the key is `model | condition | prompt_version | effort | question_id`;
- before any call we look the key up. A **success** means we skip the item. Only missing items and items whose
  records are all errors are (re)sent;
- the file is **append-only** (we never rewrite it), and every line is `flush`ed and `fsync`ed. A crash can
  only damage the line being written. On load, a broken last line is skipped, and the next write first adds the
  missing newline;
- **latest success wins** if a key has several records.

The order is: call, then **write the cache first**, then log the spend. A crash after the cache write never
re-pays that item.

## 6. Budget caps

`MAX_USD` (default 120, from `.env`) is a hard cap for *all* experiments together. `src/spend.py` keeps
`results/spend.csv` (one aggregate row per sync call or per batch, with no item content) and enforces:

    spent + reserved + estimated <= MAX_USD

- **spent** is the sum of the logged costs, computed from real API usage;
- **reserved** is the estimate × 1.25 for every batch that has been submitted but not yet downloaded. Its real cost
  is unknown until then, so we reserve it to avoid overcommitting;
- **estimated** is, before each sync call, the *worst case* (estimated input + `max_tokens` output). Before a
  batch, it is the expected cost × 1.25.

If the check fails, `BudgetExceeded` is raised and **nothing is sent**.

After the pilot, `python -m src.runner --project-costs` projects the remaining plan from the *measured* token
counts (thinking included). It applies the planned cuts in order until the plan fits:
(1) Fable 5.2 → 500 items, (2) Opus 5.5 → 500 items, (3) ablation → 100 items.

## 7. Retries with exponential backoff

APIs fail transiently: **429** (rate limited), **5xx** (server error), **529** (overloaded), and network errors.
The fix is to wait and retry, waiting longer each time:

    delay = min(60, 2 × 2^attempt) + random(0, 1)        # 2s, 4s, 8s, 16s, 32s (+ jitter)

- **Jitter** (the random part) stops many clients from retrying at the same instant.
- If the server sends `retry-after`, we wait at least that long.
- **Client errors are not retried** (400 bad request, 401/403 auth, 404). Retrying cannot fix them. A 429
  caused by the *organization spend limit* is not retried either.
- We disable the SDK's built-in retries (`max_retries=0`) so that every attempt is logged and the budget check
  runs before each attempt.

## 8. Things we deliberately do NOT send

- `temperature` / `top_p`: rejected (400) by these models.
- **Server-side `fallbacks`**: on a safety refusal the API would answer with a *different* model. That would
  contaminate a per-model comparison, and the Batches API rejects the parameter anyway. Refusals stay in the data
  (`record.meta.stop_reason == "refusal"`).
- **Prompt caching**: every request has a unique image, and our system prompt is too short to be cacheable.

---

## Interview questions and answers

**Q1. Your API returns `output_tokens = 400` and `thinking_tokens = 300`. What do you pay for?**
400 output tokens. `output_tokens` is the inclusive billed total, and `thinking_tokens` is just the part of it
spent on reasoning. Adding them (700) would overstate cost by 75%.

**Q2. How do you guarantee you never pay twice for the same item if the script crashes?**
Every result is written to an append-only, fsync'd JSONL cache keyed by
model/condition/prompt-version/effort/item *before* anything else happens. Every run checks the cache first and
skips successes. Batches exclude items already in an open batch, and their metadata is persisted so polling can
resume. Failed items are recorded as errors and are the only ones resent.

**Q3. Why downscale images to 1,024 px, and why does EXIF orientation matter for this study?**
Image cost scales with pixel area (one token per 28×28 patch), so downscaling cuts cost and makes every model
see the same input. EXIF orientation decides whether a photo looks rotated. ROT is a label we score against, so
we keep the stored pixels. The data showed that annotators flagged 65% of sideways-stored images as rotated,
against 13.5% of the others.

**Q4. What is exponential backoff with jitter, and which errors should not be retried?**
On transient errors (429, 5xx, overloaded, network) you wait `base × 2^attempt` plus a random jitter, honouring
`retry-after`, up to a maximum number of attempts. Do not retry errors that will fail again identically: 400 (bad
request), 401/403 (auth), 404, or a spend-limit 429.

**Q5. How would you keep a research project under a fixed API budget?**
Use a hard cap checked *before* each call, with a worst-case estimate. Reserve money for asynchronous batches
until their real usage is known. Log actual spend from API-reported usage. Run a small pilot to measure real
token counts, project the full plan from them, and decide the cuts up front, in a fixed order, so you do not
improvise under pressure.
