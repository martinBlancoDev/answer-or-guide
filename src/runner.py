"""Synchronous runner for the pilot + cost projection (Track B).

Examples
--------
    # 1) estimate only (no network, no API key needed)
    uv run python -m src.runner --split dev.json --limit 50 --dry-run
    # 2) real pilot calls (paid) - requires --confirm
    uv run python -m src.runner --split dev.json --limit 50 --confirm
    # 3) after the pilot: project full-run cost from cached token counts and apply the plan's cuts
    uv run python -m src.runner --project-costs

Per item: build prompt (Track C `src.prompts.build`, gives the prompt version needed for the cache key)
-> cache check (success = skip, never pay twice) -> `images.prepare` -> `client.generate`
-> `cache.put` -> spend log. Resumable (re-run the same command), logs to `logs/runner.log`, tqdm ETA.

Without `--confirm` (and without `--dry-run`) the runner prints the estimate and stops.
"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from src.cache import ResponseCache, make_record
from src.spend import (
    BudgetExceeded,
    SpendTracker,
    effort_key,
    estimate_text_tokens,
    load_models_config,
    model_config,
    prices_for,
    repo_root,
)

log = logging.getLogger("runner")

MODEL_CONDITIONS = ("C1_plain", "C2_abstain", "C3_guide")  # C4_router needs no new model calls (offline)
# Configuration problems that would fail every item: stop at once instead of continuing.
ABORT_ERRORS = {
    "AuthenticationError",
    "PermissionDeniedError",
    "NotFoundError",
    "CredentialsError",
    "LlamaServerUnavailable",  # local llama.cpp server down: abort instead of failing every item
}
MAX_CONSECUTIVE_ERRORS = 5


# =============================================================================================
# Inputs: splits, questions, images, prompts (Track A / C modules are imported lazily)
# =============================================================================================
def splits_dir() -> Path:
    return repo_root() / "data" / "splits"


def load_split(name: str) -> list[str]:
    path = Path(name)
    if not path.is_absolute() and not path.exists():
        path = splits_dir() / name
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path} (Track A writes data/splits/*.json)")
    qids = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(qids, list) or not all(isinstance(q, str) for q in qids):
        raise ValueError(f"{path} must be a JSON list of question_id strings")
    return qids


def split_len(name: str, fallback: int) -> tuple[int, str]:
    try:
        return len(load_split(name)), f"data/splits/{name}"
    except FileNotFoundError:
        return int(fallback), f"[ASSUMPTION] {name} missing -> n={fallback}"


def vqa_split_of(question_id: str) -> str:
    """'VizWiz_val_00000123' -> 'val' (contract: question_id = image filename stem)."""
    parts = question_id.split("_")
    return parts[1] if len(parts) >= 3 else "val"


def load_questions(qids: Sequence[str]) -> dict[str, str]:
    data = importlib.import_module("src.data")  # Track A
    out: dict[str, str] = {}
    for split in sorted({vqa_split_of(q) for q in qids}):
        df = data.load_vqa(split)
        out.update(dict(zip(df["question_id"].astype(str), df["question"].astype(str))))
    missing = [q for q in qids if q not in out]
    if missing:
        raise KeyError(f"{len(missing)} question_ids not found in VQA annotations, e.g. {missing[:3]}")
    return out


def default_image_path_fn() -> Callable[[str], Path]:
    data = importlib.import_module("src.data")
    return lambda qid: Path(data.image_path(qid))


def default_prompt_builder(version: str | None = None) -> Callable[[str, str], Any]:
    """Prompt builder for real runs; ``version`` None -> src.prompts.DEFAULT_VERSION."""
    prompts = importlib.import_module("src.prompts")  # Track C
    if version is None:
        return prompts.build
    prompts.load_prompts(version)  # fail fast if configs/prompts_<version>.yaml is missing/inconsistent
    return lambda condition, question: prompts.build(condition, question, version=version)


def make_client(model_id: str, effort: str | None, config: Mapping[str, Any]) -> Any:
    """Instantiate the client class named in configs/models.yaml (lazy import)."""
    mc = model_config(model_id, config)
    if mc.get("provider") == "anthropic":
        from src.models.claude import ClaudeClient

        return ClaudeClient(model_id, effort, config=config)
    module_name, _, cls_name = mc["client"].rpartition(".")
    try:
        cls = getattr(importlib.import_module(module_name), cls_name)
    except (ImportError, AttributeError) as e:
        raise RuntimeError(f"{model_id}: client {mc['client']} is not available yet ({e})") from e
    return cls(**(mc.get("client_kwargs") or {}))


def model_effort(model_id: str, override: str | None, config: Mapping[str, Any]) -> str | None:
    mc = model_config(model_id, config)
    if mc.get("provider") != "anthropic":
        return None
    return override or config["defaults"]["effort"]


# =============================================================================================
# Token statistics: measured (cache) or assumed (config `estimation`)
# =============================================================================================
@dataclass
class TokenStats:
    n: int
    input_tokens: float | None  # mean per item (None = unknown -> estimate from image + prompt)
    output_tokens: float  # mean per item, INCLUDING thinking (what is billed as output)
    thinking_tokens: float
    basis: str

    def per_item_cost(self, pricing: Mapping[str, Any], *, batch: bool, input_tokens: float | None = None) -> float:
        inp = self.input_tokens if input_tokens is None else input_tokens
        if inp is None:
            raise ValueError("input token estimate missing")
        p = prices_for(pricing, batch=batch, prompt_tokens=int(inp))
        return (inp * p.input + self.output_tokens * p.output) / 1_000_000


def measured_stats(
    cache: ResponseCache,
    model_id: str,
    condition: str,
    effort: str | None,
    *,
    prompt_version: str | None = None,
    min_n: int = 5,
) -> TokenStats | None:
    recs = [
        r
        for r in cache.successes(model_id, condition).values()
        if r.get("effort") == effort_key(effort) and (prompt_version is None or r.get("prompt_version") == prompt_version)
    ]
    if len(recs) < max(1, min_n):
        return None
    n = len(recs)
    return TokenStats(
        n=n,
        input_tokens=sum(int(r["input_tokens"]) for r in recs) / n,
        output_tokens=sum(int(r["output_tokens"]) for r in recs) / n,
        thinking_tokens=sum(int(r["thinking_tokens"]) for r in recs) / n,
        basis=f"measured (n={n} cached)",
    )


def assumed_stats(config: Mapping[str, Any], condition: str, effort: str | None) -> TokenStats:
    est = config["estimation"]
    visible = float(est["assumed_output_tokens"].get(condition, max(est["assumed_output_tokens"].values())))
    thinking = float(est["assumed_thinking_tokens"].get(effort or "low", 0)) if effort else 0.0
    return TokenStats(n=0, input_tokens=None, output_tokens=visible + thinking, thinking_tokens=thinking, basis="[ASSUMPTION]")


def stats_for(
    cache: ResponseCache,
    config: Mapping[str, Any],
    model_id: str,
    condition: str,
    effort: str | None,
    *,
    prompt_version: str | None = None,
) -> TokenStats:
    """Measured stats if enough cached data; for effort=high fall back to low x multiplier; else assumptions."""
    min_n = int(config["estimation"].get("min_measured_items", 5))
    st = measured_stats(cache, model_id, condition, effort, prompt_version=prompt_version, min_n=min_n)
    if st is not None:
        return st
    if effort == "high":
        low = measured_stats(cache, model_id, condition, "low", prompt_version=prompt_version, min_n=min_n)
        if low is not None:
            mult = float(config["estimation"]["high_effort_thinking_multiplier"])
            thinking = low.thinking_tokens * mult
            return TokenStats(
                n=low.n,
                input_tokens=low.input_tokens,
                output_tokens=(low.output_tokens - low.thinking_tokens) + thinking,
                thinking_tokens=thinking,
                basis=f"low-effort measured (n={low.n}), thinking x{mult:g} [ASSUMPTION]",
            )
    return assumed_stats(config, condition, effort)


def estimate_input_tokens(
    config: Mapping[str, Any],
    condition: str,
    qids: Sequence[str],
    *,
    questions: Mapping[str, str] | None,
    image_path_fn: Callable[[str], Path] | None,
    prompt_builder: Callable[[str, str], Any] | None,
) -> tuple[float, str]:
    """Mean input tokens per item = visual tokens (from image sizes) + prompt tokens + overhead."""
    from src.images import image_settings, predicted_visual_tokens, visual_tokens

    est = config["estimation"]
    cpt = float(est["text_chars_per_token"])
    overhead = int(est["request_overhead_tokens"])
    settings = image_settings(config)
    dw, dh = est["default_image_wh"]
    default_vt = visual_tokens(int(dw), int(dh), int(settings.get("patch_px", 28)))
    notes = []
    total, n_img_real, n_prompt_real = 0.0, 0, 0
    for qid in qids:
        vt = default_vt
        if image_path_fn is not None:
            try:
                vt = predicted_visual_tokens(image_path_fn(qid), settings)
                n_img_real += 1
            except (FileNotFoundError, OSError):
                pass
        text_tokens = None
        if prompt_builder is not None and questions is not None and qid in questions:
            try:
                spec = prompt_builder(condition, questions[qid])
                text_tokens = estimate_text_tokens(spec.user, cpt) + estimate_text_tokens(spec.system, cpt)
                n_prompt_real += 1
            except Exception:  # noqa: BLE001 - prompts module may be a draft
                text_tokens = None
        if text_tokens is None:
            text_tokens = int(math.ceil(float(est["assumed_prompt_chars"].get(condition, 2000)) / cpt))
        total += vt + text_tokens + overhead
    n = max(1, len(qids))
    notes.append(f"images: {n_img_real}/{len(qids)} real sizes" + ("" if n_img_real == len(qids) else f", rest {dw}x{dh} [ASSUMPTION]"))
    notes.append(f"prompts: {n_prompt_real}/{len(qids)} real" + ("" if n_prompt_real == len(qids) else ", rest assumed length [ASSUMPTION]"))
    notes.append(f"text tokens = chars/{cpt:g} + {overhead} overhead [ASSUMPTION]")
    return total / n, "; ".join(notes)


# =============================================================================================
# Dry-run / pre-run estimate
# =============================================================================================
@dataclass
class EstimateLine:
    model: str
    condition: str
    effort: str | None
    n_total: int
    n_cached: int
    n_todo: int
    input_per_item: float
    output_per_item: float
    thinking_per_item: float
    usd_per_item: float
    usd_total: float
    basis: str


def estimate_run(
    models: Sequence[str],
    conditions: Sequence[str],
    qids: Sequence[str],
    *,
    effort_override: str | None,
    config: Mapping[str, Any],
    cache: ResponseCache,
    questions: Mapping[str, str] | None,
    image_path_fn: Callable[[str], Path] | None,
    prompt_builder: Callable[[str, str], Any] | None,
    batch: bool = False,
) -> list[EstimateLine]:
    lines = []
    for model in models:
        mc = model_config(model, config)
        effort = model_effort(model, effort_override, config)
        for cond in conditions:
            cached = 0
            if prompt_builder is not None and questions is not None:
                for q in qids:
                    try:
                        version = prompt_builder(cond, questions[q]).version
                    except Exception:  # noqa: BLE001
                        break
                    if cache.has_success(model, cond, version, effort, q):
                        cached += 1
            todo_ids = list(qids)  # cost estimated on all items, scaled to the uncached count below
            st = stats_for(cache, config, model, cond, effort)
            inp = st.input_tokens
            basis = st.basis
            if inp is None:
                inp, note = estimate_input_tokens(
                    config, cond, todo_ids, questions=questions, image_path_fn=image_path_fn, prompt_builder=prompt_builder
                )
                basis = f"output {st.basis}; input: {note}"
            per = st.per_item_cost(mc["pricing"], batch=batch, input_tokens=inp)
            n_todo = len(qids) - cached
            lines.append(
                EstimateLine(model, cond, effort, len(qids), cached, n_todo, inp, st.output_tokens, st.thinking_tokens, per, per * n_todo, basis)
            )
    return lines


def print_estimate(lines: Sequence[EstimateLine], spend: SpendTracker, *, title: str, file=sys.stdout) -> float:
    print(f"\n=== {title} ===", file=file)
    hdr = f"{'model':<20}{'cond':<12}{'effort':<7}{'todo':>6}{'cached':>7}{'in/it':>8}{'out/it':>8}{'think':>7}{'$/item':>10}{'$ total':>10}"
    print(hdr, file=file)
    total = 0.0
    for ln in lines:
        total += ln.usd_total
        print(
            f"{ln.model:<20}{ln.condition:<12}{effort_key(ln.effort):<7}{ln.n_todo:>6}{ln.n_cached:>7}"
            f"{ln.input_per_item:>8.0f}{ln.output_per_item:>8.0f}{ln.thinking_per_item:>7.0f}"
            f"{ln.usd_per_item:>10.5f}{ln.usd_total:>10.4f}",
            file=file,
        )
    bases = sorted({ln.basis for ln in lines})
    print("basis:", file=file)
    for b in bases:
        print(f"  - {b}", file=file)
    spent, reserved = spend.total_spent(), spend.reserved()
    print(
        f"ESTIMATED total ${total:.4f} | spent ${spent:.4f} | reserved (open batches) ${reserved:.4f} | "
        f"remaining ${spend.remaining():.4f} of MAX_USD ${spend.max_usd:.2f}",
        file=file,
    )
    return total


# =============================================================================================
# The synchronous run loop
# =============================================================================================
@dataclass
class RunSummary:
    done: int = 0
    skipped_cached: int = 0
    errors: int = 0
    cost_usd: float = 0.0
    per_combo: dict[str, dict[str, float]] = field(default_factory=dict)
    aborted: str | None = None


def run(
    models: Sequence[str],
    conditions: Sequence[str],
    qids: Sequence[str],
    *,
    effort_override: str | None,
    config: Mapping[str, Any],
    cache: ResponseCache,
    spend: SpendTracker,
    questions: Mapping[str, str],
    image_path_fn: Callable[[str], Path],
    prompt_builder: Callable[[str, str], Any],
    prepare_fn: Callable[[Path], Path] | None = None,
    client_factory: Callable[[str, str | None], Any] | None = None,
    progress: bool = True,
) -> RunSummary:
    from src.images import prepare as default_prepare

    prepare_fn = prepare_fn or default_prepare
    client_factory = client_factory or (lambda m, e: make_client(m, e, config))
    summary = RunSummary()
    bar = None
    if progress:
        from tqdm import tqdm

        bar = tqdm(total=len(models) * len(conditions) * len(qids), desc="pilot", unit="call")
    try:
        for model in models:
            effort = model_effort(model, effort_override, config)
            client = client_factory(model, effort)
            is_paid = model_config(model, config).get("provider") == "anthropic"
            for cond in conditions:
                combo = f"{model}|{cond}|{effort_key(effort)}"
                stats = summary.per_combo.setdefault(combo, {"done": 0, "cached": 0, "errors": 0, "cost_usd": 0.0})
                consecutive_errors = 0
                for qid in qids:
                    if bar is not None:
                        bar.update(1)
                    spec = prompt_builder(cond, questions[qid])
                    if cache.has_success(model, cond, spec.version, effort, qid):
                        summary.skipped_cached += 1
                        stats["cached"] += 1
                        continue
                    try:
                        prepared = prepare_fn(image_path_fn(qid))
                        res = client.generate(str(prepared), spec.user, system=spec.system)
                    except BudgetExceeded:
                        raise
                    except Exception as exc:  # noqa: BLE001 - recorded as a failed (retryable) item
                        summary.errors += 1
                        stats["errors"] += 1
                        consecutive_errors += 1
                        err = f"{type(exc).__name__}: {exc}"
                        log.error("%s %s %s failed: %s", model, cond, qid, err)
                        cache.put(
                            make_record(
                                model=model, condition=cond, prompt_version=spec.version, effort=effort,
                                question_id=qid, source="sync", error=err[:2000],
                            )
                        )
                        if type(exc).__name__ in ABORT_ERRORS:
                            summary.aborted = f"{err} (configuration problem; not retrying other items)"
                            return summary
                        if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
                            summary.aborted = f"{consecutive_errors} consecutive errors, last: {err}"
                            return summary
                        continue
                    consecutive_errors = 0
                    raw = res.raw or {}
                    meta = {k: raw.get(k) for k in (
                        "stop_reason", "stop_details", "message_id", "request_id", "attempts", "visual_tokens",
                        "image_w", "image_h", "max_tokens", "wall_ms_incl_retries", "response_model",
                    ) if raw.get(k) is not None}
                    rec = make_record(
                        model=model, condition=cond, prompt_version=spec.version, effort=effort, question_id=qid,
                        text=res.text, input_tokens=res.input_tokens, output_tokens=res.output_tokens,
                        thinking_tokens=res.thinking_tokens, latency_ms=res.latency_ms, cost_usd=res.cost_usd,
                        source="sync", meta=meta,
                    )
                    cache.put(rec)  # cache first: a crash after this never re-pays the item
                    if is_paid:
                        spend.log(
                            model=model, condition=cond, effort=effort, n_items=1,
                            input_tokens=res.input_tokens, output_tokens=res.output_tokens,
                            thinking_tokens=res.thinking_tokens, cost_usd=res.cost_usd, source="sync",
                            note=f"pilot prompt={spec.version}",
                        )
                    summary.done += 1
                    summary.cost_usd += res.cost_usd
                    stats["done"] += 1
                    stats["cost_usd"] += res.cost_usd
                    log.info("%s %s %s ok in=%d out=%d think=%d $%.5f %.0fms", model, cond, qid,
                             res.input_tokens, res.output_tokens, res.thinking_tokens, res.cost_usd, res.latency_ms)
                    if bar is not None:
                        bar.set_postfix(cost=f"${summary.cost_usd:.3f}")
    except BudgetExceeded as exc:
        summary.aborted = str(exc)
        log.error("budget cap: %s", exc)
    finally:
        if bar is not None:
            bar.close()
    return summary


# =============================================================================================
# Cost projection + plan cuts (after the pilot)
# =============================================================================================
@dataclass
class ProjectionLine:
    part: str  # "full_run" | "ablation"
    model: str
    condition: str
    effort: str | None
    n_items: int
    usd_per_item: float
    usd_total: float
    basis: str


@dataclass
class Projection:
    lines: list[ProjectionLine]
    total_usd: float
    spent_usd: float
    max_usd: float
    applied_cuts: list[str]
    fits: bool
    n_sources: dict[str, str]


def project_costs(
    config: Mapping[str, Any],
    stats_lookup: Callable[[str, str, str | None], TokenStats],
    *,
    n_full: int,
    spent_usd: float,
    max_usd: float,
    default_input_tokens: float,
    n_sources: Mapping[str, str] | None = None,
) -> Projection:
    """Project full run (eval, C1-C3, batch prices) + RQ5 ablation; apply cuts in plan order until it fits."""
    plan = config["plan"]
    fr, ab = plan["full_run"], plan["ablation"]
    batch_fr = fr.get("pricing", "batch") == "batch"
    batch_ab = ab.get("pricing", "batch") == "batch"
    default_effort = config["defaults"]["effort"]
    n_per_model = {m: int(n_full) for m in fr["models"]}
    n_ablation = int(ab["n_items"])

    def per_item(model: str, cond: str, effort: str | None, batch: bool) -> tuple[float, str]:
        st = stats_lookup(model, cond, effort)
        inp = st.input_tokens if st.input_tokens is not None else default_input_tokens
        basis = st.basis if st.input_tokens is not None else f"{st.basis}; input {default_input_tokens:.0f} tok [ASSUMPTION]"
        return st.per_item_cost(model_config(model, config)["pricing"], batch=batch, input_tokens=inp), basis

    def compute() -> tuple[list[ProjectionLine], float]:
        lines: list[ProjectionLine] = []
        for m in fr["models"]:
            eff = model_effort(m, None, config)
            for c in fr["conditions"]:
                per, basis = per_item(m, c, eff, batch_fr)
                lines.append(ProjectionLine("full_run", m, c, eff, n_per_model[m], per, per * n_per_model[m], basis))
        for e in ab["efforts"]:
            reused = e == default_effort and ab.get("low_reuses_main_run", True) and ab["model"] in fr["models"]
            n = 0 if reused else n_ablation
            per, basis = per_item(ab["model"], ab["condition"], e, batch_ab)
            if reused:
                basis = "reused from main run (same cache key) -> $0 extra"
            lines.append(ProjectionLine("ablation", ab["model"], ab["condition"], e, n, per, per * n, basis))
        return lines, sum(ln.usd_total for ln in lines)

    applied: list[str] = []
    lines, total = compute()
    for cut in plan.get("cuts", []):
        if spent_usd + total <= max_usd:
            break
        if cut["target"] == "full_run":
            n_per_model[cut["model"]] = min(n_per_model[cut["model"]], int(cut["n_items"]))
        elif cut["target"] == "ablation":
            n_ablation = min(n_ablation, int(cut["n_items"]))
        else:
            raise ValueError(f"unknown cut target {cut['target']!r}")
        applied.append(cut["name"])
        lines, total = compute()
    return Projection(lines, total, spent_usd, max_usd, applied, spent_usd + total <= max_usd, dict(n_sources or {}))


def print_projection(p: Projection, file=sys.stdout) -> None:
    print("\n=== Projected cost of the remaining plan (full run at batch prices + RQ5 ablation) ===", file=file)
    for k, v in p.n_sources.items():
        print(f"  {k}: {v}", file=file)
    print(f"{'part':<10}{'model':<20}{'cond':<12}{'effort':<7}{'n':>6}{'$/item':>10}{'$ total':>10}  basis", file=file)
    for ln in p.lines:
        print(
            f"{ln.part:<10}{ln.model:<20}{ln.condition:<12}{effort_key(ln.effort):<7}{ln.n_items:>6}"
            f"{ln.usd_per_item:>10.5f}{ln.usd_total:>10.3f}  {ln.basis}",
            file=file,
        )
    print(f"projected ${p.total_usd:.2f} + already spent ${p.spent_usd:.2f} = ${p.total_usd + p.spent_usd:.2f} "
          f"vs MAX_USD ${p.max_usd:.2f}", file=file)
    if p.applied_cuts:
        print("CUTS APPLIED (in plan order): " + "; ".join(p.applied_cuts), file=file)
    else:
        print("No cuts needed.", file=file)
    if not p.fits:
        print("WARNING: does NOT fit under MAX_USD even after all planned cuts - decide with the user.", file=file)


def run_projection(config: Mapping[str, Any], cache: ResponseCache, spend: SpendTracker, *, prompt_version: str | None = None) -> Projection:
    plan = config["plan"]
    n_full, src_full = split_len(plan["full_run"]["split"], plan["full_run"]["n_items_fallback"])
    sources = {"full run items": src_full}
    ab = plan["ablation"]
    if ab.get("split"):
        n_ab, src_ab = split_len(ab["split"], ab["n_items"])
        sources["ablation items"] = src_ab + ("" if n_ab == int(ab["n_items"]) else f" (NOTE: file has {n_ab}, plan says {ab['n_items']})")
    for cut in plan.get("cuts", []):
        if cut.get("split"):
            n_cut, src_cut = split_len(cut["split"], cut["n_items"])
            sources[f"cut '{cut['name']}'"] = src_cut
            if n_cut != int(cut["n_items"]):
                sources[f"cut '{cut['name']}'"] += f" (NOTE: file has {n_cut} items, plan says {cut['n_items']})"
    est = config["estimation"]
    from src.images import visual_tokens

    dw, dh = est["default_image_wh"]
    default_in = visual_tokens(int(dw), int(dh)) + float(max(est["assumed_prompt_chars"].values())) / float(est["text_chars_per_token"]) + int(est["request_overhead_tokens"])
    p = project_costs(
        config,
        lambda m, c, e: stats_for(cache, config, m, c, e, prompt_version=prompt_version),
        n_full=n_full,
        spent_usd=spend.total_spent() + spend.reserved(),
        max_usd=spend.max_usd,
        default_input_tokens=default_in,
        n_sources=sources,
    )
    return p


# =============================================================================================
# CLI
# =============================================================================================
def setup_logging(name: str) -> Path:
    log_dir = repo_root() / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / f"{name}.log"
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    if not any(isinstance(h, logging.FileHandler) and Path(h.baseFilename) == path for h in root.handlers):
        fh = logging.FileHandler(path, encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        root.addHandler(fh)
        sh = logging.StreamHandler()
        sh.setLevel(logging.WARNING)
        sh.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        root.addHandler(sh)
    return path


def _select(qids: list[str], limit: int | None, sample: int | None, seed: int) -> list[str]:
    if sample:
        import random

        return random.Random(seed).sample(qids, min(sample, len(qids)))
    return qids[:limit] if limit else qids


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    cfg = load_models_config()
    claude_models = [m for m, c in cfg["models"].items() if c.get("provider") == "anthropic"]
    ap = argparse.ArgumentParser(description="Synchronous pilot runner (Track B)")
    ap.add_argument("--models", nargs="+", default=claude_models, help="model ids (default: the four Claude models)")
    ap.add_argument("--conditions", nargs="+", default=list(MODEL_CONDITIONS), choices=list(MODEL_CONDITIONS))
    ap.add_argument("--split", help="file in data/splits/ (e.g. dev.json)")
    ap.add_argument("--limit", type=int, help="first N items of the split")
    ap.add_argument("--sample", type=int, help="random N items of the split (seeded)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--effort", help="override effort for Claude models (e.g. high for the RQ5 mini-pilot)")
    ap.add_argument("--dry-run", action="store_true", help="estimate cost only; no network")
    ap.add_argument("--confirm", action="store_true", help="required for any real (paid) call")
    ap.add_argument("--project-costs", action="store_true", help="project full-run cost from cached pilot usage")
    ap.add_argument("--prompt-version", help="prompt version for real runs (configs/prompts_<v>.yaml; default src.prompts.DEFAULT_VERSION) and filter for --project-costs")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    log_path = setup_logging("runner")
    config = load_models_config()
    cache = ResponseCache()
    spend = SpendTracker()

    if args.project_costs:
        print_projection(run_projection(config, cache, spend, prompt_version=args.prompt_version))
        return 0

    if not args.split:
        print("--split is required (e.g. --split dev.json --limit 50)", file=sys.stderr)
        return 2
    for m in args.models:
        model_config(m, config)  # fail fast on unknown ids
    qids = _select(load_split(args.split), args.limit, args.sample, args.seed)

    # Optional collaborators: the dry run degrades gracefully if Track A/C modules are not there yet.
    questions = image_path_fn = prompt_builder = None
    missing = []
    try:
        questions = load_questions(qids)
        image_path_fn = default_image_path_fn()
    except Exception as e:  # noqa: BLE001
        missing.append(f"src.data ({type(e).__name__}: {e})")
    try:
        prompt_builder = default_prompt_builder(args.prompt_version)
    except Exception as e:  # noqa: BLE001
        missing.append(f"src.prompts ({type(e).__name__}: {e})")

    lines = estimate_run(
        args.models, args.conditions, qids, effort_override=args.effort, config=config, cache=cache,
        questions=questions, image_path_fn=image_path_fn, prompt_builder=prompt_builder, batch=False,
    )
    total = print_estimate(lines, spend, title=f"Estimate: {len(qids)} items x {len(args.models)} models x {len(args.conditions)} conditions (sync prices)")
    if missing:
        print("NOTE: not available yet -> assumptions used: " + "; ".join(missing))

    if args.dry_run:
        print("Dry run: nothing was sent.")
        return 0
    if not args.confirm:
        print("Not running: add --confirm to make the paid calls above (or --dry-run to only estimate).")
        return 0
    if missing:
        print("Cannot run: " + "; ".join(missing), file=sys.stderr)
        return 2
    try:
        spend.check(total, what="this pilot run (estimate)")
    except BudgetExceeded as e:
        print(f"ABORT: {e}", file=sys.stderr)
        return 3

    summary = run(
        args.models, args.conditions, qids, effort_override=args.effort, config=config, cache=cache, spend=spend,
        questions=questions, image_path_fn=image_path_fn, prompt_builder=prompt_builder,
    )
    print(f"\nDone: {summary.done} new, {summary.skipped_cached} cached, {summary.errors} errors, "
          f"cost this run ${summary.cost_usd:.4f}; remaining budget ${spend.remaining():.4f}. Log: {log_path}")
    for combo, st in summary.per_combo.items():
        print(f"  {combo}: done={st['done']:.0f} cached={st['cached']:.0f} errors={st['errors']:.0f} ${st['cost_usd']:.4f}")
    if summary.aborted:
        print(f"ABORTED: {summary.aborted}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
