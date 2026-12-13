"""Spend tracking, hard budget cap and cost math (Track B).

Three jobs:

1. **Configuration helpers** (repo root, `configs/models.yaml`, `configs/paths.yaml`, `VIZWIZ_ROOT`).
   They live here because this is the lowest-level module of the harness (no Anthropic import);
   `images`, `cache`, `models.claude`, `runner` and `batch` all import from it.
2. **Cost math** from API-returned usage and the per-model prices in `configs/models.yaml`.
   `usage.output_tokens` is already the inclusive billed total (thinking included), so thinking tokens
   are *never* added a second time.
3. **`results/spend.csv`** (committed, aggregate only, no item content) + the hard cap `MAX_USD`
   (env, default 120). `check(estimated_usd)` raises `BudgetExceeded` if
   `spent + reserved + estimated > MAX_USD`, where *reserved* = estimated cost of Message Batches that
   were submitted but whose results have not been logged yet (read from `results/batches/*.json`).
"""

from __future__ import annotations

import csv
import functools
import json
import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

DEFAULT_MAX_USD = 120.0

SPEND_COLUMNS = [
    "timestamp",
    "model",
    "condition",
    "effort",
    "n_items",
    "input_tokens",
    "output_tokens",
    "thinking_tokens",
    "cost_usd",
    "cumulative_usd",
    "source",
    "note",
]


# ---------------------------------------------------------------------------------------------
# Configuration helpers
# ---------------------------------------------------------------------------------------------
def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


_dotenv_loaded = False


def load_env() -> None:
    """Load `.env` from the repo root once (never overrides variables already set)."""
    global _dotenv_loaded
    if _dotenv_loaded:
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(repo_root() / ".env", override=False)
    except ImportError:  # pragma: no cover - python-dotenv is a declared dependency
        pass
    _dotenv_loaded = True


@functools.lru_cache(maxsize=None)
def _load_yaml(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_models_config(path: str | Path | None = None) -> dict[str, Any]:
    return _load_yaml(str(path or repo_root() / "configs" / "models.yaml"))


def load_paths_config(path: str | Path | None = None) -> dict[str, Any]:
    return _load_yaml(str(path or repo_root() / "configs" / "paths.yaml"))


def vizwiz_root() -> Path:
    load_env()
    env = os.environ.get("VIZWIZ_ROOT")
    return Path(env) if env else Path(load_paths_config()["data_root"])


def model_config(model_id: str, config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    cfg = config or load_models_config()
    try:
        return dict(cfg["models"][model_id])
    except KeyError as e:
        known = ", ".join(sorted(cfg.get("models", {})))
        raise KeyError(f"Unknown model id {model_id!r}. Known: {known}") from e


def max_tokens_for(effort: str | None, config: Mapping[str, Any] | None = None) -> int:
    cfg = config or load_models_config()
    table = cfg["defaults"]["max_tokens"]
    return int(table.get(effort or "low", table["low"]))


def effort_key(effort: str | None) -> str:
    """Effort as used in cache keys ("none" for models without an effort knob)."""
    return effort if effort else "none"


# ---------------------------------------------------------------------------------------------
# Cost math
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Prices:
    """USD per million tokens for one request (tier already resolved)."""

    input: float
    output: float
    cache_read: float = 0.0
    cache_write_5m: float = 0.0


def prices_for(
    pricing: Mapping[str, Any], *, batch: bool = False, prompt_tokens: int = 0
) -> Prices:
    """Resolve the price card for a request.

    `prompt_tokens` = input + cache-read + cache-write tokens; selects the long-context card where the
    model has one (Claude Haiku 5.5 above 100,000 prompt tokens). The Batch API discount (50%) applies to
    input and output; the pricing page says caching multipliers stack with it, so cache prices are halved
    for batch too.
    """
    card: Mapping[str, Any] = pricing
    lc = pricing.get("long_context")
    if lc and prompt_tokens > int(lc["threshold_prompt_tokens"]):
        card = lc
    cache_read = float(card.get("cache_read", 0.0))
    cache_write = float(card.get("cache_write_5m", 0.0))
    if batch:
        return Prices(
            input=float(card["batch_input"]),
            output=float(card["batch_output"]),
            cache_read=cache_read * 0.5,
            cache_write_5m=cache_write * 0.5,
        )
    return Prices(
        input=float(card["input"]),
        output=float(card["output"]),
        cache_read=cache_read,
        cache_write_5m=cache_write,
    )


def cost_usd(
    pricing: Mapping[str, Any],
    input_tokens: int,
    output_tokens: int,
    *,
    batch: bool = False,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
) -> float:
    """Cost of one request from API-reported usage.

    `output_tokens` must be `usage.output_tokens` (already includes thinking tokens).
    """
    prompt_tokens = input_tokens + cache_read_tokens + cache_write_tokens
    p = prices_for(pricing, batch=batch, prompt_tokens=prompt_tokens)
    return (
        input_tokens * p.input
        + output_tokens * p.output
        + cache_read_tokens * p.cache_read
        + cache_write_tokens * p.cache_write_5m
    ) / 1_000_000


def estimate_text_tokens(text: str | None, chars_per_token: float = 3.0) -> int:
    """Rough token count for budgeting only (no tokenizer, no network)."""
    if not text:
        return 0
    return int(math.ceil(len(text) / chars_per_token))


# ---------------------------------------------------------------------------------------------
# Budget + spend log
# ---------------------------------------------------------------------------------------------
class BudgetExceeded(RuntimeError):
    """Raised when a call or batch would push spend above MAX_USD."""


def max_usd_from_env() -> float:
    load_env()
    raw = os.environ.get("MAX_USD", "").strip()
    if not raw:
        return DEFAULT_MAX_USD
    try:
        value = float(raw)
    except ValueError as e:
        raise ValueError(f"MAX_USD must be a number, got {raw!r}") from e
    if value < 0:
        raise ValueError("MAX_USD must be >= 0")
    return value


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class SpendTracker:
    """Reads/writes `results/spend.csv` and enforces the hard cap."""

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        max_usd: float | None = None,
        batches_dir: str | Path | None = None,
    ) -> None:
        root = repo_root()
        self.path = Path(path) if path else root / "results" / "spend.csv"
        self.batches_dir = Path(batches_dir) if batches_dir else self.path.parent / "batches"
        self.max_usd = max_usd_from_env() if max_usd is None else float(max_usd)

    # -- reading -------------------------------------------------------------------------------
    def rows(self) -> list[dict[str, str]]:
        if not self.path.exists():
            return []
        with open(self.path, newline="", encoding="utf-8") as f:
            return [r for r in csv.DictReader(f) if r.get("cost_usd") not in (None, "")]

    def total_spent(self) -> float:
        return sum(float(r["cost_usd"]) for r in self.rows())

    def reserved(self) -> float:
        """Estimated cost of submitted batches whose real spend is not logged yet."""
        total = 0.0
        if not self.batches_dir.exists():
            return 0.0
        for meta_path in self.batches_dir.glob("*.json"):
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if meta.get("spend_logged") or meta.get("status") in {"create_failed", "abandoned"}:
                continue
            total += float(meta.get("estimated_cost_usd") or 0.0)
        return total

    def remaining(self) -> float:
        return self.max_usd - self.total_spent() - self.reserved()

    def has_note(self, note: str) -> bool:
        return any(r.get("note") == note for r in self.rows())

    # -- enforcing -----------------------------------------------------------------------------
    def check(self, estimated_usd: float, *, what: str = "this call") -> None:
        """Raise BudgetExceeded if `estimated_usd` would exceed the cap."""
        estimated_usd = max(0.0, float(estimated_usd))
        spent, reserved = self.total_spent(), self.reserved()
        if spent + reserved + estimated_usd > self.max_usd + 1e-12:
            raise BudgetExceeded(
                f"Refusing {what}: estimated ${estimated_usd:.4f} + spent ${spent:.4f} "
                f"+ reserved (open batches) ${reserved:.4f} > MAX_USD ${self.max_usd:.2f}"
            )

    # -- writing -------------------------------------------------------------------------------
    def log(
        self,
        *,
        model: str,
        condition: str,
        effort: str | None,
        n_items: int,
        input_tokens: int,
        output_tokens: int,
        thinking_tokens: int,
        cost_usd: float,
        source: str,
        note: str = "",
    ) -> dict[str, Any]:
        """Append one aggregate row (flush + fsync)."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        cumulative = self.total_spent() + float(cost_usd)
        row = {
            "timestamp": _now(),
            "model": model,
            "condition": condition,
            "effort": effort_key(effort),
            "n_items": int(n_items),
            "input_tokens": int(input_tokens),
            "output_tokens": int(output_tokens),
            "thinking_tokens": int(thinking_tokens),
            "cost_usd": f"{float(cost_usd):.6f}",
            "cumulative_usd": f"{cumulative:.6f}",
            "source": source,
            "note": note,
        }
        new_file = not self.path.exists() or self.path.stat().st_size == 0
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=SPEND_COLUMNS)
            if new_file:
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            os.fsync(f.fileno())
        return row

    def summary_by_model(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for r in self.rows():
            out[r["model"]] = out.get(r["model"], 0.0) + float(r["cost_usd"])
        return out


# Module-level convenience API (default tracker on results/spend.csv) -------------------------
def default_tracker() -> SpendTracker:
    return SpendTracker()


def remaining() -> float:
    return default_tracker().remaining()


def check(estimated_usd: float, *, what: str = "this call") -> None:
    default_tracker().check(estimated_usd, what=what)


def sum_usage(records: Iterable[Mapping[str, Any]]) -> dict[str, float]:
    """Totals over cache-style records (input/output/thinking tokens, cost)."""
    tot = {"n_items": 0, "input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0, "cost_usd": 0.0}
    for r in records:
        tot["n_items"] += 1
        tot["input_tokens"] += int(r.get("input_tokens") or 0)
        tot["output_tokens"] += int(r.get("output_tokens") or 0)
        tot["thinking_tokens"] += int(r.get("thinking_tokens") or 0)
        tot["cost_usd"] += float(r.get("cost_usd") or 0.0)
    return tot
