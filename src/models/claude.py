"""Claude client implementing `VLMClient.generate` (Track B).

One call = one (already preprocessed) image + one text prompt, sent with the official `anthropic` SDK:

    client.messages.create(
        model=<model_id>, max_tokens=<cap>, system=<optional>,
        thinking={"type": "adaptive"},                 # same thinking mode for all four models
        output_config={"effort": "low"},               # the only knob we vary (RQ5: "high")
        messages=[{"role": "user", "content": [<base64 image block>, <text block>]}],
    )

* Cost is computed from the usage the API returns and the prices in `configs/models.yaml`.
  `usage.output_tokens` already includes thinking; `usage.output_tokens_details.thinking_tokens` is logged
  separately but never added again.
* Retries with exponential backoff (+ jitter, honouring `retry-after`) on 429, 5xx, 529 overloaded and
  connection errors. The SDK's own retries are disabled (`max_retries=0`) so every attempt is visible and the
  budget guard runs before each attempt. Spend-limit 429s (org spend limit reached) are NOT retried.
* Budget guard: before every attempt, the worst-case cost (estimated input + `max_tokens` output) is checked
  against `MAX_USD` via `src.spend`; if it does not fit, `BudgetExceeded` is raised and nothing is sent.
* Never calls the network at import or construction time; the SDK client is created lazily on first use (tests
  inject a fake client).
"""

from __future__ import annotations

import base64
import logging
import random
import time
from pathlib import Path
from typing import Any, Callable, Mapping

from src.images import image_info
from src.models.base import GenerationResult
from src.spend import (
    SpendTracker,
    cost_usd,
    estimate_text_tokens,
    load_env,
    load_models_config,
    max_tokens_for,
    model_config,
    prices_for,
)

log = logging.getLogger(__name__)

_MEDIA_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".gif": "image/gif", ".webp": "image/webp"}


def _get(obj: Any, name: str, default: Any = None) -> Any:
    """Attribute-or-key access (SDK pydantic objects, dicts, SimpleNamespace fakes)."""
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def usage_numbers(usage: Any) -> dict[str, int]:
    """Normalise a `usage` object into plain ints (thinking = output_tokens_details.thinking_tokens or 0)."""
    details = _get(usage, "output_tokens_details")
    return {
        "input_tokens": int(_get(usage, "input_tokens", 0) or 0),
        "output_tokens": int(_get(usage, "output_tokens", 0) or 0),
        "thinking_tokens": int(_get(details, "thinking_tokens", 0) or 0),
        "cache_read_input_tokens": int(_get(usage, "cache_read_input_tokens", 0) or 0),
        "cache_creation_input_tokens": int(_get(usage, "cache_creation_input_tokens", 0) or 0),
    }


def message_text(message: Any) -> str:
    """Concatenate visible `text` blocks (thinking blocks are skipped; read by type, never by position)."""
    parts = []
    for block in _get(message, "content", None) or []:
        if _get(block, "type") == "text":
            parts.append(_get(block, "text", "") or "")
    return "".join(parts)


def is_retryable(exc: BaseException) -> bool:
    import anthropic

    for name in ("EnforcedSpendLimitReachedError", "ContractSpendLimitReachedError"):
        cls = getattr(anthropic, name, None)
        if cls is not None and isinstance(exc, cls):
            return False  # the organisation's spend limit: waiting will not help
    if isinstance(exc, anthropic.RateLimitError):
        return True
    if isinstance(exc, anthropic.APIConnectionError):  # includes APITimeoutError
        return True
    if isinstance(exc, anthropic.APIStatusError):
        code = int(getattr(exc, "status_code", 0) or 0)
        return code in (408, 409, 429) or code >= 500  # 500/502/503/504/529 overloaded
    return False


def _retry_after_seconds(exc: BaseException) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    raw = headers.get("retry-after")
    try:
        return float(raw) if raw is not None else None
    except (TypeError, ValueError):
        return None


class ClaudeClient:
    """`VLMClient` for the Anthropic Messages API."""

    def __init__(
        self,
        model_id: str,
        effort: str | None = None,
        *,
        client: Any = None,
        config: Mapping[str, Any] | None = None,
        spend: SpendTracker | None = None,
        max_tokens: int | None = None,
        budget_guard: bool = True,
        sleep: Callable[[float], None] = time.sleep,
        rng: random.Random | None = None,
    ) -> None:
        self.config = config or load_models_config()
        self.model_id = model_id
        self.model_cfg = model_config(model_id, self.config)
        if self.model_cfg.get("provider") != "anthropic":
            raise ValueError(f"{model_id} is not an Anthropic model (provider={self.model_cfg.get('provider')})")
        defaults = self.config["defaults"]
        self.effort = effort or defaults["effort"]
        levels = self.model_cfg.get("effort_levels") or []
        if levels and self.effort not in levels:
            raise ValueError(f"effort {self.effort!r} not supported by {model_id} (supported: {levels})")
        self.max_tokens = int(max_tokens or max_tokens_for(self.effort, self.config))
        self.thinking = defaults.get("thinking", "adaptive")
        self.retry = dict(self.config.get("retry", {}))
        self.images_cfg = dict(self.config.get("images", {}))
        self.estimation = dict(self.config.get("estimation", {}))
        self._client = client
        self._spend = spend
        self.budget_guard = budget_guard
        self._sleep = sleep
        self._rng = rng or random.Random()

    # -- lazy collaborators --------------------------------------------------------------------
    @property
    def client(self) -> Any:
        if self._client is None:
            load_env()
            import anthropic

            self._client = anthropic.Anthropic(
                max_retries=0, timeout=float(self.config["defaults"].get("request_timeout_s", 600))
            )
        return self._client

    @property
    def spend(self) -> SpendTracker:
        if self._spend is None:
            self._spend = SpendTracker()
        return self._spend

    # -- request building (shared with src.batch) ---------------------------------------------
    def image_block(self, image_path: str | Path) -> dict[str, Any]:
        path = Path(image_path)
        media_type = _MEDIA_TYPES.get(path.suffix.lower())
        if media_type is None:
            raise ValueError(f"Unsupported image type {path.suffix!r} (expected one of {sorted(_MEDIA_TYPES)})")
        data = base64.standard_b64encode(path.read_bytes()).decode("ascii")
        limit = int(self.images_cfg.get("api_max_image_bytes_base64", 10_000_000))
        if len(data) > limit:
            raise ValueError(f"{path.name}: base64 size {len(data)} exceeds the per-image API limit {limit}")
        block: dict[str, Any] = {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}}
        if self.config["defaults"].get("oversized_image_error"):
            block["transformations"] = {"oversized_image": "error"}
        return block

    def build_params(
        self,
        image_path: str | Path,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Messages API parameters for one item (image first, then the text, as the Vision docs recommend)."""
        params: dict[str, Any] = {
            "model": self.model_id,
            "max_tokens": int(max_tokens or self.max_tokens),
            "messages": [
                {"role": "user", "content": [self.image_block(image_path), {"type": "text", "text": prompt}]}
            ],
            "output_config": {"effort": self.effort},
        }
        if self.thinking == "adaptive":
            params["thinking"] = {"type": "adaptive"}
        if system:
            params["system"] = system
        return params

    # -- estimation (budget guard) -------------------------------------------------------------
    def estimate_input_tokens(self, image_path: str | Path, prompt: str, system: str | None = None) -> int:
        cpt = float(self.estimation.get("text_chars_per_token", 3.0))
        overhead = int(self.estimation.get("request_overhead_tokens", 30))
        info = image_info(image_path, int(self.images_cfg.get("patch_px", 28)))
        return info.visual_tokens + estimate_text_tokens(prompt, cpt) + estimate_text_tokens(system, cpt) + overhead

    def worst_case_cost(self, est_input_tokens: int, max_tokens: int | None = None, *, batch: bool = False) -> float:
        p = prices_for(self.model_cfg["pricing"], batch=batch, prompt_tokens=est_input_tokens)
        return (est_input_tokens * p.input + int(max_tokens or self.max_tokens) * p.output) / 1_000_000

    # -- response parsing (shared with src.batch) ---------------------------------------------
    def result_from_message(
        self,
        message: Any,
        *,
        latency_ms: float,
        batch: bool,
        extra_raw: Mapping[str, Any] | None = None,
    ) -> GenerationResult:
        u = usage_numbers(_get(message, "usage"))
        cost = cost_usd(
            self.model_cfg["pricing"],
            u["input_tokens"],
            u["output_tokens"],
            batch=batch,
            cache_read_tokens=u["cache_read_input_tokens"],
            cache_write_tokens=u["cache_creation_input_tokens"],
        )
        stop_reason = _get(message, "stop_reason")
        stop_details = _get(message, "stop_details")
        if stop_details is not None and not isinstance(stop_details, (dict, str)):
            stop_details = {k: _get(stop_details, k) for k in ("type", "category", "explanation")}
        raw = {
            "message_id": _get(message, "id"),
            "response_model": _get(message, "model"),
            "stop_reason": stop_reason,
            "stop_details": stop_details,
            "usage": u,
            "request_id": getattr(message, "_request_id", None),
            "effort": self.effort,
            "pricing": "batch" if batch else "sync",
        }
        if extra_raw:
            raw.update(extra_raw)
        if stop_reason == "max_tokens":
            log.warning("%s hit max_tokens (%s) - output truncated", self.model_id, raw.get("max_tokens"))
        if stop_reason == "refusal":
            log.warning("%s refused (stop_details=%s)", self.model_id, stop_details)
        return GenerationResult(
            text=message_text(message),
            input_tokens=u["input_tokens"],
            output_tokens=u["output_tokens"],
            latency_ms=float(latency_ms),
            cost_usd=cost,
            model=self.model_id,
            thinking_tokens=u["thinking_tokens"],
            raw=raw,
        )

    # -- the call ------------------------------------------------------------------------------
    def _backoff(self, attempt: int, exc: BaseException) -> float:
        base = float(self.retry.get("base_delay_s", 2.0))
        cap = float(self.retry.get("max_delay_s", 60.0))
        jitter = float(self.retry.get("jitter_s", 1.0))
        delay = min(cap, base * (2**attempt)) + self._rng.uniform(0, jitter)
        if self.retry.get("respect_retry_after", True):
            ra = _retry_after_seconds(exc)
            if ra is not None:
                delay = max(delay, min(ra, 5 * cap))
        return delay

    def generate(
        self,
        image_path: str,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int | None = None,
    ) -> GenerationResult:
        """Send one image + prompt. `max_tokens=None` uses the config cap for this effort (thinking needs room)."""
        cap = int(max_tokens or self.max_tokens)
        params = self.build_params(image_path, prompt, system=system, max_tokens=cap)
        info = image_info(image_path, int(self.images_cfg.get("patch_px", 28)))
        est_input = self.estimate_input_tokens(image_path, prompt, system)
        worst = self.worst_case_cost(est_input, cap)
        max_attempts = int(self.retry.get("max_attempts", 6))
        t_total = time.perf_counter()
        last_exc: BaseException | None = None
        for attempt in range(max_attempts):
            if self.budget_guard:
                self.spend.check(worst, what=f"{self.model_id} call (worst case)")
            t0 = time.perf_counter()
            try:
                message = self.client.messages.create(**params)
            except Exception as exc:  # noqa: BLE001 - classified below
                last_exc = exc
                if not is_retryable(exc) or attempt == max_attempts - 1:
                    raise
                delay = self._backoff(attempt, exc)
                log.warning(
                    "%s attempt %d/%d failed (%s: %s); retrying in %.1fs",
                    self.model_id, attempt + 1, max_attempts, type(exc).__name__, exc, delay,
                )
                self._sleep(delay)
                continue
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return self.result_from_message(
                message,
                latency_ms=latency_ms,
                batch=False,
                extra_raw={
                    "attempts": attempt + 1,
                    "wall_ms_incl_retries": (time.perf_counter() - t_total) * 1000.0,
                    "visual_tokens": info.visual_tokens,
                    "image_w": info.width,
                    "image_h": info.height,
                    "max_tokens": cap,
                    "est_input_tokens": est_input,
                },
            )
        raise RuntimeError(f"unreachable: retries exhausted ({last_exc!r})")  # pragma: no cover
