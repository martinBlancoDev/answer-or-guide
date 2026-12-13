"""Common interface for every vision-language model used in the study.

All clients (Claude via the Anthropic API, LFM2.5-VL via a local llama.cpp server)
implement ``VLMClient.generate`` and return a ``GenerationResult`` so the runner,
cache and spend tracker can treat them uniformly.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass
class GenerationResult:
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cost_usd: float
    model: str
    thinking_tokens: int = 0
    raw: dict[str, Any] | None = field(default=None, repr=False)

    def to_dict(self, include_raw: bool = False) -> dict[str, Any]:
        d = asdict(self)
        if not include_raw:
            d.pop("raw", None)
        return d


@runtime_checkable
class VLMClient(Protocol):
    model_id: str

    def generate(
        self,
        image_path: str,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int = 512,
    ) -> GenerationResult:
        """Send one (already preprocessed) image + text prompt; return text, tokens, latency and cost."""
        ...
