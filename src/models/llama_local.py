"""Client for the local, on-device VLM (LFM2.5-VL-1.6B) served by llama.cpp's ``llama-server``.

The server exposes an OpenAI-compatible ``POST /v1/chat/completions`` endpoint. We send one
(already preprocessed) image as a base64 ``data:`` URI plus the text prompt, and map the reply to
the project-wide :class:`~src.models.base.GenerationResult`.

* ``cost_usd`` is always 0 (local inference; electricity is not modelled).
* Tokens come from the response's ``usage`` object; llama.cpp also returns ``timings``
  (prompt-processing vs. generation time), which we keep in ``raw["timings"]``.
* ``latency_ms`` is the wall-clock time of the successful HTTP request (client side).
* Retries with exponential backoff on connection errors, timeouts, HTTP 429 and 5xx
  (503 = "Loading model"). Other 4xx errors fail immediately.

Start the server first: ``powershell -File scripts/serve_llama.ps1`` (see docs/local_model.md).
Defaults are read from ``configs/local_model.yaml``; ``LlamaLocalClient()`` with no arguments
works (this is how ``src.runner`` instantiates it).
"""

from __future__ import annotations

import base64
import io
import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import requests

from src.models.base import GenerationResult

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "local_model.yaml"

# Image formats llama.cpp decodes itself (stb_image). Anything else is re-encoded to PNG first.
_NATIVE_MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".bmp": "image/bmp", ".gif": "image/gif"}
_RETRY_STATUS = {408, 425, 429, 500, 502, 503, 504}


class LlamaServerError(RuntimeError):
    """The server answered with an error we do not retry (or retries were exhausted)."""


class LlamaServerUnavailable(LlamaServerError):
    """The server could not be reached (not started, crashed, or still loading after all retries)."""


@dataclass
class LlamaLocalConfig:
    model_id: str = "lfm2.5-vl-1.6b"
    base_url: str = "http://127.0.0.1:8080"
    connect_timeout_s: float = 5.0
    request_timeout_s: float = 600.0
    max_retries: int = 3
    backoff_s: float = 2.0
    temperature: float = 0.1
    min_p: float = 0.15
    repeat_penalty: float = 1.05
    seed: int | None = 42
    max_tokens: int = 256
    cache_prompt: bool = True
    # None (default) = send the preprocessed file byte-identical (same input as every other model).
    # An int (e.g. 720) re-encodes larger images so the long edge is <= that value; for LFM2.5-VL this
    # avoids 512-px tiling (~6-8x faster on CPU, less detail). A methodological choice: see docs/local_model.md.
    max_long_edge: int | None = None

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> LlamaLocalConfig:
        """Build from ``configs/local_model.yaml`` (sections ``client`` and ``sampling``)."""
        import yaml

        p = Path(path) if path is not None else DEFAULT_CONFIG_PATH
        with open(p, encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh) or {}
        return cls.from_mapping(cfg)

    @classmethod
    def from_mapping(cls, cfg: Mapping[str, Any]) -> LlamaLocalConfig:
        flat: dict[str, Any] = {}
        if "model_id" in cfg:
            flat["model_id"] = cfg["model_id"]
        flat.update(cfg.get("client") or {})
        flat.update(cfg.get("sampling") or {})
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in flat.items() if k in known})


def encode_image(image_path: str | Path, max_long_edge: int | None = None) -> tuple[str, int, int, int]:
    """Return ``(data_uri, n_bytes, width, height)`` of the image as sent.

    JPEG/PNG/BMP/GIF bytes are sent unchanged (so every model sees the identical preprocessed
    file); other formats (e.g. WebP, which stb_image cannot decode) are re-encoded losslessly to PNG.
    With ``max_long_edge``, larger images are downscaled (Lanczos) and re-encoded as JPEG q90.
    """
    from PIL import Image

    p = Path(image_path)
    data = p.read_bytes()
    with Image.open(io.BytesIO(data)) as im:
        width, height = im.size
        mime = _NATIVE_MIME.get(p.suffix.lower())
        if max_long_edge and max(width, height) > max_long_edge:
            scale = max_long_edge / max(width, height)
            width, height = max(1, round(width * scale)), max(1, round(height * scale))
            buf = io.BytesIO()
            im.convert("RGB").resize((width, height), Image.Resampling.LANCZOS).save(buf, format="JPEG", quality=90)
            data, mime = buf.getvalue(), "image/jpeg"
        elif mime is None:
            buf = io.BytesIO()
            im.convert("RGB").save(buf, format="PNG")
            data, mime = buf.getvalue(), "image/png"
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:{mime};base64,{b64}", len(data), width, height


class LlamaLocalClient:
    """``VLMClient`` for a running llama.cpp server (see module docstring)."""

    def __init__(
        self,
        config: LlamaLocalConfig | Mapping[str, Any] | None = None,
        *,
        config_path: str | Path | None = None,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
        **overrides: Any,
    ) -> None:
        if config is None:
            path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
            cfg = LlamaLocalConfig.from_yaml(path) if path.exists() else LlamaLocalConfig()
        elif isinstance(config, LlamaLocalConfig):
            cfg = config
        else:
            cfg = LlamaLocalConfig.from_mapping(config)
        for k, v in overrides.items():
            if not hasattr(cfg, k):
                raise TypeError(f"Unknown LlamaLocalClient option: {k}")
            setattr(cfg, k, v)
        self.config = cfg
        self.model_id = cfg.model_id
        self.base_url = cfg.base_url.rstrip("/")
        self._session = session or requests.Session()
        self._sleep = sleep

    # ------------------------------------------------------------------ health
    def health(self) -> dict[str, Any]:
        """``GET /health`` -> ``{"ok": bool, "status_code": int|None, "body": ...}`` (never raises)."""
        try:
            r = self._session.get(f"{self.base_url}/health", timeout=(self.config.connect_timeout_s, 10))
        except requests.RequestException as exc:
            return {"ok": False, "status_code": None, "body": f"{type(exc).__name__}: {exc}"}
        try:
            body: Any = r.json()
        except ValueError:
            body = r.text
        return {"ok": r.status_code == 200, "status_code": r.status_code, "body": body}

    def is_healthy(self) -> bool:
        return bool(self.health()["ok"])

    def wait_until_healthy(self, timeout_s: float = 240.0, poll_s: float = 2.0) -> None:
        """Block until ``/health`` returns 200 (model loaded) or raise ``LlamaServerUnavailable``."""
        deadline = time.monotonic() + timeout_s
        last: dict[str, Any] = {}
        while time.monotonic() < deadline:
            last = self.health()
            if last["ok"]:
                return
            self._sleep(poll_s)
        raise LlamaServerUnavailable(
            f"llama-server at {self.base_url} not healthy after {timeout_s:.0f}s (last: {last}). "
            "Start it with scripts/serve_llama.ps1"
        )

    # ------------------------------------------------------------------ generation
    def build_payload(
        self, image_data_uri: str, prompt: str, *, system: str | None, max_tokens: int
    ) -> dict[str, Any]:
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        # Image first, then text (the order used in the model card's chat-template example).
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_data_uri}},
                    {"type": "text", "text": prompt},
                ],
            }
        )
        c = self.config
        payload: dict[str, Any] = {
            "model": self.model_id,  # llama-server serves a single model; the name is informational
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": c.temperature,
            "min_p": c.min_p,  # llama.cpp extension
            "repeat_penalty": c.repeat_penalty,  # llama.cpp extension
            "cache_prompt": c.cache_prompt,  # llama.cpp extension
            "stream": False,
        }
        if c.seed is not None:
            payload["seed"] = int(c.seed)
        return payload

    def _post_with_retries(self, payload: Mapping[str, Any]) -> tuple[dict[str, Any], float, int]:
        """POST to /v1/chat/completions. Returns ``(json, latency_ms_of_successful_attempt, attempts)``."""
        url = f"{self.base_url}/v1/chat/completions"
        timeout = (self.config.connect_timeout_s, self.config.request_timeout_s)
        attempts = 0
        last_err = ""
        unreachable = True
        for attempt in range(self.config.max_retries + 1):
            attempts = attempt + 1
            t0 = time.perf_counter()
            try:
                r = self._session.post(url, json=payload, timeout=timeout)
            except (requests.ConnectionError, requests.Timeout) as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                unreachable = unreachable and isinstance(exc, requests.ConnectionError)
            else:
                latency_ms = (time.perf_counter() - t0) * 1000.0
                unreachable = False
                if r.status_code == 200:
                    try:
                        return r.json(), latency_ms, attempts
                    except ValueError as exc:
                        raise LlamaServerError(f"Invalid JSON from llama-server: {r.text[:500]}") from exc
                last_err = f"HTTP {r.status_code}: {r.text[:500]}"
                if r.status_code not in _RETRY_STATUS:
                    raise LlamaServerError(last_err)
            if attempt < self.config.max_retries:
                delay = self.config.backoff_s * (2**attempt)
                log.warning("llama-server request failed (%s); retry %d/%d in %.1fs",
                            last_err, attempt + 1, self.config.max_retries, delay)
                self._sleep(delay)
        exc_cls = LlamaServerUnavailable if unreachable or last_err.startswith("HTTP 503") else LlamaServerError
        raise exc_cls(f"llama-server failed after {attempts} attempts: {last_err}")

    def generate(
        self,
        image_path: str,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int | None = None,
    ) -> GenerationResult:
        """Send one preprocessed image + prompt to the local server and return a ``GenerationResult``."""
        mt = int(max_tokens if max_tokens is not None else self.config.max_tokens)
        data_uri, n_bytes, width, height = encode_image(image_path, self.config.max_long_edge)
        payload = self.build_payload(data_uri, prompt, system=system, max_tokens=mt)

        t_start = time.perf_counter()
        resp, latency_ms, attempts = self._post_with_retries(payload)
        wall_ms = (time.perf_counter() - t_start) * 1000.0

        choices = resp.get("choices") or []
        if not choices:
            raise LlamaServerError(f"Response has no choices: {str(resp)[:500]}")
        message = choices[0].get("message") or {}
        text = message.get("content") or ""
        usage = resp.get("usage") or {}
        timings = resp.get("timings") or {}

        raw = {
            "response_model": resp.get("model"),
            "stop_reason": choices[0].get("finish_reason"),
            "attempts": attempts,
            "max_tokens": mt,
            "wall_ms_incl_retries": round(wall_ms, 1),
            "image_w": width,
            "image_h": height,
            "image_bytes": n_bytes,
            "usage": usage,
            "timings": timings,  # prompt_n/prompt_ms (prefill incl. image), predicted_n/predicted_ms (decode), cache_n
            "system_fingerprint": resp.get("system_fingerprint"),
        }
        return GenerationResult(
            text=text,
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
            latency_ms=latency_ms,
            cost_usd=0.0,
            model=self.model_id,
            thinking_tokens=0,
            raw=raw,
        )

    # ------------------------------------------------------------------ misc
    def server_props(self) -> dict[str, Any] | None:
        """``GET /props`` (server build info, default generation settings); ``None`` if unavailable."""
        try:
            r = self._session.get(f"{self.base_url}/props", timeout=(self.config.connect_timeout_s, 10))
            return r.json() if r.status_code == 200 else None
        except (requests.RequestException, ValueError):
            return None

    def __repr__(self) -> str:
        return f"LlamaLocalClient(model_id={self.model_id!r}, base_url={self.base_url!r})"

