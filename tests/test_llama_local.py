"""Tests for src.models.llama_local (Track D).

* Unit tests use a fake ``requests`` session (no network).
* ``test_roundtrip_over_real_http`` starts a tiny in-process HTTP server that mimics llama-server,
  so the real ``requests`` code path (JSON, timeouts) is exercised without the model.
* ``test_integration_live_server`` talks to a real llama-server and is skipped unless one is
  healthy at the configured base_url (start it with scripts/serve_llama.ps1).
"""

from __future__ import annotations

import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
import requests
from PIL import Image, ImageDraw

from src.models.base import GenerationResult, VLMClient
from src.models.llama_local import (
    DEFAULT_CONFIG_PATH,
    LlamaLocalClient,
    LlamaLocalConfig,
    LlamaServerError,
    LlamaServerUnavailable,
    encode_image,
)

OK_BODY: dict[str, Any] = {
    "id": "chatcmpl-test",
    "model": "LFM2.5-VL-1.6B-Q4_K_M.gguf",
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "MILK 2%"}}],
    "usage": {"prompt_tokens": 321, "completion_tokens": 5, "total_tokens": 326},
    "timings": {"cache_n": 0, "prompt_n": 321, "prompt_ms": 4000.0, "predicted_n": 5, "predicted_ms": 250.0},
}


# --------------------------------------------------------------------------- fakes
class FakeResponse:
    def __init__(self, status_code: int = 200, body: Any = None, text: str | None = None) -> None:
        self.status_code = status_code
        self._body = body
        self.text = text if text is not None else json.dumps(body)

    def json(self) -> Any:
        if self._body is None:
            raise ValueError("no json")
        return self._body


class FakeSession:
    """Returns queued responses (or raises queued exceptions) and records every call."""

    def __init__(self, post_queue: list[Any] | None = None, get_queue: list[Any] | None = None) -> None:
        self.post_queue = list(post_queue or [])
        self.get_queue = list(get_queue or [])
        self.posts: list[dict[str, Any]] = []
        self.gets: list[dict[str, Any]] = []

    @staticmethod
    def _next(queue: list[Any]) -> Any:
        item = queue.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    def post(self, url: str, json: Any = None, timeout: Any = None) -> FakeResponse:  # noqa: A002
        self.posts.append({"url": url, "json": json, "timeout": timeout})
        return self._next(self.post_queue)

    def get(self, url: str, timeout: Any = None) -> FakeResponse:
        self.gets.append({"url": url, "timeout": timeout})
        return self._next(self.get_queue)


@pytest.fixture()
def image_file(tmp_path: Path) -> Path:
    im = Image.new("RGB", (64, 48), "white")
    ImageDraw.Draw(im).text((4, 16), "MILK", fill="black")
    p = tmp_path / "VizWiz_val_00000000.jpg"
    im.save(p, format="JPEG", quality=90)
    return p


def make_client(session: FakeSession, **overrides: Any) -> tuple[LlamaLocalClient, list[float]]:
    sleeps: list[float] = []
    cfg = LlamaLocalConfig(base_url="http://test:8080", max_retries=3, backoff_s=1.0)
    client = LlamaLocalClient(cfg, session=session, sleep=sleeps.append, **overrides)  # type: ignore[arg-type]
    return client, sleeps


# --------------------------------------------------------------------------- unit tests
def test_satisfies_vlmclient_protocol() -> None:
    client, _ = make_client(FakeSession())
    assert isinstance(client, VLMClient)
    assert client.model_id == "lfm2.5-vl-1.6b"


def test_default_constructor_reads_repo_config() -> None:
    # src.runner instantiates LlamaLocalClient(**{}) -> must work without arguments.
    client = LlamaLocalClient(session=FakeSession())  # type: ignore[arg-type]
    cfg = LlamaLocalConfig.from_yaml(DEFAULT_CONFIG_PATH)
    assert client.config == cfg
    assert cfg.model_id == "lfm2.5-vl-1.6b"
    # model-card recommended sampling
    assert (cfg.temperature, cfg.min_p, cfg.repeat_penalty) == (0.1, 0.15, 1.05)


def test_unknown_override_rejected() -> None:
    with pytest.raises(TypeError):
        LlamaLocalClient(LlamaLocalConfig(), session=FakeSession(), bogus=1)  # type: ignore[arg-type]


def test_generate_payload_and_result(image_file: Path) -> None:
    session = FakeSession(post_queue=[FakeResponse(200, OK_BODY)])
    client, sleeps = make_client(session)
    res = client.generate(str(image_file), "What does the label say?", system="Be brief.", max_tokens=64)

    assert isinstance(res, GenerationResult)
    assert res.text == "MILK 2%"
    assert (res.input_tokens, res.output_tokens, res.thinking_tokens) == (321, 5, 0)
    assert res.cost_usd == 0.0
    assert res.model == "lfm2.5-vl-1.6b"
    assert res.latency_ms >= 0
    assert res.raw is not None
    assert res.raw["timings"]["prompt_ms"] == 4000.0
    assert res.raw["stop_reason"] == "stop"
    assert res.raw["attempts"] == 1
    assert (res.raw["image_w"], res.raw["image_h"]) == (64, 48)
    assert sleeps == []

    call = session.posts[0]
    assert call["url"] == "http://test:8080/v1/chat/completions"
    body = call["json"]
    assert body["max_tokens"] == 64
    assert (body["temperature"], body["min_p"], body["repeat_penalty"], body["seed"]) == (0.1, 0.15, 1.05, 42)
    assert body["stream"] is False
    assert body["messages"][0] == {"role": "system", "content": "Be brief."}
    user = body["messages"][1]
    assert user["role"] == "user"
    img_part, txt_part = user["content"]
    assert txt_part == {"type": "text", "text": "What does the label say?"}
    url = img_part["image_url"]["url"]
    assert url.startswith("data:image/jpeg;base64,")
    # the exact preprocessed bytes are sent (no re-encoding)
    assert base64.b64decode(url.split(",", 1)[1]) == image_file.read_bytes()


def test_no_system_message_and_default_max_tokens(image_file: Path) -> None:
    session = FakeSession(post_queue=[FakeResponse(200, OK_BODY)])
    client, _ = make_client(session)
    client.generate(str(image_file), "Q?")
    body = session.posts[0]["json"]
    assert [m["role"] for m in body["messages"]] == ["user"]
    assert body["max_tokens"] == client.config.max_tokens


def test_retry_on_503_then_success(image_file: Path) -> None:
    loading = FakeResponse(503, {"error": {"code": 503, "message": "Loading model"}})
    session = FakeSession(post_queue=[loading, FakeResponse(200, OK_BODY)])
    client, sleeps = make_client(session)
    res = client.generate(str(image_file), "Q?")
    assert res.text == "MILK 2%"
    assert res.raw is not None and res.raw["attempts"] == 2
    assert sleeps == [1.0]


def test_retry_on_connection_error_with_exponential_backoff(image_file: Path) -> None:
    err = requests.ConnectionError("refused")
    session = FakeSession(post_queue=[err, requests.Timeout("slow"), FakeResponse(200, OK_BODY)])
    client, sleeps = make_client(session)
    assert client.generate(str(image_file), "Q?").text == "MILK 2%"
    assert sleeps == [1.0, 2.0]


def test_gives_up_when_server_unreachable(image_file: Path) -> None:
    session = FakeSession(post_queue=[requests.ConnectionError("refused")] * 4)
    client, sleeps = make_client(session)
    with pytest.raises(LlamaServerUnavailable):
        client.generate(str(image_file), "Q?")
    assert len(session.posts) == 4  # 1 + max_retries
    assert sleeps == [1.0, 2.0, 4.0]


def test_client_error_is_not_retried(image_file: Path) -> None:
    session = FakeSession(post_queue=[FakeResponse(400, {"error": {"message": "bad"}})])
    client, sleeps = make_client(session)
    with pytest.raises(LlamaServerError) as ei:
        client.generate(str(image_file), "Q?")
    assert not isinstance(ei.value, LlamaServerUnavailable)
    assert len(session.posts) == 1 and sleeps == []


def test_missing_choices_raises(image_file: Path) -> None:
    session = FakeSession(post_queue=[FakeResponse(200, {"choices": []})])
    client, _ = make_client(session)
    with pytest.raises(LlamaServerError):
        client.generate(str(image_file), "Q?")


def test_null_content_and_missing_usage_are_tolerated(image_file: Path) -> None:
    body = {"choices": [{"finish_reason": "length", "message": {"content": None}}]}
    session = FakeSession(post_queue=[FakeResponse(200, body)])
    client, _ = make_client(session)
    res = client.generate(str(image_file), "Q?")
    assert res.text == "" and res.input_tokens == 0 and res.output_tokens == 0
    assert res.raw is not None and res.raw["stop_reason"] == "length"


def test_health_states() -> None:
    session = FakeSession(
        get_queue=[
            FakeResponse(200, {"status": "ok"}),
            FakeResponse(503, {"error": {"code": 503, "message": "Loading model"}}),
            requests.ConnectionError("refused"),
        ]
    )
    client, _ = make_client(session)
    assert client.health() == {"ok": True, "status_code": 200, "body": {"status": "ok"}}
    h = client.health()
    assert h["ok"] is False and h["status_code"] == 503
    h = client.health()
    assert h["ok"] is False and h["status_code"] is None
    assert session.gets[0]["url"] == "http://test:8080/health"


def test_wait_until_healthy_polls_then_returns() -> None:
    session = FakeSession(get_queue=[FakeResponse(503, {"error": {}}), FakeResponse(200, {"status": "ok"})])
    client, sleeps = make_client(session)
    client.wait_until_healthy(timeout_s=60, poll_s=0.5)
    assert sleeps == [0.5]


def test_max_long_edge_downscales_only_larger_images(tmp_path: Path) -> None:
    big = tmp_path / "big.jpg"
    Image.new("RGB", (1024, 768), "white").save(big, format="JPEG")
    uri, _, w, h = encode_image(big, max_long_edge=720)
    assert (w, h) == (720, 540) and uri.startswith("data:image/jpeg;base64,")
    small = tmp_path / "small.jpg"
    Image.new("RGB", (600, 400), "white").save(small, format="JPEG")
    uri, n_bytes, w, h = encode_image(small, max_long_edge=720)
    assert (w, h) == (600, 400)
    assert base64.b64decode(uri.split(",", 1)[1]) == small.read_bytes()  # untouched


def test_client_applies_configured_max_long_edge(tmp_path: Path) -> None:
    big = tmp_path / "big.jpg"
    Image.new("RGB", (768, 1024), "white").save(big, format="JPEG")
    session = FakeSession(post_queue=[FakeResponse(200, OK_BODY)])
    client, _ = make_client(session, max_long_edge=720)
    res = client.generate(str(big), "Q?")
    assert res.raw is not None and (res.raw["image_w"], res.raw["image_h"]) == (540, 720)


def test_non_stb_format_is_reencoded_to_png(tmp_path: Path) -> None:
    p = tmp_path / "x.webp"
    Image.new("RGB", (20, 10), "red").save(p, format="WEBP")
    uri, n_bytes, w, h = encode_image(p)
    assert uri.startswith("data:image/png;base64,")
    assert (w, h) == (20, 10) and n_bytes > 0


# --------------------------------------------------------------------------- real HTTP, fake server
class _FakeLlamaHandler(BaseHTTPRequestHandler):
    received: list[dict[str, Any]] = []

    def log_message(self, *args: Any) -> None:  # keep pytest output clean
        pass

    def _send(self, code: int, body: dict[str, Any]) -> None:
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._send(200, {"status": "ok"})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n))
        type(self).received.append(body)
        self._send(200, OK_BODY)


def test_roundtrip_over_real_http(image_file: Path) -> None:
    _FakeLlamaHandler.received = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeLlamaHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = LlamaLocalClient(LlamaLocalConfig(base_url=f"http://127.0.0.1:{server.server_port}"))
        assert client.is_healthy()
        res = client.generate(str(image_file), "What is this?", system="sys")
        assert res.text == "MILK 2%" and res.input_tokens == 321
        assert _FakeLlamaHandler.received[0]["messages"][1]["content"][0]["type"] == "image_url"
    finally:
        server.shutdown()
        server.server_close()


# --------------------------------------------------------------------------- live server (optional)
def _live_client() -> LlamaLocalClient | None:
    client = LlamaLocalClient()
    client.config.connect_timeout_s = 1.0
    return client if client.is_healthy() else None


def test_integration_live_server(tmp_path: Path) -> None:
    client = _live_client()
    if client is None:
        pytest.skip("llama-server is not running (start it with scripts/serve_llama.ps1)")
    im = Image.new("RGB", (768, 512), "white")
    d = ImageDraw.Draw(im)
    d.rectangle((40, 40, 728, 472), outline="black", width=8)
    d.text((300, 230), "MILK", fill="black")
    p = tmp_path / "live.jpg"
    im.save(p, format="JPEG", quality=90)
    res = client.generate(str(p), "Describe this image in one short sentence.", max_tokens=48)
    assert res.text.strip()
    assert res.input_tokens > 0 and res.output_tokens > 0
    assert res.cost_usd == 0.0
