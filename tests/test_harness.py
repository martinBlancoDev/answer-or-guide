"""Tests for the Claude harness (Track B): cost math, spend cap, cache, images, client, runner, cut logic.

No network: every Anthropic client is a fake; `anthropic.Anthropic` is patched to explode if constructed.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make `src` importable without a conftest/pyproject change (orchestrator-owned): repo root on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import copy
import json
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace

import anthropic
import httpx2
import pytest
from PIL import Image

from src import images, spend
from src.cache import ResponseCache, make_key, make_record
from src.models.base import VLMClient
from src.models.claude import ClaudeClient, is_retryable, message_text
from src.runner import (
    TokenStats,
    estimate_run,
    project_costs,
    run,
    stats_for,
)
from src.spend import BudgetExceeded, SpendTracker, cost_usd, load_models_config, prices_for

PromptSpec = namedtuple("PromptSpec", "system user version")
CFG = load_models_config()
CLAUDE = ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5", "claude-fable-5-2"]


# ---------------------------------------------------------------------------------------------
# Fixtures / fakes
# ---------------------------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    class _Boom:
        def __init__(self, *a, **k):
            raise RuntimeError("network client constructed in a test")

    monkeypatch.setattr(anthropic, "Anthropic", _Boom)
    monkeypatch.delenv("MAX_USD", raising=False)


def fake_message(text="Red.", inp=1100, out=120, think=80, stop="end_turn", mid="msg_1"):
    return SimpleNamespace(
        id=mid,
        model="fake",
        stop_reason=stop,
        stop_details=None,
        content=[SimpleNamespace(type="thinking", thinking="", signature="sig"), SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(
            input_tokens=inp,
            output_tokens=out,
            output_tokens_details=SimpleNamespace(thinking_tokens=think),
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
        ),
    )


class FakeMessages:
    def __init__(self, script=None):
        self.calls = []
        self.script = list(script or [])  # items: Exception to raise or a message to return

    def create(self, **params):
        self.calls.append(params)
        if self.script:
            item = self.script.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item
        return fake_message(mid=f"msg_{len(self.calls)}")


class FakeAnthropic:
    def __init__(self, script=None):
        self.messages = FakeMessages(script)


def api_error(cls, status, headers=None, body=None):
    req = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    resp = httpx2.Response(status, request=req, headers=headers or {})
    return cls(f"HTTP {status}", response=resp, body=body)


def make_jpeg(path: Path, size=(400, 300), color=(120, 30, 200), exif_orientation=None) -> Path:
    img = Image.new("RGB", size, color)
    # a bit of structure so resizing is non-trivial
    for x in range(0, size[0], 7):
        for y in range(0, size[1], 11):
            img.putpixel((x, y), (x % 255, y % 255, (x + y) % 255))
    kwargs = {}
    if exif_orientation is not None:
        exif = Image.Exif()
        exif[images.EXIF_ORIENTATION_TAG] = exif_orientation
        kwargs["exif"] = exif.tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="JPEG", quality=95, **kwargs)
    return path


@pytest.fixture
def tracker(tmp_path):
    return SpendTracker(tmp_path / "results" / "spend.csv", max_usd=120.0)


# ---------------------------------------------------------------------------------------------
# Config sanity: the prices/ids we verified from the docs (guards against accidental edits)
# ---------------------------------------------------------------------------------------------
def test_config_models_and_prices_match_verified_sources():
    expected = {  # USD / MTok: input, output, batch input, batch output (pricing page, 2026-12-13)
        "claude-haiku-5-5": (0.10, 0.50, 0.05, 0.25),
        "claude-sonnet-5-5": (2.00, 10.00, 1.00, 5.00),
        "claude-opus-5-5": (4.00, 20.00, 2.00, 10.00),
        "claude-fable-5-2": (8.00, 40.00, 4.00, 20.00),
    }
    for m, (i, o, bi, bo) in expected.items():
        p = CFG["models"][m]["pricing"]
        assert (p["input"], p["output"], p["batch_input"], p["batch_output"]) == (i, o, bi, bo)
        assert "low" in CFG["models"][m]["effort_levels"]
    assert CFG["defaults"]["effort"] == "low"
    local = CFG["models"]["lfm2.5-vl-1.6b"]
    assert local["client"] == "src.models.llama_local.LlamaLocalClient"
    assert local["pricing"]["input"] == 0 and local["pricing"]["output"] == 0


# ---------------------------------------------------------------------------------------------
# Cost math
# ---------------------------------------------------------------------------------------------
def test_cost_counts_thinking_once_as_part_of_output():
    p = CFG["models"]["claude-haiku-5-5"]["pricing"]
    # output_tokens=200 already INCLUDES 150 thinking tokens -> billed 200 output tokens, not 350
    assert cost_usd(p, 1000, 200) == pytest.approx((1000 * 0.10 + 200 * 0.50) / 1e6)
    assert cost_usd(p, 1000, 200, batch=True) == pytest.approx((1000 * 0.05 + 200 * 0.25) / 1e6)
    f = CFG["models"]["claude-fable-5-2"]["pricing"]
    assert cost_usd(f, 1536, 300) == pytest.approx((1536 * 8 + 300 * 40) / 1e6)


def test_haiku_long_context_tier_selected_by_prompt_length():
    p = CFG["models"]["claude-haiku-5-5"]["pricing"]
    assert prices_for(p, prompt_tokens=100_000).input == 0.10
    assert prices_for(p, prompt_tokens=100_001).input == 0.50
    assert prices_for(p, batch=True, prompt_tokens=150_000).output == 1.25
    # cache tokens count toward prompt length
    assert cost_usd(p, 60_000, 0, cache_read_tokens=50_000) == pytest.approx((60_000 * 0.50 + 50_000 * 0.05) / 1e6)


def test_visual_tokens_matches_vision_docs():
    assert images.visual_tokens(1024, 768) == 37 * 28 == 1036
    assert images.visual_tokens(1000, 1000) == 1296  # Vision docs table
    assert images.visual_tokens(1092, 1092) == 1521  # Vision docs table
    assert images.visual_tokens(28, 28) == 1 and images.visual_tokens(29, 28) == 2


# ---------------------------------------------------------------------------------------------
# Spend log + budget cap
# ---------------------------------------------------------------------------------------------
def test_spend_log_cumulative_and_cap(tracker):
    tracker.log(model="m", condition="C1_plain", effort="low", n_items=1, input_tokens=10, output_tokens=5,
                thinking_tokens=2, cost_usd=40.0, source="sync")
    tracker.log(model="m", condition="C1_plain", effort="low", n_items=1, input_tokens=10, output_tokens=5,
                thinking_tokens=2, cost_usd=50.0, source="sync", note="x")
    rows = tracker.rows()
    assert [r["cumulative_usd"] for r in rows] == ["40.000000", "90.000000"]
    assert list(rows[0].keys()) == spend.SPEND_COLUMNS
    assert tracker.remaining() == pytest.approx(30.0)
    tracker.check(30.0)  # exactly at the cap is allowed
    with pytest.raises(BudgetExceeded):
        tracker.check(30.01)
    assert tracker.has_note("x")


def test_open_batches_are_reserved(tracker):
    tracker.batches_dir.mkdir(parents=True)
    (tracker.batches_dir / "b1.json").write_text(json.dumps({"batch_id": "b1", "status": "submitted",
                                                             "estimated_cost_usd": 100.0, "spend_logged": False}))
    (tracker.batches_dir / "b0.json").write_text(json.dumps({"batch_id": "b0", "status": "downloaded",
                                                             "estimated_cost_usd": 50.0, "spend_logged": True}))
    assert tracker.reserved() == pytest.approx(100.0)
    with pytest.raises(BudgetExceeded):
        tracker.check(25.0)


def test_max_usd_env(monkeypatch):
    monkeypatch.setenv("MAX_USD", "7.5")
    assert spend.max_usd_from_env() == 7.5
    monkeypatch.setenv("MAX_USD", "abc")
    with pytest.raises(ValueError):
        spend.max_usd_from_env()
    monkeypatch.delenv("MAX_USD")
    monkeypatch.setattr(spend, "_dotenv_loaded", True)
    assert spend.max_usd_from_env() == spend.DEFAULT_MAX_USD == 120.0


# ---------------------------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------------------------
def _rec(qid="VizWiz_val_00000001", text="a", error=None, cost=0.001):
    return make_record(model="claude-haiku-5-5", condition="C1_plain", prompt_version="v0", effort="low",
                       question_id=qid, text=text, input_tokens=10, output_tokens=5, thinking_tokens=1,
                       latency_ms=12.0, cost_usd=cost, source="sync", error=error)


def test_cache_key_and_latest_success_wins(tmp_path):
    c = ResponseCache(tmp_path)
    assert make_key("m", "C1_plain", "v0", None, "q") == "m|C1_plain|v0|none|q"
    c.put(_rec(text="", error="RateLimitError: x"))
    assert not c.has_success("claude-haiku-5-5", "C1_plain", "v0", "low", "VizWiz_val_00000001")
    assert "claude-haiku-5-5|C1_plain|v0|low|VizWiz_val_00000001" in c.failures("claude-haiku-5-5", "C1_plain")
    c.put(_rec(text="first"))
    c.put(_rec(text="second"))
    c.put(_rec(text="", error="late failure must not hide the success"))
    fresh = ResponseCache(tmp_path)  # reload from disk
    got = fresh.get("claude-haiku-5-5", "C1_plain", "v0", "low", "VizWiz_val_00000001")
    assert got["text"] == "second"
    assert fresh.failures("claude-haiku-5-5", "C1_plain") == {}
    assert (tmp_path / "claude-haiku-5-5" / "C1_plain.jsonl").exists()


def test_cache_tolerates_truncated_last_line_and_keeps_appending(tmp_path):
    c = ResponseCache(tmp_path)
    c.put(_rec(qid="VizWiz_val_00000001", text="ok1"))
    path = c.path_for("claude-haiku-5-5", "C1_plain")
    with open(path, "ab") as f:  # simulate a crash in the middle of a write
        f.write(b'{"key": "claude-haiku-5-5|C1_plain|v0|low|VizWiz_val_00000002", "text": "trunc')
    c2 = ResponseCache(tmp_path)
    assert set(c2.successes("claude-haiku-5-5", "C1_plain")) == {"claude-haiku-5-5|C1_plain|v0|low|VizWiz_val_00000001"}
    c2.put(_rec(qid="VizWiz_val_00000003", text="ok3"))  # must not glue onto the truncated line
    c3 = ResponseCache(tmp_path)
    texts = sorted(r["text"] for r in c3.successes("claude-haiku-5-5", "C1_plain").values())
    assert texts == ["ok1", "ok3"]


def test_cache_rejects_inconsistent_records(tmp_path):
    c = ResponseCache(tmp_path)
    bad = _rec()
    bad["key"] = "wrong"
    with pytest.raises(ValueError):
        c.put(bad)
    incomplete = _rec()
    del incomplete["error"]
    with pytest.raises(ValueError):
        c.put(incomplete)


# ---------------------------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------------------------
def test_prepare_downscales_deterministically(tmp_path):
    src = make_jpeg(tmp_path / "orig" / "VizWiz_val_00000001.jpg", size=(2000, 1500))
    a = images.prepare(src, tmp_path / "pre_a")
    b = images.prepare(src, tmp_path / "pre_b")
    assert a.name == "VizWiz_val_00000001.jpg"
    with Image.open(a) as im:
        assert im.size == (1024, 768) and im.format == "JPEG"
        assert len(im.getexif()) == 0
    assert images.file_sha256(a) == images.file_sha256(b)  # deterministic bytes
    mtime = a.stat().st_mtime_ns
    assert images.prepare(src, tmp_path / "pre_a") == a and a.stat().st_mtime_ns == mtime  # cached, not rewritten
    settings = json.loads((tmp_path / "pre_a" / "_settings.json").read_text())
    assert settings["max_long_edge"] == 1024 and settings["exif_orientation"] == "ignore"
    assert images.predicted_visual_tokens(src) == images.image_info(a).visual_tokens == 1036


def test_prepare_portrait_and_small_images(tmp_path):
    p = images.prepare(make_jpeg(tmp_path / "o" / "p.jpg", size=(1500, 3000)), tmp_path / "pre")
    assert Image.open(p).size == (512, 1024)
    s = images.prepare(make_jpeg(tmp_path / "o" / "s.jpg", size=(300, 200)), tmp_path / "pre")
    assert Image.open(s).size == (300, 200)  # never upscaled


def test_prepare_does_not_apply_exif_rotation_by_default(tmp_path):
    src = make_jpeg(tmp_path / "o" / "rot.jpg", size=(400, 200), exif_orientation=6)
    assert images.exif_orientation(src) == 6
    out = images.prepare(src, tmp_path / "pre")
    with Image.open(out) as im:
        assert im.size == (400, 200)  # stored pixel grid kept: the ROT flaw is not "fixed"
        assert images.EXIF_ORIENTATION_TAG not in im.getexif()  # tag stripped -> every decoder sees the same
    s = dict(images.image_settings())
    s["exif_orientation"] = "transpose"
    out_t = images.prepare(src, tmp_path / "pre_t", settings=s)
    assert Image.open(out_t).size == (200, 400)
    assert images.audit_orientation([src, out, tmp_path / "missing.jpg"]) == {"6": 1, "missing": 1, "file_missing": 1}


def test_prepare_refuses_to_mix_settings(tmp_path):
    src = make_jpeg(tmp_path / "o" / "x.jpg")
    images.prepare(src, tmp_path / "pre")
    s = dict(images.image_settings())
    s["jpeg_quality"] = 70
    with pytest.raises(RuntimeError, match="settings changed"):
        images.prepare(src, tmp_path / "pre", settings=s)


# ---------------------------------------------------------------------------------------------
# ClaudeClient
# ---------------------------------------------------------------------------------------------
def test_client_is_a_vlmclient_and_builds_documented_request(tmp_path, tracker):
    img = images.prepare(make_jpeg(tmp_path / "o" / "q.jpg", size=(1200, 900)), tmp_path / "pre")
    c = ClaudeClient("claude-opus-5-5", config=CFG, client=FakeAnthropic(), spend=tracker)
    assert isinstance(c, VLMClient)
    params = c.build_params(img, "What color?", system="Be brief.")
    assert params["model"] == "claude-opus-5-5"
    assert params["output_config"] == {"effort": "low"}
    assert params["thinking"] == {"type": "adaptive"}
    assert params["max_tokens"] == CFG["defaults"]["max_tokens"]["low"]
    assert params["system"] == "Be brief."
    content = params["messages"][0]["content"]
    assert content[0]["type"] == "image" and content[0]["source"]["media_type"] == "image/jpeg"
    assert content[0]["source"]["type"] == "base64" and "\n" not in content[0]["source"]["data"]
    assert content[1] == {"type": "text", "text": "What color?"}
    for forbidden in ("temperature", "top_p", "top_k", "fallbacks", "stream", "speed"):
        assert forbidden not in params


def test_generate_parses_usage_cost_and_text(tmp_path, tracker):
    img = make_jpeg(tmp_path / "q.jpg", size=(280, 280))
    fake = FakeAnthropic([fake_message(text="Blue.", inp=1000, out=200, think=150)])
    c = ClaudeClient("claude-sonnet-5-5", config=CFG, client=fake, spend=tracker)
    r = c.generate(str(img), "What color?")
    assert r.text == "Blue."  # thinking block skipped
    assert (r.input_tokens, r.output_tokens, r.thinking_tokens) == (1000, 200, 150)
    assert r.cost_usd == pytest.approx((1000 * 2 + 200 * 10) / 1e6)
    assert r.model == "claude-sonnet-5-5" and r.latency_ms >= 0
    assert r.raw["visual_tokens"] == 100 and r.raw["attempts"] == 1 and r.raw["stop_reason"] == "end_turn"
    assert len(fake.messages.calls) == 1


def test_generate_retries_transient_errors_with_backoff(tmp_path, tracker):
    img = make_jpeg(tmp_path / "q.jpg")
    script = [
        api_error(anthropic.RateLimitError, 429, headers={"retry-after": "3"}),
        api_error(anthropic.OverloadedError, 529),
        api_error(anthropic.InternalServerError, 500),
        anthropic.APIConnectionError(request=httpx2.Request("POST", "https://x")),
        fake_message(text="ok"),
    ]
    sleeps = []
    c = ClaudeClient("claude-haiku-5-5", config=CFG, client=FakeAnthropic(script), spend=tracker, sleep=sleeps.append)
    r = c.generate(str(img), "q")
    assert r.text == "ok" and r.raw["attempts"] == 5
    assert len(sleeps) == 4
    assert sleeps[0] >= 3.0  # honours retry-after
    assert 4.0 <= sleeps[1] <= 5.0 and 8.0 <= sleeps[2] <= 9.0  # base 2s doubling + <=1s jitter


def test_generate_does_not_retry_client_errors(tmp_path, tracker):
    img = make_jpeg(tmp_path / "q.jpg")
    fake = FakeAnthropic([api_error(anthropic.BadRequestError, 400)])
    c = ClaudeClient("claude-haiku-5-5", config=CFG, client=fake, spend=tracker, sleep=lambda s: None)
    with pytest.raises(anthropic.BadRequestError):
        c.generate(str(img), "q")
    assert len(fake.messages.calls) == 1
    spend_limit = api_error(anthropic.EnforcedSpendLimitReachedError, 429)
    assert not is_retryable(spend_limit)


def test_generate_gives_up_after_max_attempts(tmp_path, tracker):
    img = make_jpeg(tmp_path / "q.jpg")
    cfg = copy.deepcopy(CFG)
    cfg["retry"]["max_attempts"] = 3
    fake = FakeAnthropic([api_error(anthropic.OverloadedError, 529)] * 5)
    c = ClaudeClient("claude-haiku-5-5", config=cfg, client=fake, spend=tracker, sleep=lambda s: None)
    with pytest.raises(anthropic.OverloadedError):
        c.generate(str(img), "q")
    assert len(fake.messages.calls) == 3


def test_budget_guard_refuses_before_sending(tmp_path):
    img = make_jpeg(tmp_path / "q.jpg")
    poor = SpendTracker(tmp_path / "spend.csv", max_usd=0.0001)
    fake = FakeAnthropic()
    c = ClaudeClient("claude-fable-5-2", config=CFG, client=fake, spend=poor)
    with pytest.raises(BudgetExceeded):
        c.generate(str(img), "q")
    assert fake.messages.calls == []


def test_invalid_effort_and_non_anthropic_model_rejected():
    with pytest.raises(ValueError):
        ClaudeClient("claude-haiku-5-5", "turbo", config=CFG, client=FakeAnthropic())
    with pytest.raises(ValueError):
        ClaudeClient("lfm2.5-vl-1.6b", config=CFG, client=FakeAnthropic())
    assert message_text({"content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}) == "ab"


# ---------------------------------------------------------------------------------------------
# Runner: resume / never pay twice
# ---------------------------------------------------------------------------------------------
def _runner_env(tmp_path, n=3):
    qids = [f"VizWiz_val_{i:08d}" for i in range(1, n + 1)]
    for q in qids:
        make_jpeg(tmp_path / "img" / f"{q}.jpg", size=(500, 400))
    questions = {q: f"What is item {q[-1]}?" for q in qids}

    def build(cond, question):
        return PromptSpec(system="sys", user=f"[{cond}] {question}", version="v0")

    return qids, questions, (lambda q: tmp_path / "img" / f"{q}.jpg"), build


def test_runner_resumes_from_cache_and_never_pays_twice(tmp_path, tracker):
    qids, questions, img_fn, build = _runner_env(tmp_path)
    cache = ResponseCache(tmp_path / "cache")
    fakes = {}

    def factory(model, effort):
        fakes.setdefault(model, FakeAnthropic())
        return ClaudeClient(model, effort, config=CFG, client=fakes[model], spend=tracker)

    kw = dict(effort_override=None, config=CFG, cache=cache, spend=tracker, questions=questions, image_path_fn=img_fn,
              prompt_builder=build, prepare_fn=lambda p: p, client_factory=factory, progress=False)
    s1 = run(["claude-haiku-5-5", "claude-sonnet-5-5"], ["C1_plain", "C3_guide"], qids, **kw)
    assert s1.done == 12 and s1.errors == 0 and s1.aborted is None
    n_calls = sum(len(f.messages.calls) for f in fakes.values())
    assert n_calls == 12
    assert len(tracker.rows()) == 12
    s2 = run(["claude-haiku-5-5", "claude-sonnet-5-5"], ["C1_plain", "C3_guide"], qids, **kw)
    assert s2.done == 0 and s2.skipped_cached == 12
    assert sum(len(f.messages.calls) for f in fakes.values()) == n_calls  # nothing re-sent
    assert len(tracker.rows()) == 12
    rec = cache.get("claude-haiku-5-5", "C3_guide", "v0", "low", qids[0])
    assert rec["source"] == "sync" and rec["meta"]["visual_tokens"] == images.visual_tokens(500, 400)
    assert rec["cost_usd"] == pytest.approx(cost_usd(CFG["models"]["claude-haiku-5-5"]["pricing"], 1100, 120))


def test_runner_retries_only_failed_items(tmp_path, tracker):
    qids, questions, img_fn, build = _runner_env(tmp_path)
    cache = ResponseCache(tmp_path / "cache")
    fake = FakeAnthropic([fake_message(), api_error(anthropic.BadRequestError, 400), fake_message()])
    factory = lambda m, e: ClaudeClient(m, e, config=CFG, client=fake, spend=tracker)  # noqa: E731
    kw = dict(effort_override=None, config=CFG, cache=cache, spend=tracker, questions=questions, image_path_fn=img_fn,
              prompt_builder=build, prepare_fn=lambda p: p, client_factory=factory, progress=False)
    s1 = run(["claude-haiku-5-5"], ["C1_plain"], qids, **kw)
    assert (s1.done, s1.errors) == (2, 1)
    s2 = run(["claude-haiku-5-5"], ["C1_plain"], qids, **kw)
    assert (s2.done, s2.skipped_cached) == (1, 2)
    assert [c["messages"][0]["content"][1]["text"] for c in fake.messages.calls][-1].endswith(questions[qids[1]])
    assert len(fake.messages.calls) == 4


def test_runner_stops_at_budget_cap(tmp_path):
    qids, questions, img_fn, build = _runner_env(tmp_path)
    poor = SpendTracker(tmp_path / "spend.csv", max_usd=0.0)
    fake = FakeAnthropic()
    s = run(["claude-opus-5-5"], ["C1_plain"], qids, effort_override=None, config=CFG,
            cache=ResponseCache(tmp_path / "cache"), spend=poor, questions=questions, image_path_fn=img_fn,
            prompt_builder=build, prepare_fn=lambda p: p, progress=False,
            client_factory=lambda m, e: ClaudeClient(m, e, config=CFG, client=fake, spend=poor))
    assert s.aborted and "MAX_USD" in s.aborted
    assert fake.messages.calls == [] and poor.rows() == []


def test_runner_local_model_is_free_and_not_logged(tmp_path, tracker):
    qids, questions, img_fn, build = _runner_env(tmp_path, n=2)

    class FakeLocal:
        model_id = "lfm2.5-vl-1.6b"

        def generate(self, image_path, prompt, *, system=None, max_tokens=512):
            from src.models.base import GenerationResult

            return GenerationResult(text="x", input_tokens=5, output_tokens=2, latency_ms=900.0, cost_usd=0.0, model=self.model_id)

    cache = ResponseCache(tmp_path / "cache")
    s = run(["lfm2.5-vl-1.6b"], ["C1_plain"], qids, effort_override="high", config=CFG, cache=cache, spend=tracker,
            questions=questions, image_path_fn=img_fn, prompt_builder=build, prepare_fn=lambda p: p,
            client_factory=lambda m, e: FakeLocal(), progress=False)
    assert s.done == 2 and tracker.rows() == []
    assert cache.get("lfm2.5-vl-1.6b", "C1_plain", "v0", None, qids[0])["effort"] == "none"


def test_estimate_uses_assumptions_then_measured_data(tmp_path):
    qids, questions, img_fn, build = _runner_env(tmp_path, n=6)
    cache = ResponseCache(tmp_path / "cache")
    lines = estimate_run(["claude-haiku-5-5"], ["C1_plain"], qids, effort_override=None, config=CFG, cache=cache,
                         questions=questions, image_path_fn=img_fn, prompt_builder=build)
    (ln,) = lines
    assert "[ASSUMPTION]" in ln.basis and ln.n_todo == 6
    est = CFG["estimation"]
    assert ln.output_per_item == est["assumed_output_tokens"]["C1_plain"] + est["assumed_thinking_tokens"]["low"]
    assert ln.input_per_item > images.visual_tokens(500, 400)
    for q in qids[:5]:
        cache.put(make_record(model="claude-haiku-5-5", condition="C1_plain", prompt_version="v0", effort="low",
                              question_id=q, text="t", input_tokens=1000, output_tokens=400, thinking_tokens=300,
                              latency_ms=1.0, cost_usd=0.0003))
    (ln2,) = estimate_run(["claude-haiku-5-5"], ["C1_plain"], qids, effort_override=None, config=CFG, cache=cache,
                          questions=questions, image_path_fn=img_fn, prompt_builder=build)
    assert ln2.basis.startswith("measured") and ln2.n_cached == 5 and ln2.n_todo == 1
    assert ln2.usd_per_item == pytest.approx((1000 * 0.10 + 400 * 0.50) / 1e6)


# ---------------------------------------------------------------------------------------------
# Cost projection + plan cuts
# ---------------------------------------------------------------------------------------------
def _flat_stats(per_model_out):
    def lookup(model, cond, effort):
        out = per_model_out[model] * (4 if effort == "high" else 1)
        return TokenStats(n=50, input_tokens=1000.0, output_tokens=out, thinking_tokens=out / 2, basis="measured (test)")

    return lookup


def _per_item(model, out, batch=True):
    return cost_usd(CFG["models"][model]["pricing"], 1000, out, batch=batch)


def test_projection_without_cuts_when_it_fits():
    look = _flat_stats({m: 200 for m in CLAUDE})
    p = project_costs(CFG, look, n_full=1500, spent_usd=5.0, max_usd=1000.0, default_input_tokens=1000)
    assert p.fits and p.applied_cuts == []
    full = sum(_per_item(m, 200) * 1500 * 3 for m in CLAUDE)
    abl_high = _per_item("claude-sonnet-5-5", 800) * 200
    assert p.total_usd == pytest.approx(full + abl_high)
    low_line = [ln for ln in p.lines if ln.part == "ablation" and ln.effort == "low"][0]
    assert low_line.n_items == 0 and "reused" in low_line.basis


def test_projection_applies_cuts_in_plan_order_until_it_fits():
    look = _flat_stats({m: 200 for m in CLAUDE})
    full_each = {m: _per_item(m, 200) * 3 for m in CLAUDE}  # $ per item over the three conditions
    abl_item = _per_item("claude-sonnet-5-5", 800)
    base_total = sum(v * 1500 for v in full_each.values()) + abl_item * 200
    after_fable = base_total - full_each["claude-fable-5-2"] * 1000
    after_opus = after_fable - full_each["claude-opus-5-5"] * 1000
    # budget between "after cut 1" and "after cut 2" -> exactly two cuts
    max_usd = (after_fable + after_opus) / 2
    p = project_costs(CFG, look, n_full=1500, spent_usd=0.0, max_usd=max_usd, default_input_tokens=1000)
    assert p.applied_cuts == ["Fable 5.2 -> 500 items", "Opus 5.5 -> 500 items"]
    assert p.fits and p.total_usd == pytest.approx(after_opus)
    n_by_model = {ln.model: ln.n_items for ln in p.lines if ln.part == "full_run"}
    assert n_by_model["claude-fable-5-2"] == 500 and n_by_model["claude-opus-5-5"] == 500
    assert n_by_model["claude-sonnet-5-5"] == 1500


def test_projection_reports_when_all_cuts_are_not_enough():
    look = _flat_stats({m: 200 for m in CLAUDE})
    p = project_costs(CFG, look, n_full=1500, spent_usd=0.0, max_usd=0.01, default_input_tokens=1000)
    assert p.applied_cuts == ["Fable 5.2 -> 500 items", "Opus 5.5 -> 500 items", "effort ablation -> 100 items"]
    assert not p.fits
    high = [ln for ln in p.lines if ln.part == "ablation" and ln.effort == "high"][0]
    assert high.n_items == 100


def test_projection_counts_already_spent_money():
    look = _flat_stats({m: 200 for m in CLAUDE})
    free = project_costs(CFG, look, n_full=1500, spent_usd=0.0, max_usd=10_000, default_input_tokens=1000)
    p = project_costs(CFG, look, n_full=1500, spent_usd=10_000 - free.total_usd + 1, max_usd=10_000,
                      default_input_tokens=1000)
    assert p.applied_cuts == ["Fable 5.2 -> 500 items"]


def test_stats_for_high_effort_derives_from_low_measurement(tmp_path):
    cache = ResponseCache(tmp_path)
    for i in range(5):
        cache.put(make_record(model="claude-sonnet-5-5", condition="C3_guide", prompt_version="v0", effort="low",
                              question_id=f"q{i}", text="t", input_tokens=1200, output_tokens=500, thinking_tokens=300,
                              latency_ms=1.0, cost_usd=0.01))
    st = stats_for(cache, CFG, "claude-sonnet-5-5", "C3_guide", "high")
    mult = CFG["estimation"]["high_effort_thinking_multiplier"]
    assert st.thinking_tokens == pytest.approx(300 * mult)
    assert st.output_tokens == pytest.approx(200 + 300 * mult)
    assert "[ASSUMPTION]" in st.basis
    assert stats_for(cache, CFG, "claude-sonnet-5-5", "C3_guide", "low").basis.startswith("measured")
    assert stats_for(cache, CFG, "claude-opus-5-5", "C3_guide", "low").basis == "[ASSUMPTION]"
