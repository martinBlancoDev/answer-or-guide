"""Tests for src/batch.py with a fake Message Batches API (no network)."""

from __future__ import annotations

import sys
from pathlib import Path

# Make `src` importable without a conftest/pyproject change (orchestrator-owned): repo root on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import copy
import io
import json
import random
from collections import namedtuple
from types import SimpleNamespace

import anthropic
import pytest
from PIL import Image

from src.batch import BatchManager, PlannedItem, chunk_items, custom_id_for
from src.cache import ResponseCache, make_record
from src.spend import BudgetExceeded, SpendTracker, cost_usd, load_models_config

PromptSpec = namedtuple("PromptSpec", "system user version")
CFG = load_models_config()


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    class _Boom:
        def __init__(self, *a, **k):
            raise RuntimeError("network client constructed in a test")

    monkeypatch.setattr(anthropic, "Anthropic", _Boom)


def _msg(text, inp=1000, out=150, think=100):
    return SimpleNamespace(
        id="msg", model="fake", stop_reason="end_turn", stop_details=None,
        content=[SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(input_tokens=inp, output_tokens=out,
                              output_tokens_details=SimpleNamespace(thinking_tokens=think),
                              cache_read_input_tokens=0, cache_creation_input_tokens=0),
    )


class FakeBatches:
    def __init__(self):
        self.created = []  # list of request lists
        self.status = {}  # batch_id -> list of processing_status values to return in order
        self.outcomes = {}  # custom_id -> "succeeded" | "errored" | "expired"

    def create(self, *, requests):
        requests = list(requests)
        bid = f"msgbatch_{len(self.created) + 1:03d}"
        self.created.append((bid, requests))
        self.status[bid] = ["in_progress", "ended"]
        return SimpleNamespace(id=bid, processing_status="in_progress", created_at="2026-12-13T10:00:00Z",
                               expires_at="2026-12-14T10:00:00Z")

    def _requests(self, bid):
        return dict(self.created)[bid]

    def retrieve(self, bid):
        seq = self.status[bid]
        st = seq.pop(0) if len(seq) > 1 else seq[0]
        n = len(self._requests(bid))
        done = n if st == "ended" else n // 2
        counts = SimpleNamespace(processing=n - done, succeeded=done, errored=0, canceled=0, expired=0)
        return SimpleNamespace(id=bid, processing_status=st, request_counts=counts, ended_at=None)

    def results(self, bid):
        out = []
        for req in self._requests(bid):
            cid = req["custom_id"]
            kind = self.outcomes.get(cid, "succeeded")
            if kind == "succeeded":
                r = SimpleNamespace(type="succeeded", message=_msg(f"answer {cid}"))
            elif kind == "errored":
                r = SimpleNamespace(type="errored", error=SimpleNamespace(
                    type="error", error=SimpleNamespace(type="api_error", message="Internal server error")))
            else:
                r = SimpleNamespace(type=kind)
            out.append(SimpleNamespace(custom_id=cid, result=r))
        random.Random(0).shuffle(out)  # results come back in ANY order
        return out


class FakeClient:
    def __init__(self):
        self.messages = SimpleNamespace(batches=FakeBatches(), create=self._no_sync)

    @staticmethod
    def _no_sync(**_):
        raise AssertionError("batch code must not make synchronous calls")


def _env(tmp_path, n=4):
    qids = [f"VizWiz_val_{i:08d}" for i in range(1, n + 1)]
    for q in qids:
        p = tmp_path / "img" / f"{q}.jpg"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (560, 420), (10, 200, 30)).save(p, format="JPEG", quality=90)
    questions = {q: f"question {q}" for q in qids}
    build = lambda cond, question: PromptSpec(system="sys", user=f"[{cond}] {question}", version="v0")  # noqa: E731
    return qids, questions, (lambda q: tmp_path / "img" / f"{q}.jpg"), build


def _mgr(tmp_path, max_usd=120.0, config=CFG):
    spend = SpendTracker(tmp_path / "results" / "spend.csv", max_usd=max_usd)
    return BatchManager(config=config, cache=ResponseCache(tmp_path / "cache"), spend=spend, client=FakeClient(),
                        sleep=lambda s: None, out=io.StringIO())


def _submit(mgr, qids, questions, img_fn, build, confirm=True, models=("claude-haiku-5-5",), conds=("C1_plain",), effort=None):
    return mgr.submit(list(models), list(conds), qids, split="eval.json", effort_override=effort, confirm=confirm,
                      questions=questions, image_path_fn=img_fn, prompt_builder=build, prepare_fn=lambda p: p)


# ---------------------------------------------------------------------------------------------
def test_custom_id_rules():
    assert custom_id_for("VizWiz_val_00000123") == "VizWiz_val_00000123"
    bad = custom_id_for("VizWiz val/00000123")
    assert bad.startswith("q_") and len(bad) <= 64
    assert custom_id_for("x" * 65) != "x" * 65


def test_chunking_respects_count_and_bytes():
    items = [PlannedItem(f"c{i}", f"q{i}", Path("x"), "u", None, "v0", size_bytes=100, est_input_tokens=1) for i in range(7)]
    assert [len(c) for c in chunk_items(items, max_requests=3, max_bytes=10_000)] == [3, 3, 1]
    assert [len(c) for c in chunk_items(items, max_requests=100, max_bytes=250)] == [2, 2, 2, 1]
    with pytest.raises(ValueError):
        chunk_items(items, max_requests=100, max_bytes=50)


def test_submit_without_confirm_only_estimates(tmp_path):
    qids, questions, img_fn, build = _env(tmp_path)
    mgr = _mgr(tmp_path)
    assert _submit(mgr, qids, questions, img_fn, build, confirm=False) == []
    assert mgr.client.messages.batches.created == []
    out = mgr.out.getvalue()
    assert "ESTIMATED total" in out and "remaining budget" in out and "STOP" in out


def test_submit_builds_valid_requests_and_persists_metadata(tmp_path):
    qids, questions, img_fn, build = _env(tmp_path)
    mgr = _mgr(tmp_path)
    (bid,) = _submit(mgr, qids, questions, img_fn, build, models=("claude-sonnet-5-5",), conds=("C3_guide",))
    created_id, reqs = mgr.client.messages.batches.created[0]
    assert created_id == bid and [r["custom_id"] for r in reqs] == qids
    p = reqs[0]["params"]
    assert p["model"] == "claude-sonnet-5-5" and p["output_config"] == {"effort": "low"}
    assert p["thinking"] == {"type": "adaptive"} and p["system"] == "sys"
    assert p["messages"][0]["content"][0]["type"] == "image"
    for forbidden in ("stream", "speed", "fallbacks"):
        assert forbidden not in p
    meta = json.loads((mgr.batches_dir / f"{bid}.json").read_text())
    assert meta["status"] == "submitted" and meta["custom_ids"] == {q: q for q in qids}
    assert meta["model"] == "claude-sonnet-5-5" and meta["prompt_version"] == "v0" and meta["effort"] == "low"
    assert mgr.spend.reserved() == pytest.approx(meta["estimated_cost_usd"]) and meta["estimated_cost_usd"] > 0
    assert not list(mgr.batches_dir.glob("_pending_*.json"))
    # a second submit must not resend in-flight items
    assert _submit(mgr, qids, questions, img_fn, build, models=("claude-sonnet-5-5",), conds=("C3_guide",)) == []
    assert len(mgr.client.messages.batches.created) == 1


def test_submit_respects_budget_cap(tmp_path):
    qids, questions, img_fn, build = _env(tmp_path)
    mgr = _mgr(tmp_path, max_usd=0.0)
    with pytest.raises(BudgetExceeded):
        _submit(mgr, qids, questions, img_fn, build, models=("claude-fable-5-2",))
    assert mgr.client.messages.batches.created == []


def test_submit_splits_into_several_batches(tmp_path):
    qids, questions, img_fn, build = _env(tmp_path, n=5)
    cfg = copy.deepcopy(CFG)
    cfg["batch"]["max_requests_per_batch"] = 2
    mgr = _mgr(tmp_path, config=cfg)
    ids = _submit(mgr, qids, questions, img_fn, build)
    assert len(ids) == 3
    assert [len(r) for _, r in mgr.client.messages.batches.created] == [2, 2, 1]


def test_submit_skips_cached_successes(tmp_path):
    qids, questions, img_fn, build = _env(tmp_path)
    mgr = _mgr(tmp_path)
    mgr.cache.put(make_record(model="claude-haiku-5-5", condition="C1_plain", prompt_version="v0", effort="low",
                              question_id=qids[0], text="cached", source="sync"))
    _submit(mgr, qids, questions, img_fn, build)
    (_, reqs), = mgr.client.messages.batches.created
    assert [r["custom_id"] for r in reqs] == qids[1:]


def test_poll_download_cache_spend_and_resubmit_only_failures(tmp_path):
    qids, questions, img_fn, build = _env(tmp_path)
    mgr = _mgr(tmp_path)
    fb = mgr.client.messages.batches
    fb.outcomes = {qids[1]: "errored", qids[3]: "expired"}
    (bid,) = _submit(mgr, qids, questions, img_fn, build)
    sleeps = []
    mgr.sleep = sleeps.append
    mgr.poll()
    assert len(sleeps) == 1  # one wait between "in_progress" and "ended"
    meta = json.loads((mgr.batches_dir / f"{bid}.json").read_text())
    assert meta["status"] == "downloaded" and meta["spend_logged"] and mgr.spend.reserved() == 0
    ok = mgr.cache.get("claude-haiku-5-5", "C1_plain", "v0", "low", qids[0])
    assert ok["source"] == "batch" and ok["text"] == f"answer {qids[0]}" and ok["latency_ms"] is None
    per_item = cost_usd(CFG["models"]["claude-haiku-5-5"]["pricing"], 1000, 150, batch=True)
    assert ok["cost_usd"] == pytest.approx(per_item) and ok["thinking_tokens"] == 100
    assert not mgr.cache.has_success("claude-haiku-5-5", "C1_plain", "v0", "low", qids[1])
    fails = mgr.cache.failures("claude-haiku-5-5", "C1_plain")
    assert any("api_error" in r["error"] for r in fails.values())
    (row,) = mgr.spend.rows()
    assert row["source"] == "batch" and row["n_items"] == "2" and row["note"] == f"batch:{bid}"
    assert float(row["cost_usd"]) == pytest.approx(2 * per_item)
    # re-download is idempotent (no double spend row)
    mgr.download(bid)
    assert len(mgr.spend.rows()) == 1
    # resubmit sends only the errored + expired items
    fb.outcomes = {}
    _submit(mgr, qids, questions, img_fn, build)
    _, reqs2 = fb.created[-1]
    assert sorted(r["custom_id"] for r in reqs2) == sorted([qids[1], qids[3]])


def test_download_after_crash_does_not_double_log(tmp_path):
    qids, questions, img_fn, build = _env(tmp_path, n=2)
    mgr = _mgr(tmp_path)
    (bid,) = _submit(mgr, qids, questions, img_fn, build)
    mgr.download(bid)
    # simulate a crash after logging spend but before the metadata flag was saved
    meta_path = mgr.batches_dir / f"{bid}.json"
    meta = json.loads(meta_path.read_text())
    meta.update(spend_logged=False, results_downloaded=False, status="submitted")
    meta_path.write_text(json.dumps(meta))
    mgr.download(bid)
    assert len(mgr.spend.rows()) == 1


def test_submit_skips_missing_images_without_crashing(tmp_path):
    qids, questions, img_fn, build = _env(tmp_path)
    (tmp_path / "img" / f"{qids[2]}.jpg").unlink()

    def prepare(p):
        if not Path(p).exists():
            raise FileNotFoundError(p)
        return p

    mgr = _mgr(tmp_path)
    mgr.submit(["claude-haiku-5-5"], ["C1_plain"], qids, split="eval.json", effort_override=None, confirm=True,
               questions=questions, image_path_fn=img_fn, prompt_builder=build, prepare_fn=prepare)
    (_, reqs), = mgr.client.messages.batches.created
    assert qids[2] not in [r["custom_id"] for r in reqs] and len(reqs) == 3
    assert "1 items skipped (original image missing)" in mgr.out.getvalue()


def test_eta_estimate():
    meta = {"created_at": "2026-12-13T10:00:00+00:00",
            "request_counts": {"processing": 300, "succeeded": 100, "errored": 0, "canceled": 0, "expired": 0}}
    from datetime import datetime, timezone

    now = datetime(2026, 12, 13, 10, 10, tzinfo=timezone.utc)  # 10 min for 100 -> 30 min for 300
    assert BatchManager.eta_seconds(meta, now) == pytest.approx(1800)
