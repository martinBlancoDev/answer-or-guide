"""Message Batches API driver for the full runs (Track B). 50% cheaper, asynchronous (<= 24 h).

    # 1) build + estimate only (prints estimated cost and remaining budget, then STOPS)
    uv run python -m src.batch submit --models claude-haiku-5-5 --split eval.json
    # 2) actually create the batch(es) - explicit confirmation required
    uv run python -m src.batch submit --models claude-haiku-5-5 --split eval.json --confirm
    # 3) poll all open batches (ETA), download results into the cache when they end
    uv run python -m src.batch poll
    # 4) after failures: re-run the same `submit` command -> only missing / errored items are sent
    uv run python -m src.batch status

Design
* One batch per (model, condition, effort, prompt_version) chunk; `custom_id` = question_id (must match
  `^[a-zA-Z0-9_-]{1,64}$`, else a hash). Results come back in ANY order -> matched by custom_id.
* Requests skip cached successes and items already in an open (not yet downloaded) batch -> never pay twice.
* Split into several batches so each stays under 100,000 requests and 85% of 256 MB.
* `results/batches/<batch_id>.json` holds everything needed to resume polling/downloading after a crash.
  A `_pending_*.json` intent file (with the reserved estimate) is written *before* the create call.
* While a batch is open its estimate x reserve_factor is reserved against MAX_USD (`src.spend`).
* On download: succeeded -> cache record (source="batch"), errored/canceled/expired (not billed) -> error
  record (retried by the next submit). Spend is logged once per batch from returned usage at batch prices.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from src.cache import ResponseCache, make_record
from src.models.claude import ClaudeClient, _get
from src.runner import (
    MODEL_CONDITIONS,
    _select,
    default_image_path_fn,
    default_prompt_builder,
    load_questions,
    load_split,
    model_effort,
    setup_logging,
    stats_for,
)
from src.spend import BudgetExceeded, SpendTracker, effort_key, load_models_config, model_config, prices_for, repo_root

log = logging.getLogger("batch")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _parse_iso(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def custom_id_for(question_id: str, pattern: str = r"^[a-zA-Z0-9_-]{1,64}$") -> str:
    if re.fullmatch(pattern, question_id):
        return question_id
    return "q_" + hashlib.sha1(question_id.encode("utf-8")).hexdigest()[:40]


@dataclass
class PlannedItem:
    """A request to be sent (params are materialised per chunk to keep memory bounded)."""

    custom_id: str
    question_id: str
    image_path: Path
    user: str
    system: str | None
    prompt_version: str
    size_bytes: int  # estimated serialized size of {"custom_id", "params"}
    est_input_tokens: int


def estimate_request_bytes(image_path: Path, user: str, system: str | None) -> int:
    b64 = 4 * math.ceil(image_path.stat().st_size / 3)
    text = len(json.dumps(user)) + (len(json.dumps(system)) if system else 0)
    return b64 + text + 1024  # JSON framing, model name, config fields


def chunk_items(items: Sequence[PlannedItem], max_requests: int, max_bytes: int) -> list[list[PlannedItem]]:
    chunks: list[list[PlannedItem]] = []
    cur: list[PlannedItem] = []
    cur_bytes = 0
    for it in items:
        if it.size_bytes > max_bytes:
            raise ValueError(f"{it.question_id}: single request ({it.size_bytes} B) exceeds the batch byte limit {max_bytes}")
        if cur and (len(cur) >= max_requests or cur_bytes + it.size_bytes > max_bytes):
            chunks.append(cur)
            cur, cur_bytes = [], 0
        cur.append(it)
        cur_bytes += it.size_bytes
    if cur:
        chunks.append(cur)
    return chunks


class BatchManager:
    def __init__(
        self,
        *,
        config: Mapping[str, Any] | None = None,
        cache: ResponseCache | None = None,
        spend: SpendTracker | None = None,
        client: Any = None,
        batches_dir: str | Path | None = None,
        sleep: Callable[[float], None] = time.sleep,
        out=sys.stdout,
    ) -> None:
        self.config = config or load_models_config()
        self.cache = cache or ResponseCache()
        self.spend = spend or SpendTracker()
        self._client = client
        self.batches_dir = Path(batches_dir) if batches_dir else self.spend.batches_dir
        self.sleep = sleep
        self.out = out
        self.bcfg = dict(self.config["batch"])

    # -- collaborators -------------------------------------------------------------------------
    @property
    def client(self) -> Any:
        if self._client is None:
            from src.spend import load_env

            load_env()
            import anthropic

            self._client = anthropic.Anthropic(max_retries=2)  # control-plane calls (create/retrieve/results)
        return self._client

    def claude(self, model: str, effort: str | None) -> ClaudeClient:
        # used for request building + response parsing only; never calls messages.create
        return ClaudeClient(model, effort, config=self.config, client=self._client, spend=self.spend, budget_guard=False)

    def say(self, msg: str) -> None:
        print(msg, file=self.out)
        log.info(msg)

    # -- metadata --------------------------------------------------------------------------------
    def meta_path(self, batch_id: str) -> Path:
        return self.batches_dir / f"{batch_id}.json"

    def load_meta(self, batch_id: str) -> dict[str, Any]:
        return json.loads(self.meta_path(batch_id).read_text(encoding="utf-8"))

    def save_meta(self, meta: Mapping[str, Any], path: Path | None = None) -> None:
        path = path or self.meta_path(meta["batch_id"])
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=1)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

    def all_meta(self) -> list[dict[str, Any]]:
        if not self.batches_dir.exists():
            return []
        out = []
        for p in sorted(self.batches_dir.glob("*.json")):
            try:
                out.append(json.loads(p.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                log.warning("unreadable batch metadata %s", p)
        return out

    def open_batches(self) -> list[dict[str, Any]]:
        """Created batches whose results are not downloaded yet."""
        return [m for m in self.all_meta() if m.get("batch_id") and m.get("status") == "submitted"]

    def inflight_qids(self, model: str, condition: str, effort: str | None, prompt_version: str) -> set[str]:
        ids: set[str] = set()
        for m in self.all_meta():
            if m.get("status") not in ("submitted", "pending_create"):
                continue
            if (m.get("model"), m.get("condition"), m.get("effort"), m.get("prompt_version")) == (
                model, condition, effort_key(effort), prompt_version,
            ):
                ids.update(m.get("custom_ids", {}).values())
        return ids

    # -- planning --------------------------------------------------------------------------------
    def plan(
        self,
        model: str,
        condition: str,
        qids: Sequence[str],
        *,
        effort: str | None,
        questions: Mapping[str, str],
        image_path_fn: Callable[[str], Path],
        prompt_builder: Callable[[str, str], Any],
        prepare_fn: Callable[[Path], Path],
    ) -> tuple[list[PlannedItem], dict[str, int]]:
        claude = self.claude(model, effort)
        pattern = self.bcfg.get("custom_id_pattern", r"^[a-zA-Z0-9_-]{1,64}$")
        counts = {"cached": 0, "inflight": 0, "planned": 0, "missing_image": 0}
        inflight_cache: dict[str, set[str]] = {}
        items: list[PlannedItem] = []
        seen_cids: set[str] = set()
        for qid in qids:
            spec = prompt_builder(condition, questions[qid])
            if self.cache.has_success(model, condition, spec.version, effort, qid):
                counts["cached"] += 1
                continue
            if spec.version not in inflight_cache:
                inflight_cache[spec.version] = self.inflight_qids(model, condition, effort, spec.version)
            if qid in inflight_cache[spec.version]:
                counts["inflight"] += 1
                continue
            cid = custom_id_for(qid, pattern)
            if cid in seen_cids:
                raise ValueError(f"duplicate custom_id {cid!r} (duplicate question_id in split?)")
            try:
                img = Path(prepare_fn(image_path_fn(qid)))
            except FileNotFoundError as e:
                counts["missing_image"] += 1
                log.warning("skipping %s: %s", qid, e)
                continue
            seen_cids.add(cid)
            items.append(
                PlannedItem(
                    custom_id=cid, question_id=qid, image_path=img, user=spec.user, system=spec.system,
                    prompt_version=spec.version, size_bytes=estimate_request_bytes(img, spec.user, spec.system),
                    est_input_tokens=claude.estimate_input_tokens(img, spec.user, spec.system),
                )
            )
            counts["planned"] += 1
        return items, counts

    def estimate_cost(self, model: str, condition: str, effort: str | None, items: Sequence[PlannedItem]) -> tuple[float, str]:
        pricing = model_config(model, self.config)["pricing"]
        st = stats_for(self.cache, self.config, model, condition, effort)
        total = 0.0
        for it in items:
            p = prices_for(pricing, batch=True, prompt_tokens=it.est_input_tokens)
            total += (it.est_input_tokens * p.input + st.output_tokens * p.output) / 1_000_000
        basis = f"input from image sizes + prompt chars [ASSUMPTION chars/token]; output {st.output_tokens:.0f} tok/item ({st.basis})"
        return total, basis

    # -- submit ----------------------------------------------------------------------------------
    def submit(
        self,
        models: Sequence[str],
        conditions: Sequence[str],
        qids: Sequence[str],
        *,
        split: str,
        effort_override: str | None,
        confirm: bool,
        questions: Mapping[str, str],
        image_path_fn: Callable[[str], Path],
        prompt_builder: Callable[[str, str], Any],
        prepare_fn: Callable[[Path], Path] | None = None,
    ) -> list[str]:
        from src.images import prepare as default_prepare

        prepare_fn = prepare_fn or default_prepare
        max_req = int(self.bcfg["max_requests_per_batch"])
        max_bytes = int(int(self.bcfg["max_batch_bytes"]) * float(self.bcfg.get("safety_fraction", 0.85)))
        reserve_factor = float(self.bcfg.get("reserve_factor", 1.0))

        plans = []
        grand_total = 0.0
        self.say(f"\n=== Batch plan: split={split} ({len(qids)} items), batch prices ===")
        for model in models:
            if model_config(model, self.config).get("provider") != "anthropic":
                raise ValueError(f"{model} is not an Anthropic model; the Batches API does not apply")
            effort = model_effort(model, effort_override, self.config)
            for cond in conditions:
                items, counts = self.plan(
                    model, cond, qids, effort=effort, questions=questions, image_path_fn=image_path_fn,
                    prompt_builder=prompt_builder, prepare_fn=prepare_fn,
                )
                cost, basis = self.estimate_cost(model, cond, effort, items)
                chunks = chunk_items(items, max_req, max_bytes) if items else []
                grand_total += cost
                plans.append((model, cond, effort, items, chunks, cost))
                self.say(
                    f"{model:<20}{cond:<12}effort={effort_key(effort):<5} send={counts['planned']:>5} "
                    f"cached={counts['cached']:>5} in-flight={counts['inflight']:>4} batches={len(chunks)} "
                    f"est=${cost:.4f}\n    basis: {basis}"
                )
                if counts["missing_image"]:
                    self.say(f"    WARNING: {counts['missing_image']} items skipped (original image missing) - "
                             "extract the images, then re-run submit to include them.")
        self.say(
            f"ESTIMATED total ${grand_total:.4f} (reserve x{reserve_factor:g} = ${grand_total * reserve_factor:.4f}) | "
            f"remaining budget ${self.spend.remaining():.4f} of MAX_USD ${self.spend.max_usd:.2f}"
        )
        if not confirm:
            self.say("STOP: nothing submitted. Re-run with --confirm to create these batches.")
            return []
        self.spend.check(grand_total * reserve_factor, what="these batches (estimate x reserve_factor)")

        created: list[str] = []
        for model, cond, effort, items, chunks, cost in plans:
            for chunk in chunks:
                versions = {it.prompt_version for it in chunk}
                if len(versions) != 1:
                    raise ValueError(f"mixed prompt versions in one batch: {versions}")
                chunk_cost, _ = self.estimate_cost(model, cond, effort, chunk)
                created.append(self._create_one(model, cond, effort, versions.pop(), split, chunk, chunk_cost * reserve_factor))
        return created

    def _create_one(
        self, model: str, cond: str, effort: str | None, prompt_version: str, split: str,
        chunk: Sequence[PlannedItem], reserved_usd: float,
    ) -> str:
        claude = self.claude(model, effort)
        meta: dict[str, Any] = {
            "batch_id": None,
            "status": "pending_create",
            "model": model,
            "condition": cond,
            "effort": effort_key(effort),
            "prompt_version": prompt_version,
            "split": split,
            "n_requests": len(chunk),
            "custom_ids": {it.custom_id: it.question_id for it in chunk},
            "estimated_cost_usd": round(reserved_usd, 6),
            "spend_logged": False,
            "results_downloaded": False,
            "local_created_at": _now_iso(),
        }
        pending = self.batches_dir / f"_pending_{uuid.uuid4().hex}.json"
        self.save_meta(meta, pending)  # reservation exists before any money can be committed
        requests = [
            {"custom_id": it.custom_id, "params": claude.build_params(it.image_path, it.user, system=it.system)}
            for it in chunk
        ]
        try:
            batch = self.client.messages.batches.create(requests=requests)
        except Exception:
            pending.unlink(missing_ok=True)
            raise
        meta.update(
            batch_id=_get(batch, "id"),
            status="submitted",
            processing_status=_get(batch, "processing_status"),
            created_at=str(_get(batch, "created_at") or meta["local_created_at"]),
            expires_at=str(_get(batch, "expires_at") or ""),
        )
        self.save_meta(meta)
        pending.unlink(missing_ok=True)
        self.say(f"created batch {meta['batch_id']}: {model} {cond} effort={effort_key(effort)} n={len(chunk)} reserved ${reserved_usd:.4f}")
        return meta["batch_id"]

    # -- polling -------------------------------------------------------------------------------
    def refresh(self, batch_id: str) -> dict[str, Any]:
        meta = self.load_meta(batch_id)
        b = self.client.messages.batches.retrieve(batch_id)
        rc = _get(b, "request_counts")
        meta["processing_status"] = _get(b, "processing_status")
        meta["request_counts"] = {k: int(_get(rc, k, 0) or 0) for k in ("processing", "succeeded", "errored", "canceled", "expired")}
        meta["ended_at"] = str(_get(b, "ended_at") or "") or None
        self.save_meta(meta)
        return meta

    @staticmethod
    def eta_seconds(meta: Mapping[str, Any], now: datetime | None = None) -> float | None:
        rc = meta.get("request_counts") or {}
        done = sum(int(rc.get(k, 0)) for k in ("succeeded", "errored", "canceled", "expired"))
        processing = int(rc.get("processing", 0))
        start = _parse_iso(meta.get("created_at")) or _parse_iso(meta.get("local_created_at"))
        if not start or done == 0:
            return None
        elapsed = ((now or datetime.now(timezone.utc)) - start).total_seconds()
        return processing * elapsed / done if elapsed > 0 else None

    def poll(self, batch_ids: Sequence[str] | None = None, *, interval: float | None = None, once: bool = False) -> None:
        interval = float(interval if interval is not None else self.bcfg.get("poll_interval_s", 60))
        ids = list(batch_ids) if batch_ids else [m["batch_id"] for m in self.open_batches()]
        if not ids:
            self.say("No open batches.")
            return
        from tqdm import tqdm

        total = sum(int(self.load_meta(i)["n_requests"]) for i in ids)
        done_per_batch = {i: 0 for i in ids}
        bar = tqdm(total=total, desc="batches", unit="req", file=self.out)
        try:
            while ids:
                for bid in list(ids):
                    meta = self.refresh(bid)
                    rc = meta["request_counts"]
                    done_per_batch[bid] = sum(rc[k] for k in ("succeeded", "errored", "canceled", "expired"))
                    eta = self.eta_seconds(meta)
                    log.info("%s %s counts=%s eta=%s", bid, meta["processing_status"], rc, eta)
                    bar.set_postfix_str(f"{bid[-8:]} ETA {'?' if eta is None else f'{eta / 60:.0f}m'}")
                    if meta["processing_status"] == "ended":
                        self.download(bid)
                        ids.remove(bid)
                bar.n = min(total, sum(done_per_batch.values()))
                bar.refresh()
                if not ids or once:
                    break
                self.sleep(interval)
        finally:
            bar.close()
        if ids:
            for bid in ids:
                meta = self.load_meta(bid)
                eta = self.eta_seconds(meta)
                self.say(f"{bid}: {meta.get('processing_status')} {meta.get('request_counts')} "
                         f"ETA {'unknown' if eta is None else f'{eta / 60:.1f} min'}")

    # -- download ------------------------------------------------------------------------------
    def download(self, batch_id: str) -> dict[str, Any]:
        meta = self.load_meta(batch_id)
        if meta.get("results_downloaded") and meta.get("spend_logged"):
            self.say(f"{batch_id}: already downloaded and logged")
            return meta
        model, cond, prompt_version = meta["model"], meta["condition"], meta["prompt_version"]
        effort = None if meta["effort"] == "none" else meta["effort"]
        claude = self.claude(model, effort)
        tot = {"succeeded": 0, "errored": 0, "canceled": 0, "expired": 0, "unknown": 0,
               "input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0, "cost_usd": 0.0}
        for result in self.client.messages.batches.results(batch_id):
            cid = _get(result, "custom_id")
            qid = meta["custom_ids"].get(cid)
            if qid is None:
                log.warning("%s: unknown custom_id %r in results", batch_id, cid)
                tot["unknown"] += 1
                continue
            r = _get(result, "result")
            rtype = _get(r, "type")
            already = self.cache.has_success(model, cond, prompt_version, effort, qid)
            if rtype == "succeeded":
                res = claude.result_from_message(_get(r, "message"), latency_ms=0.0, batch=True, extra_raw={"batch_id": batch_id})
                tot["succeeded"] += 1
                tot["input_tokens"] += res.input_tokens
                tot["output_tokens"] += res.output_tokens
                tot["thinking_tokens"] += res.thinking_tokens
                tot["cost_usd"] += res.cost_usd
                if not already:
                    raw = res.raw or {}
                    meta_rec = {k: raw.get(k) for k in ("stop_reason", "stop_details", "message_id", "response_model", "batch_id") if raw.get(k) is not None}
                    self.cache.put(make_record(
                        model=model, condition=cond, prompt_version=prompt_version, effort=effort, question_id=qid,
                        text=res.text, input_tokens=res.input_tokens, output_tokens=res.output_tokens,
                        thinking_tokens=res.thinking_tokens, latency_ms=None, cost_usd=res.cost_usd,
                        source="batch", meta=meta_rec,
                    ))
            else:
                key = rtype if rtype in ("errored", "canceled", "expired") else "unknown"
                tot[key] += 1
                err_obj = _get(_get(r, "error"), "error")
                detail = f": {_get(err_obj, 'type')}: {_get(err_obj, 'message')}" if err_obj is not None else ""
                if not already:
                    self.cache.put(make_record(
                        model=model, condition=cond, prompt_version=prompt_version, effort=effort, question_id=qid,
                        latency_ms=None, source="batch", error=f"batch {rtype}{detail}"[:2000], meta={"batch_id": batch_id},
                    ))
        note = f"batch:{batch_id}"
        if not meta.get("spend_logged") and not self.spend.has_note(note):
            self.spend.log(
                model=model, condition=cond, effort=effort, n_items=tot["succeeded"],
                input_tokens=tot["input_tokens"], output_tokens=tot["output_tokens"],
                thinking_tokens=tot["thinking_tokens"], cost_usd=tot["cost_usd"], source="batch", note=note,
            )
        missing = len(meta["custom_ids"]) - (tot["succeeded"] + tot["errored"] + tot["canceled"] + tot["expired"])
        meta.update(status="downloaded", results_downloaded=True, spend_logged=True,
                    actual_cost_usd=round(tot["cost_usd"], 6), result_totals=tot, downloaded_at=_now_iso())
        self.save_meta(meta)
        failed = tot["errored"] + tot["canceled"] + tot["expired"] + max(0, missing)
        self.say(
            f"{batch_id}: {tot['succeeded']} ok, {tot['errored']} errored, {tot['canceled']} canceled, "
            f"{tot['expired']} expired, {max(0, missing)} missing; cost ${tot['cost_usd']:.4f} (batch prices)"
        )
        if failed:
            self.say(f"  -> {failed} items not done. Re-run the same `submit` command to resend ONLY those.")
        return meta

    # -- status ----------------------------------------------------------------------------------
    def status(self) -> None:
        metas = self.all_meta()
        if not metas:
            self.say("No batches recorded in " + str(self.batches_dir))
        for m in metas:
            self.say(
                f"{m.get('batch_id') or '(pending create)'} {m.get('status'):<14} {m.get('model')} {m.get('condition')} "
                f"effort={m.get('effort')} n={m.get('n_requests')} est=${float(m.get('estimated_cost_usd') or 0):.4f} "
                f"actual={m.get('actual_cost_usd')} {m.get('processing_status') or ''}"
            )
            if m.get("status") == "pending_create":
                self.say("   ^ crashed during create? Check `client.messages.batches.list()` / the Console; "
                         "if no batch exists, delete this _pending_ file to release the reservation.")
        self.say(f"spent ${self.spend.total_spent():.4f} | reserved ${self.spend.reserved():.4f} | "
                 f"remaining ${self.spend.remaining():.4f} of MAX_USD ${self.spend.max_usd:.2f}")


# =============================================================================================
# CLI
# =============================================================================================
def main(argv: Sequence[str] | None = None) -> int:
    cfg = load_models_config()
    claude_models = [m for m, c in cfg["models"].items() if c.get("provider") == "anthropic"]
    ap = argparse.ArgumentParser(description="Message Batches API driver (Track B)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("submit", help="plan + estimate; create batches only with --confirm")
    s.add_argument("--models", nargs="+", default=claude_models)
    s.add_argument("--conditions", nargs="+", default=list(MODEL_CONDITIONS), choices=list(MODEL_CONDITIONS))
    s.add_argument("--split", required=True, help="file in data/splits/, e.g. eval.json")
    s.add_argument("--limit", type=int)
    s.add_argument("--sample", type=int)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--effort", help="override effort (RQ5: --effort high)")
    s.add_argument("--confirm", action="store_true", help="actually create the batches (paid)")
    p = sub.add_parser("poll", help="poll open batches, download when ended")
    p.add_argument("--batch-ids", nargs="*")
    p.add_argument("--interval", type=float)
    p.add_argument("--once", action="store_true")
    d = sub.add_parser("download", help="download results of an ended batch into the cache")
    d.add_argument("--batch-id", required=True)
    sub.add_parser("status", help="list recorded batches and the budget")
    args = ap.parse_args(argv)

    setup_logging("batch")
    mgr = BatchManager(config=cfg)
    if args.cmd == "status":
        mgr.status()
        return 0
    if args.cmd == "poll":
        mgr.poll(args.batch_ids or None, interval=args.interval, once=args.once)
        return 0
    if args.cmd == "download":
        mgr.download(args.batch_id)
        return 0

    qids = _select(load_split(args.split), args.limit, args.sample, args.seed)
    questions = load_questions(qids)
    try:
        mgr.submit(
            args.models, args.conditions, qids, split=args.split, effort_override=args.effort, confirm=args.confirm,
            questions=questions, image_path_fn=default_image_path_fn(), prompt_builder=default_prompt_builder(),
        )
    except BudgetExceeded as e:
        print(f"ABORT: {e}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
