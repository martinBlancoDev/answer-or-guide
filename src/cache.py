"""Append-only JSONL response cache (Track B). "Never pay twice."

Layout (docs/CONTRACTS.md): one file per model + condition,
    results/cache/<model_id>/<condition>.jsonl          (gitignored: outputs may transcribe private text)
Key:
    f"{model_id}|{condition}|{prompt_version}|{effort}|{question_id}"
Record:
    {key, model, condition, prompt_version, effort, question_id, text, input_tokens, output_tokens,
     thinking_tokens, latency_ms, cost_usd, source: "sync"|"batch", timestamp, error, meta}
    `meta` (extension, optional) holds diagnostics: stop_reason, visual_tokens, message_id, attempts, batch_id...

Guarantees
* Append-only. Each record is one line written with flush + fsync, so a crash loses at most the line
  being written.
* A truncated last line (crash mid-write) is skipped on load, and the next append first terminates it
  with a newline so it cannot glue onto (and corrupt) the new record.
* Latest success wins: for each key the most recent record with `error is None` is the answer.
  Keys whose records are all errors are "failed" -> callers retry them. Successes are never retried.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping

from src.spend import effort_key, repo_root

log = logging.getLogger(__name__)

RECORD_FIELDS = (
    "key",
    "model",
    "condition",
    "prompt_version",
    "effort",
    "question_id",
    "text",
    "input_tokens",
    "output_tokens",
    "thinking_tokens",
    "latency_ms",
    "cost_usd",
    "source",
    "timestamp",
    "error",
)


def make_key(model_id: str, condition: str, prompt_version: str, effort: str | None, question_id: str) -> str:
    return f"{model_id}|{condition}|{prompt_version}|{effort_key(effort)}|{question_id}"


def make_record(
    *,
    model: str,
    condition: str,
    prompt_version: str,
    effort: str | None,
    question_id: str,
    text: str = "",
    input_tokens: int = 0,
    output_tokens: int = 0,
    thinking_tokens: int = 0,
    latency_ms: float | None = 0.0,
    cost_usd: float = 0.0,
    source: str = "sync",
    error: str | None = None,
    meta: Mapping[str, Any] | None = None,
    timestamp: str | None = None,
) -> dict[str, Any]:
    if source not in ("sync", "batch"):
        raise ValueError(f"source must be 'sync' or 'batch', got {source!r}")
    rec: dict[str, Any] = {
        "key": make_key(model, condition, prompt_version, effort, question_id),
        "model": model,
        "condition": condition,
        "prompt_version": prompt_version,
        "effort": effort_key(effort),
        "question_id": question_id,
        "text": text,
        "input_tokens": int(input_tokens),
        "output_tokens": int(output_tokens),
        "thinking_tokens": int(thinking_tokens),
        # None for batch results: per-item latency is not observable inside a batch (use sync pilot latencies).
        "latency_ms": None if latency_ms is None else float(latency_ms),
        "cost_usd": float(cost_usd),
        "source": source,
        "timestamp": timestamp or datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "error": error,
    }
    if meta:
        rec["meta"] = dict(meta)
    return rec


@dataclass
class _FileIndex:
    mtime_ns: int = -1
    size: int = -1
    success: dict[str, dict[str, Any]] = field(default_factory=dict)
    failed: dict[str, dict[str, Any]] = field(default_factory=dict)
    n_lines: int = 0
    n_bad_lines: int = 0


class ResponseCache:
    """JSONL cache rooted at `results/cache` (override `root` in tests)."""

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = Path(root) if root else repo_root() / "results" / "cache"
        self._index: dict[Path, _FileIndex] = {}

    # -- paths ---------------------------------------------------------------------------------
    def path_for(self, model_id: str, condition: str) -> Path:
        return self.root / model_id / f"{condition}.jsonl"

    # -- loading -------------------------------------------------------------------------------
    @staticmethod
    def iter_file(path: Path) -> Iterator[dict[str, Any]]:
        """Yield valid records; skip blank / truncated / corrupt lines with a warning."""
        if not path.exists():
            return
        with open(path, "rb") as f:
            for lineno, raw in enumerate(f, start=1):
                line = raw.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    log.warning("cache: skipping unreadable line %d in %s (truncated write?)", lineno, path)
                    continue
                if not isinstance(rec, dict) or "key" not in rec:
                    log.warning("cache: skipping malformed record at line %d in %s", lineno, path)
                    continue
                yield rec

    def _load(self, path: Path) -> _FileIndex:
        st = path.stat() if path.exists() else None
        idx = self._index.get(path)
        if idx is not None and st is not None and idx.mtime_ns == st.st_mtime_ns and idx.size == st.st_size:
            return idx
        if idx is not None and st is None and idx.size == -1:
            return idx
        idx = _FileIndex()
        if st is not None:
            idx.mtime_ns, idx.size = st.st_mtime_ns, st.st_size
            for rec in self.iter_file(path):
                idx.n_lines += 1
                self._index_record(idx, rec)
        self._index[path] = idx
        return idx

    @staticmethod
    def _index_record(idx: _FileIndex, rec: Mapping[str, Any]) -> None:
        key = rec["key"]
        if rec.get("error") is None:
            idx.success[key] = dict(rec)  # later lines overwrite earlier ones -> latest success wins
            idx.failed.pop(key, None)
        elif key not in idx.success:
            idx.failed[key] = dict(rec)

    # -- queries -------------------------------------------------------------------------------
    def get(self, model_id: str, condition: str, prompt_version: str, effort: str | None, question_id: str):
        """Latest successful record for this key, or None (missing or only failures)."""
        key = make_key(model_id, condition, prompt_version, effort, question_id)
        return self._load(self.path_for(model_id, condition)).success.get(key)

    def has_success(self, model_id: str, condition: str, prompt_version: str, effort: str | None, question_id: str) -> bool:
        return self.get(model_id, condition, prompt_version, effort, question_id) is not None

    def successes(self, model_id: str, condition: str) -> dict[str, dict[str, Any]]:
        return dict(self._load(self.path_for(model_id, condition)).success)

    def failures(self, model_id: str, condition: str) -> dict[str, dict[str, Any]]:
        return dict(self._load(self.path_for(model_id, condition)).failed)

    def all_successes(self) -> Iterator[dict[str, Any]]:
        """Every successful record across all model/condition files."""
        if not self.root.exists():
            return
        for path in sorted(self.root.glob("*/*.jsonl")):
            yield from self._load(path).success.values()

    # -- writing -------------------------------------------------------------------------------
    def put(self, record: Mapping[str, Any]) -> None:
        missing = [k for k in RECORD_FIELDS if k not in record]
        if missing:
            raise ValueError(f"cache record missing fields: {missing}")
        expected_key = make_key(
            record["model"], record["condition"], record["prompt_version"], record["effort"], record["question_id"]
        )
        if record["key"] != expected_key:
            raise ValueError(f"record key {record['key']!r} does not match its fields ({expected_key!r})")
        path = self.path_for(record["model"], record["condition"])
        path.parent.mkdir(parents=True, exist_ok=True)
        idx = self._load(path)  # bring the index up to date BEFORE writing, then update incrementally
        line = (json.dumps(record, ensure_ascii=False, sort_keys=False) + "\n").encode("utf-8")
        with open(path, "ab+") as f:
            f.seek(0, os.SEEK_END)
            if f.tell() > 0:
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":  # previous write was truncated: terminate it first
                    f.seek(0, os.SEEK_END)
                    f.write(b"\n")
            f.seek(0, os.SEEK_END)
            f.write(line)
            f.flush()
            os.fsync(f.fileno())
        # keep the in-memory index in sync without re-reading the file
        idx.n_lines += 1
        self._index_record(idx, record)
        st = path.stat()
        idx.mtime_ns, idx.size = st.st_mtime_ns, st.st_size
