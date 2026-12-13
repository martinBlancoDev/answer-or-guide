"""Validate and merge LFM2.5-VL cache records produced on Kaggle into the local cache (Track D).

    uv run python scripts/kaggle/merge_cache.py path/to/lfm_cache_<stamp>.zip --dry-run
    uv run python scripts/kaggle/merge_cache.py path/to/lfm_cache_<stamp>.zip --split eval.json

Input: the zip written by `scripts/kaggle/kaggle_run.py package` (or a directory with the same files):
    cache/lfm2.5-vl-1.6b/<condition>.jsonl   +   manifest.json

Every record must match the schema of `src/cache.py` exactly (RECORD_FIELDS, key = make_key(...)),
with the local model id, effort "none", a known prompt version and source "sync". Merge policy:
* only successful records (error is None) are merged, unless --include-errors;
* a key that already has a success in results/cache/ is never touched ("never pay twice" also means
  "never silently replace an answer");
* records are appended through ResponseCache.put (fsync per line).
Model outputs are never printed (they may transcribe private text from VizWiz images).
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.cache import RECORD_FIELDS, ResponseCache, make_key  # noqa: E402

CONDITIONS = ("C1_plain", "C2_abstain", "C3_guide")


def local_model_config() -> dict[str, Any]:
    import yaml

    with open(REPO_ROOT / "configs" / "local_model.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def known_prompt_versions() -> set[str]:
    return {p.stem.split("_", 1)[1] for p in (REPO_ROOT / "configs").glob("prompts_v*.yaml")}


def iter_input(path: Path) -> Iterator[tuple[str, dict[str, Any] | None, str | None]]:
    """Yield (source_name, record_or_None, parse_error) for every non-empty JSONL line in a zip or directory."""

    def lines_of(name: str, data: bytes) -> Iterator[tuple[str, dict[str, Any] | None, str | None]]:
        for i, raw in enumerate(io.BytesIO(data), start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                yield f"{name}:{i}", None, f"unreadable line ({type(exc).__name__})"
                continue
            if not isinstance(rec, dict):
                yield f"{name}:{i}", None, "not a JSON object"
                continue
            yield f"{name}:{i}", rec, None

    if path.is_file() and path.suffix == ".zip":
        with zipfile.ZipFile(path) as zf:
            for name in sorted(n for n in zf.namelist() if n.endswith(".jsonl")):
                yield from lines_of(name, zf.read(name))
    elif path.is_dir():  # e.g. a previous Kaggle output attached as input: cache JSONL and/or packaged zips
        for p in sorted(path.rglob("*.jsonl")):
            if "cache" in p.relative_to(path).parts:  # skip logs/*.jsonl (timing files, other schemas)
                yield from lines_of(str(p.relative_to(path)), p.read_bytes())
        for z in sorted(path.rglob("lfm_cache_*.zip")):
            yield from iter_input(z)
    else:
        raise SystemExit(f"Input must be a .zip or a directory: {path}")


def read_manifest(path: Path) -> dict[str, Any] | None:
    try:
        if path.is_file() and path.suffix == ".zip":
            with zipfile.ZipFile(path) as zf:
                names = [n for n in zf.namelist() if n.endswith("manifest.json")]
                return json.loads(zf.read(names[0])) if names else None
        p = next(path.rglob("manifest.json"), None) if path.is_dir() else None
        return json.loads(p.read_text(encoding="utf-8")) if p else None
    except (OSError, ValueError, KeyError):
        return None


def check_preprocessed(manifest: Mapping[str, Any]) -> Counter:
    """Compare Kaggle's preprocessed-image sha256 with the local preprocessed files (if present)."""
    import hashlib

    from src.images import default_out_dir, image_settings

    stats: Counter = Counter()
    hashes = manifest.get("preprocessed_sha256") or {}
    if not hashes:
        print("NOTE: manifest has no preprocessed_sha256; input identity not checked.")
        return stats
    local_dir = default_out_dir()
    for qid, sha in hashes.items():
        p = local_dir / f"{qid}.jpg"
        if not p.exists():
            stats["not_local"] += 1
        elif hashlib.sha256(p.read_bytes()).hexdigest() == sha:
            stats["identical"] += 1
        else:
            stats["different"] += 1
    kaggle_pre = manifest.get("preprocessing") or {}
    local_pil = __import__("PIL").__version__
    print(f"preprocessed inputs vs local: {dict(stats)} (Kaggle Pillow {kaggle_pre.get('pillow_version')}, "
          f"local Pillow {local_pil}; local settings max_long_edge={image_settings().get('max_long_edge')})")
    if stats["different"]:
        print("WARNING: Kaggle fed the model different JPEG bytes than the local pipeline would. "
              "Check the Pillow version / preprocessing settings before merging.")
    return stats


def validate_record(
    rec: Mapping[str, Any],
    *,
    model_id: str,
    prompt_versions: Iterable[str],
    split_ids: set[str] | None = None,
) -> list[str]:
    """Return a list of problems (empty = valid)."""
    problems = [f"missing field {k!r}" for k in RECORD_FIELDS if k not in rec]
    if problems:
        return problems
    if rec["model"] != model_id:
        problems.append(f"model {rec['model']!r} != {model_id!r}")
    if rec["condition"] not in CONDITIONS:
        problems.append(f"unknown condition {rec['condition']!r}")
    if rec["effort"] != "none":
        problems.append(f"effort {rec['effort']!r} != 'none'")
    if rec["prompt_version"] not in set(prompt_versions):
        problems.append(f"unknown prompt_version {rec['prompt_version']!r}")
    if rec["source"] != "sync":
        problems.append(f"source {rec['source']!r} != 'sync'")
    expected = make_key(rec["model"], rec["condition"], rec["prompt_version"], None, rec["question_id"])
    if rec["key"] != expected:
        problems.append("key does not match its fields")
    if split_ids is not None and rec["question_id"] not in split_ids:
        problems.append(f"question_id {rec['question_id']!r} not in the split")
    if rec["error"] is None:
        if not isinstance(rec["text"], str):
            problems.append("text is not a string")
        for k in ("input_tokens", "output_tokens", "thinking_tokens"):
            if not isinstance(rec[k], int) or rec[k] < 0:
                problems.append(f"{k} is not a non-negative int")
        if rec["cost_usd"] != 0:
            problems.append("cost_usd != 0 for a local model")
    return problems


def merge(
    source: Path,
    *,
    cache: ResponseCache | None = None,
    model_id: str | None = None,
    split_ids: set[str] | None = None,
    include_errors: bool = False,
    dry_run: bool = False,
) -> Counter:
    cfg = local_model_config()
    model_id = model_id or cfg["model_id"]
    cache = cache or ResponseCache()
    versions = known_prompt_versions()
    stats: Counter = Counter()
    seen: set[str] = set()
    for where, rec, err in iter_input(source):
        stats["lines"] += 1
        if rec is None:
            stats["invalid"] += 1
            print(f"  invalid {where}: {err}")
            continue
        problems = validate_record(rec, model_id=model_id, prompt_versions=versions, split_ids=split_ids)
        if problems:
            stats["invalid"] += 1
            print(f"  invalid {where}: {'; '.join(problems[:3])}")
            continue
        if rec["error"] is not None and not include_errors:
            stats["skipped_error_records"] += 1
            continue
        if cache.has_success(rec["model"], rec["condition"], rec["prompt_version"], None, rec["question_id"]):
            stats["skipped_already_cached"] += 1
            continue
        if rec["key"] in seen and rec["error"] is None:
            stats["skipped_duplicate_in_input"] += 1
            continue
        seen.add(rec["key"])
        stats[f"merge:{rec['condition']}"] += 1
        stats["merged"] += 1
        if not dry_run:
            cache.put(rec)
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path, help="lfm_cache_<stamp>.zip or an extracted directory")
    ap.add_argument("--split", help="optional split file (name in data/splits/ or path): reject ids outside it")
    ap.add_argument("--include-errors", action="store_true", help="also merge failed records (marks them retryable)")
    ap.add_argument("--dry-run", action="store_true", help="validate and count only; write nothing")
    args = ap.parse_args(argv)

    cfg = local_model_config()
    manifest = read_manifest(args.source)
    if manifest is None:
        print("WARNING: no manifest.json found; cannot check model/runtime provenance.")
    else:
        w = cfg["weights"]
        want = {w["model_file"]: w["model_sha256"], w["mmproj_file"]: w["mmproj_sha256"]}
        got = (manifest.get("weights") or {}).get("sha256") or {}
        for f, sha in want.items():
            if got.get(f) != sha:
                print(f"WARNING: manifest sha256 for {f} is {got.get(f)!r}, expected {sha}")
        print(f"manifest: repo commit {manifest.get('repo_commit')}, llama.cpp {manifest.get('llama_server_build')}, "
              f"GPU {manifest.get('gpu')}, created {manifest.get('created_utc')}")
        check_preprocessed(manifest)

    split_ids = None
    if args.split:
        from src.runner import load_split

        split_ids = set(load_split(args.split))
    stats = merge(args.source, split_ids=split_ids, include_errors=args.include_errors, dry_run=args.dry_run)
    print(("DRY RUN - nothing written. " if args.dry_run else "") + json.dumps(dict(sorted(stats.items()))))
    return 1 if stats["invalid"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
