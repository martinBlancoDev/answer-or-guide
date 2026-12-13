"""Build the experiment splits from VizWiz-VQA val items that have VizWiz-QualityIssues labels.

Deterministic (seed 42, sha256-based ordering -> independent of numpy/Python RNG versions).
Stratified by answerable x has_flaw (has_flaw = any of BLR/FRM/OBS/DRK/BRT/ROT/OTH with
>= 2 of 5 crowd votes, the dataset's own "present" rule).

Writes JSON lists of ``question_id`` strings to ``data/splits/``:
  eval.json (1500), dev.json (300, disjoint from eval), pilot.json (50, subset of dev),
  eval_500.json (subset of eval), ablation_200.json (subset of eval_500),
  ablation_100.json (subset of ablation_200).

Usage:
  uv run python scripts/make_splits.py            # build + verify (refuses to change existing files)
  uv run python scripts/make_splits.py --check    # only verify that existing files match a rebuild
  uv run python scripts/make_splits.py --force    # overwrite existing files that differ
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data import (  # noqa: E402
    SPLIT_NAMES,
    add_strata,
    build_splits,
    load_joined,
    load_paths_config,
    split_stats_markdown,
    splits_dir,
)

MIN_POOL = 1800  # below this the plan (1500 eval + 300 dev) cannot be met -> do not build


def verify(splits: dict[str, list[str]], pool_ids: set[str]) -> list[str]:
    """Return a list of problems (empty = OK)."""
    problems = []
    s = {k: set(v) for k, v in splits.items()}
    for k, v in splits.items():
        if len(v) != len(s[k]):
            problems.append(f"{k}: duplicate ids")
        if not s[k] <= pool_ids:
            problems.append(f"{k}: ids outside the pool")
    if s["eval"] & s["dev"]:
        problems.append("eval and dev overlap")
    for child, parent in [
        ("pilot", "dev"),
        ("eval_500", "eval"),
        ("ablation_200", "eval_500"),
        ("ablation_100", "ablation_200"),
    ]:
        if not s[child] <= s[parent]:
            problems.append(f"{child} is not a subset of {parent}")
    return problems


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=None, help="default: seed in configs/paths.yaml (42)")
    p.add_argument("--out", type=Path, default=None, help="default: data/splits")
    p.add_argument("--n-eval", type=int, default=1500)
    p.add_argument("--n-dev", type=int, default=300)
    p.add_argument("--n-pilot", type=int, default=50)
    p.add_argument("--force", action="store_true", help="overwrite existing split files that differ")
    p.add_argument("--check", action="store_true", help="verify existing files, write nothing")
    args = p.parse_args(argv)

    seed = args.seed if args.seed is not None else int(load_paths_config().get("seed", 42))
    out = args.out or splits_dir()

    joined = load_joined("val", how="left")
    n_total = len(joined)
    pool = add_strata(joined[joined["has_quality"]])
    print(f"VQA val items: {n_total}; with QualityIssues labels: {len(pool)}")
    if len(pool) < MIN_POOL:
        print(
            f"Only {len(pool)} labelled val items (< {MIN_POOL}). NOT building splits.\n"
            "Fallback: use VQA-train items that also have quality labels (see docs/dataset_card.md)."
        )
        return 2

    splits = build_splits(
        pool[["question_id", "stratum"]],
        seed=seed,
        n_eval=args.n_eval,
        n_dev=args.n_dev,
        n_pilot=args.n_pilot,
    )
    problems = verify(splits, set(pool["question_id"]))
    if problems:
        print("SPLIT VERIFICATION FAILED:\n  " + "\n  ".join(problems))
        return 1

    print(f"\nseed={seed}; stratum counts per split:\n")
    print(split_stats_markdown(pool, splits))

    status = 0
    for name in SPLIT_NAMES:
        path = out / f"{name}.json"
        ids = splits[name]
        if path.exists():
            with open(path, encoding="utf-8") as f:
                existing = json.load(f)
            if existing == ids:
                print(f"{path}: unchanged ({len(ids)})")
                continue
            if args.check or not args.force:
                print(f"{path}: DIFFERS from rebuild (existing {len(existing)}, rebuilt {len(ids)})"
                      + ("" if args.check else "; use --force to overwrite"))
                status = 1
                continue
        elif args.check:
            print(f"{path}: missing")
            status = 1
            continue
        out.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(ids, f, indent=1)
            f.write("\n")
        print(f"{path}: written ({len(ids)})")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
