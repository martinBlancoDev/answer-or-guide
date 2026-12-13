"""Regenerate every table, figure, the summary and the results notebook from the response cache.

    uv run python scripts/make_results.py [--split eval] [--prompt-version v1] [--effort low]

Headline run (eval, frozen prompts v1, effort low) -> results/tables, results/figures,
results/summary.md, analysis/results.ipynb (executed in place). Any other run (e.g. --split pilot)
-> results/<split>_<version>[_<effort>]/ (tables, figures, summary.md, results.ipynb), so pilot
outputs can never be confused with eval results. The private error-case list (model outputs) goes
to results/raw/ (git-ignored) and is never printed.

Deterministic: bootstrap seed 42, 1000 resamples (change with --seed / --n-resamples).
Reads the cache only: no model is called, nothing is paid, cache files are never modified.
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))  # run as a plain script from anywhere

from analysis.pipeline import RunConfig, run
from analysis.report import incomplete_cells
from src.prompts import DEFAULT_VERSION


def _rel(p: Path) -> str:
    try:
        return Path(p).resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(p)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="eval", help="split name in data/splits (default: eval)")
    ap.add_argument("--prompt-version", default=DEFAULT_VERSION, help=f"prompt version (default: {DEFAULT_VERSION})")
    ap.add_argument("--effort", default="low", help="Claude effort of the main runs (default: low)")
    ap.add_argument("--out-dir", type=Path, help="override the output directory")
    ap.add_argument("--raw-dir", type=Path, help="override the PRIVATE directory for the error-case list")
    ap.add_argument("--n-resamples", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--latency-split", default="pilot", help="split with synchronous (timed) records")
    ap.add_argument("--models", nargs="+", help="restrict to these model ids")
    ap.add_argument("--no-exif", action="store_true", help="skip the EXIF tag-6 sensitivity (no image access)")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--no-notebook", action="store_true", help="do not execute analysis/results.ipynb")
    args = ap.parse_args(argv)

    cfg = RunConfig(split=args.split, prompt_version=args.prompt_version, effort=args.effort,
                    out_dir=args.out_dir, raw_dir=args.raw_dir, n_resamples=args.n_resamples, seed=args.seed,
                    latency_split=args.latency_split, models=tuple(args.models) if args.models else None,
                    exif=not args.no_exif, figures=not args.no_figures, notebook=not args.no_notebook)
    t0 = time.time()
    res = run(cfg)
    out_dir = cfg.resolved_out_dir()
    status = 0

    nb_note = "notebook: not executed (--no-notebook)"
    if cfg.notebook and res.meta.get("systems"):
        from analysis import notebook

        dst = notebook.NOTEBOOK_PATH if cfg.is_main and args.out_dir is None else out_dir / "results.ipynb"
        try:
            notebook.execute(out_dir, dst)
            nb_note = f"notebook: executed -> {_rel(dst)}"
            res.files.append(dst)
        except Exception as e:  # noqa: BLE001 -- tables/figures are already written; report, fail the exit code
            nb_note = f"notebook: FAILED ({type(e).__name__}: {e})"
            traceback.print_exc()
            status = 1

    cov = res.tables.get("coverage")
    inc = incomplete_cells(cov)
    print(f"\n[make_results] {cfg.label()} | items in split: {res.meta.get('n_split')} | "
          f"systems: {len(res.meta.get('systems') or [])} | per-model n: {res.meta.get('per_model_n')} | "
          f"common n: {res.meta.get('common_n')}")
    if cfg.split == "pilot":
        print(f"[make_results] PILOT (n={res.meta.get('n_split')}) -- not results")
    for k in ("partial", "missing", "skipped"):
        if inc[k]:
            print(f"[make_results] {k} cells: " + "; ".join(inc[k]))
    print("[make_results] notes:")
    for n in res.notes:
        print(f"  - {n}")
    print(f"[make_results] {nb_note}")
    print(f"[make_results] wrote {len(res.files)} files under {_rel(out_dir)} "
          f"(+ private error cases in {_rel(cfg.resolved_raw_dir())}) in {time.time() - t0:.0f} s")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
