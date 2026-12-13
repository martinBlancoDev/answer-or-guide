"""``analysis/results.ipynb``: template + headless execution (nbclient).

The notebook only READS the aggregate outputs of a run (``tables/*.md|csv``, ``figures/*.png``,
``summary.md``); it never loads the response cache or item content, so its saved outputs are safe
to commit. The results directory is passed through the environment variable ``AOG_RESULTS_DIR``
(path relative to the repo root), which the kernel inherits.

``scripts/make_results.py`` executes ``analysis/results.ipynb`` (created from ``TEMPLATE`` if it does
not exist) and saves the executed copy: in place for the headline eval run, else to
``<out_dir>/results.ipynb`` so pilot outputs never overwrite the main notebook.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPO_ROOT / "analysis" / "results.ipynb"

_SETUP = '''import json
import os
from pathlib import Path

from IPython.display import Image, Markdown, display

RESULTS_DIR = Path(os.environ.get("AOG_RESULTS_DIR", "results"))
TABLES, FIGURES = RESULTS_DIR / "tables", RESULTS_DIR / "figures"
info = json.loads((TABLES / "run_info.json").read_text(encoding="utf-8"))
print(f"run: {info['tag']} | results dir: {RESULTS_DIR.as_posix()} | items in split: {info['n_split']}")
print("per-model paired n:", info["per_model_n"], "| common n:", info["common_n"])


def show(name):
    """Display tables/<name>.md (aggregate numbers only)."""
    p = TABLES / f"{name}.md"
    display(Markdown(p.read_text(encoding="utf-8")) if p.exists() else Markdown(f"_({name}: not produced in this run)_"))


def figure(name):
    p = FIGURES / f"{name}.png"
    if p.exists():
        display(Image(filename=str(p)))
    else:
        display(Markdown(f"_(figure {name}: not produced in this run)_"))'''

TEMPLATE: list[tuple[str, str]] = [
    ("markdown", ("# Answer or Guide? — results\n\n"
                  "Regenerate everything (tables, figures, `summary.md`, this notebook) with one command:\n\n"
                  "```\nuv run python scripts/make_results.py --split eval --prompt-version v1 --effort low\n```\n\n"
                  "This notebook only reads the aggregate outputs of that run (no item content, no model outputs). "
                  "Definitions: `analysis/pipeline.py`, `src/metrics.py`, `docs/learning/G_analysis.md`.")),
    ("code", _SETUP),
    ("markdown", "## Summary (numbers filled in by code)"),
    ("code", 'display(Markdown((RESULTS_DIR / "summary.md").read_text(encoding="utf-8")))'),
    ("markdown", "## Coverage (which model x condition cells are complete)"),
    ("code", 'show("coverage")'),
    ("markdown", "## Main table — per-model paired items (95% bootstrap CIs)"),
    ("code", 'show("main_table")'),
    ("markdown", "## Main table — common item set across all systems"),
    ("code", 'show("main_table_common")'),
    ("markdown", "## Accuracy vs abstention / hallucination trade-off"),
    ("code", 'figure("tradeoff")'),
    ("markdown", "## Paired tests (McNemar; Holm over the family)"),
    ("code", 'show("paired_tests")'),
    ("markdown", "## Appendix — both refusal policies"),
    ("code", 'show("refusal_policy")'),
    ("markdown", "## Guidance (RQ3)"),
    ("code", 'figure("guidance_per_flaw")\nfigure("guidance_confusion")\nshow("guidance_per_class")'),
    ("markdown", "## By question type"),
    ("code", 'figure("question_type")\nshow("question_type")'),
    ("markdown", "## Cost and latency"),
    ("code", 'show("cost_latency")'),
    ("markdown", "## RQ5 — reasoning effort"),
    ("code", 'figure("rq5_effort")\nshow("rq5_effort")\nshow("rq5_diffs")\nshow("rq5_tests")'),
    ("markdown", "## Sensitivity analyses"),
    ("code", 'show("sensitivity_subsets")\nfigure("assistance_sensitivity")\nshow("assistance_sensitivity_summary")'),
    ("markdown", "## Error analysis (category counts only; the case list is private, in results/raw/)"),
    ("code", 'show("error_category_counts")\nshow("error_categories")'),
]


def build_notebook():
    import nbformat

    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}
    for kind, src in TEMPLATE:
        nb.cells.append(nbformat.v4.new_markdown_cell(src) if kind == "markdown" else nbformat.v4.new_code_cell(src))
    for i, c in enumerate(nb.cells):  # deterministic cell ids (nbformat >= 4.5 generates random ones)
        c["id"] = f"cell-{i:02d}"
    return nb


def ensure_notebook(path: Path = NOTEBOOK_PATH) -> Path:
    if not path.exists():
        import nbformat

        path.parent.mkdir(parents=True, exist_ok=True)
        nbformat.write(build_notebook(), str(path))
    return path


def execute(results_dir: Path, dst: Path, src: Path = NOTEBOOK_PATH, timeout: int = 600) -> Path:
    """Execute ``src`` against ``results_dir`` and save to ``dst`` (kernel cwd = repo root)."""
    import asyncio
    import sys

    import nbformat
    from nbclient import NotebookClient

    if sys.platform == "win32":  # pyzmq needs a selector event loop on Windows
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    ensure_notebook(src)
    nb = nbformat.read(str(src), as_version=4)
    rd = Path(results_dir).resolve()
    try:
        rel = rd.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        rel = rd.as_posix()
    old = os.environ.get("AOG_RESULTS_DIR")
    os.environ["AOG_RESULTS_DIR"] = rel
    try:
        client = NotebookClient(nb, timeout=timeout, kernel_name="python3", record_timing=False,
                                resources={"metadata": {"path": str(REPO_ROOT)}})
        client.execute()
    finally:
        if old is None:
            os.environ.pop("AOG_RESULTS_DIR", None)
        else:
            os.environ["AOG_RESULTS_DIR"] = old
    dst.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, str(dst))
    return dst
