"""Markdown helpers and ``summary.md`` (every number is read from the computed tables)."""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

P_COLUMNS = ("p_raw", "p_holm", "p_boot")


def _isnan(v: Any) -> bool:
    if v is None or v is pd.NA:
        return True
    try:
        return isinstance(v, (float, np.floating)) and math.isnan(float(v))
    except (TypeError, ValueError):
        return False


def fmt(v: Any, col: str = "") -> str:
    """Human formatting for markdown cells (3 decimals; p-values in scientific notation when small)."""
    if _isnan(v):
        return "—"
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        v = float(v)
        if col in P_COLUMNS or col.startswith("p_"):
            return f"{v:.1e}" if 0 < v < 1e-3 else f"{v:.3f}"
        if col.startswith("n") and v.is_integer():
            return str(int(v))
        if "usd" in col and 0 < abs(v) < 0.01:
            return f"{v:.2e}"
        if abs(v) >= 100:
            return f"{v:,.1f}"
        if v != 0 and abs(v) < 1e-3:
            return f"{v:.1e}"
        return f"{v:.3f}"
    return str(v).replace("|", "\\|").replace("\n", " ")


def md_table(df: pd.DataFrame, columns: Sequence[str] | None = None) -> str:
    """Markdown table; a column ``k`` with ``k_lo``/``k_hi`` siblings is shown as ``est [lo, hi]``."""
    if df is None or df.empty:
        return "_(empty)_"
    cols = list(df.columns)
    show = [c for c in (columns or cols) if c in cols
            and not (c.endswith(("_lo", "_hi")) and c[:-3] in cols)]
    lines = ["| " + " | ".join(show) + " |", "|" + "|".join("---" for _ in show) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in show:
            if f"{c}_lo" in cols and f"{c}_hi" in cols and not _isnan(r[c]):
                lo, hi = r[f"{c}_lo"], r[f"{c}_hi"]
                cells.append(fmt(r[c], c) if _isnan(lo) else f"{fmt(r[c], c)} [{fmt(lo, c)}, {fmt(hi, c)}]")
            else:
                cells.append(fmt(r[c], c))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


#: Columns of the compact main table (the metrics required by the plan; the CSV has all of them).
MAIN_MD_COLUMNS = (
    "model_short", "condition", "n", "n_answerable", "n_unanswerable", "answerable_accuracy",
    "lenient_accuracy_answerable", "abstention_precision", "abstention_recall", "abstention_f1",
    "hallucination_rate", "guidance_micro_f1", "guidance_macro_f1", "guidance_support", "assistance",
    "parse_failure_rate", "refusal_rate", "truncation_rate",
)


def incomplete_cells(coverage: pd.DataFrame | None) -> dict[str, list[str]]:
    """{"partial": [...], "missing": [...], "skipped": [...]} from the coverage table."""
    out: dict[str, list[str]] = {"partial": [], "missing": [], "skipped": []}
    if coverage is None or coverage.empty:
        return out
    from analysis.pipeline import COND_SHORT, short

    for r in coverage.itertuples(index=False):
        if r.status in out:
            out[r.status].append(f"{short(r.model)} {COND_SHORT.get(r.condition, r.condition)} "
                                 f"({r.n_records}/{r.n_expected})")
    return out


# =============================================================================================
# summary.md
# =============================================================================================
def _ci(row: Mapping[str, Any] | pd.Series, k: str) -> str:
    v = row.get(k) if isinstance(row, Mapping) else row[k]
    lo, hi = row.get(f"{k}_lo"), row.get(f"{k}_hi")
    if _isnan(v):
        return "n/a"
    return f"{float(v):.3f}" if _isnan(lo) else f"{float(v):.3f} [{float(lo):.3f}, {float(hi):.3f}]"


def _row(df: pd.DataFrame | None, model: str, cond: str) -> pd.Series | None:
    if df is None or df.empty:
        return None
    d = df[(df["model"] == model) & (df["condition"] == cond)]
    return d.iloc[0] if len(d) else None


def _models(df: pd.DataFrame) -> list[str]:
    from analysis.pipeline import MODEL_ORDER

    present = list(dict.fromkeys(df["model"]))
    return [m for m in MODEL_ORDER if m in present] + [m for m in present if m not in MODEL_ORDER]


def _bullet_rq1(t: Mapping[str, pd.DataFrame]) -> str:
    from analysis.pipeline import short

    df = t.get("main_table_common")
    which = "common item set"
    if df is None or df.empty:
        df, which = t.get("main_table"), "per-model item sets"
    if df is None or df.empty or not (df["condition"] == "C1_plain").any():
        return "**RQ1 (size ladder, C1 Plain):** not available (no C1_plain records)."
    c1 = df[df["condition"] == "C1_plain"]
    models = _models(c1)
    parts = [f"{short(m)} {_ci(_row(c1, m, 'C1_plain'), 'hallucination_rate')}" for m in models]
    acc = [f"{short(m)} {_ci(_row(c1, m, 'C1_plain'), 'answerable_accuracy')}" for m in models]
    claude = [m for m in models if m.startswith("claude-")]
    h = [float(_row(c1, m, "C1_plain")["hallucination_rate"]) for m in claude]
    if len(h) >= 2:
        trend = ("decreases monotonically" if all(a > b for a, b in itertools.pairwise(h))
                 else "does not decrease monotonically")
        trend = f" Along the Claude ladder ({' → '.join(short(m) for m in claude)}) it {trend} with size."
    else:
        trend = ""
    n = int(c1["n"].iloc[0]) if which == "common item set" else None
    nu = int(c1["n_unanswerable"].iloc[0]) if which == "common item set" else None
    scope = f"{which}, n={n} ({nu} gold-unanswerable)" if n is not None else which
    return (f"**RQ1 (size ladder, C1 Plain; {scope}):** hallucination rate (answers on gold-unanswerable "
            f"items) — {'; '.join(parts)}.{trend} Official answerable accuracy — {'; '.join(acc)}.")


def _bullet_rq2(t: Mapping[str, pd.DataFrame]) -> str:
    from analysis.pipeline import short

    df = t.get("main_table")
    if df is None or df.empty:
        return "**RQ2 (prompting):** not available."
    parts, nm = [], 0
    for m in _models(df):
        r1 = _row(df, m, "C1_plain")
        if r1 is None:
            continue
        seg = []
        for c, lab in (("C2_abstain", "C2"), ("C3_guide", "C3")):
            r = _row(df, m, c)
            if r is None:
                continue
            seg.append(f"{lab} halluc {r1['hallucination_rate']:.3f}→{r['hallucination_rate']:.3f}, "
                       f"acc {r1['answerable_accuracy']:.3f}→{r['answerable_accuracy']:.3f}")
        if seg:
            nm += 1
            parts.append(f"{short(m)}: " + "; ".join(seg))
    if not parts:
        return "**RQ2 (prompting):** not available (needs C1 and C2/C3 for the same model)."
    pt = t.get("paired_tests")
    sig = ""
    if pt is not None and not pt.empty:
        sel = pt[(pt["comparison"] == "condition") & (pt["condition_a"] == "C1_plain") & (pt["condition_b"] == "C3_guide")]
        if len(sel):
            ab = sel[sel["outcome"] == "abstain_decision"]
            co = sel[sel["outcome"].str.startswith("correct")]
            sig = (f" C1 vs C3 McNemar after Holm (family of {int(pt['family_size'].iloc[0])} tests): abstain decisions differ "
                   f"for {int(ab['reject_holm_0.05'].sum())}/{len(ab)} models, binary correctness for "
                   f"{int(co['reject_holm_0.05'].sum())}/{len(co)} models.")
    return ("**RQ2 (prompting; per-model paired items; C1 → C2/C3):** " + " | ".join(parts) + "." + sig)


def _bullet_rq3(t: Mapping[str, pd.DataFrame]) -> str:
    from analysis.pipeline import short

    df = t.get("main_table")
    if df is None or df.empty or not (df["condition"] == "C3_guide").any():
        return "**RQ3 (guidance):** not available (no C3_guide records)."
    c3 = df[df["condition"] == "C3_guide"]
    parts = [f"{short(m)} micro {_ci(_row(c3, m, 'C3_guide'), 'guidance_micro_f1')}, "
             f"macro {float(_row(c3, m, 'C3_guide')['guidance_macro_f1']):.3f} "
             f"(on {int(_row(c3, m, 'C3_guide').get('guidance_n_items', 0))} abstained items)"
             for m in _models(c3)]
    gpc = t.get("guidance_per_class")
    rare = ""
    if gpc is not None and not gpc.empty:
        u = gpc[(gpc["condition"] == "C3_guide") & (gpc["subset"] == "unanswerable")]
        if len(u):
            sup = u.groupby("flaw")["support"].max()
            zero = [k for k, v in sup.items() if v == 0]
            low = sup[sup > 0].sort_values().head(2)
            rare = (" Rarest crowd categories on gold-unanswerable items: "
                    + ", ".join(f"{k} (support {int(v)})" for k, v in low.items())
                    + " — their per-class F1 (and the macro F1) are noisy.")
            if zero:
                rare += f" No crowd positives (per-class F1 undefined, excluded from macro): {', '.join(zero)}."
    return "**RQ3 (C3 guidance vs crowd flaws, F1 over 7 categories):** " + "; ".join(parts) + "." + rare


def _bullet_cost(t: Mapping[str, pd.DataFrame]) -> str:
    from analysis.pipeline import short

    cl = t.get("cost_latency")
    if cl is None or cl.empty:
        return "**Cost/latency:** not available."
    d = cl[cl["condition"] == "C3_guide"] if (cl["condition"] == "C3_guide").any() else cl
    cond = d["condition"].iloc[0]
    parts = []
    for r in d.itertuples(index=False):
        lat = "latency n/a" if _isnan(r.latency_mean_s) else f"{r.latency_mean_s:.1f} s mean sync latency"
        parts.append(f"{short(r.model)} ${r.usd_per_1000_queries:.2f}/1000 queries, {lat}")
    basis = "; ".join(sorted(set(d["price_basis"])))
    return (f"**Cost and latency ({cond}; cost from logged cost_usd: {basis}; latency from synchronous "
            f"calls):** " + "; ".join(parts) + ".")


def _bullet_rq5(t: Mapping[str, pd.DataFrame], meta: Mapping[str, Any], notes: Sequence[str]) -> str:
    rq5, diffs, tests = t.get("rq5_effort"), t.get("rq5_diffs"), t.get("rq5_tests")
    if rq5 is not None and not rq5.empty and diffs is not None and not diffs.empty:
        dd = diffs.set_index("metric")

        def d(k: str) -> str:
            r = dd.loc[k]
            return f"{r['diff']:+.3f} [{r['diff_lo']:+.3f}, {r['diff_hi']:+.3f}]"

        lo, hi = rq5.iloc[0], rq5.iloc[1]
        p = ""
        if tests is not None and not tests.empty:
            p = "; McNemar (Holm, 2 tests): " + ", ".join(
                f"{r.outcome.split(' ')[0]} p={r.p_holm:.3g}" for r in tests.itertuples(index=False))
        return (f"**RQ5 (effort, {lo['model']} {lo['condition']}, {hi['effort']} − {lo['effort']}, paired n={int(lo['n'])}):** "
                f"hallucination {d('hallucination_rate')}, abstention F1 {d('abstention_f1')}, answerable accuracy "
                f"{d('answerable_accuracy')}; thinking tokens/query {lo['mean_thinking_tokens']:.0f} → "
                f"{hi['mean_thinking_tokens']:.0f}; cost/query ${lo['usd_per_query']:.5f} → ${hi['usd_per_query']:.5f}{p}.")
    reason = next((n for n in notes if n.startswith("RQ5")), "RQ5 not available")
    main = t.get("main_table")
    if main is None or main.empty:
        return f"**RQ5:** {reason}."
    from analysis.pipeline import short

    gaps = [(short(r.model), r.condition, r.lenient_accuracy_answerable - r.correct_rate_answerable)
            for r in main.itertuples(index=False)]
    g = np.array([x[2] for x in gaps], dtype=float)
    return (f"**Metric check (RQ5 not in this run: {reason}):** the secondary lenient accuracy exceeds the official "
            f"binary correct rate (vqa_acc ≥ 0.5) on answerable items by {np.nanmin(g):+.3f} to {np.nanmax(g):+.3f} "
            f"across the {len(gaps)} systems (official accuracy stays primary).")


def summary_markdown(t: Mapping[str, pd.DataFrame], meta: Mapping[str, Any], cfg: Any, notes: Sequence[str]) -> str:
    n = meta.get("n_split")
    lines = [f"# Results summary — {cfg.label()}", ""]
    if cfg.split == "pilot":
        lines += [(f"> **PILOT (n={n}) — not results.** Sanity check of the analysis pipeline on the pilot "
                   "items (a subset of dev). Do not cite these numbers."), ""]
    elif not cfg.is_main:
        lines += [f"> **Non-headline run ({cfg.tag}, n={n}) — not the paper's main results.**", ""]
    inc = incomplete_cells(t.get("coverage"))
    if inc["partial"]:
        lines += [("> **PARTIAL — these cells are incomplete, so their numbers (and every paired set that includes "
                   "them) are provisional:** ") + "; ".join(inc["partial"]), ""]
    if inc["missing"]:
        lines += ["> Missing cells (no records; not in any table): " + "; ".join(inc["missing"]), ""]
    if inc["skipped"]:
        lines += ["> Skipped: " + "; ".join(inc["skipped"]) + " (see notes).", ""]
    lines += [("All numbers below are filled in by `analysis/report.py` from the tables in `tables/` "
               f"(none is hand-written). Brackets: 95% percentile bootstrap CIs ({cfg.n_resamples} resamples, "
               f"seed {cfg.seed}). Official VizWiz accuracy is the primary accuracy metric."), "",
              "## Key findings", ""]
    if not meta.get("systems"):
        lines += ["- No system has records for this run; nothing to summarise."]
    else:
        lines += [f"- {_bullet_rq1(t)}", f"- {_bullet_rq2(t)}", f"- {_bullet_rq3(t)}", f"- {_bullet_cost(t)}",
                  f"- {_bullet_rq5(t, meta, notes)}"]
    lines += ["", "## Notes (skipped analyses, data caveats)", ""]
    lines += [f"- {x}" for x in notes] or ["- none"]
    return "\n".join(lines) + "\n"
