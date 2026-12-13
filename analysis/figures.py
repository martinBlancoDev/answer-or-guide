"""Every figure of the results pipeline (PNG for viewing, PDF for LaTeX).

Design (see docs/learning/G_analysis.md):
- Colour = model identity, fixed order Haiku -> Sonnet -> Opus -> Fable -> LFM (validated categorical
  palette: adjacent-pair CVD separation >= 8 Delta E). Marker shape = condition (C1 circle, C2 square,
  C3 triangle, C4 diamond), so identity never relies on colour alone.
- Scatter plots with many models are faceted by model (one model highlighted per panel, the others
  in light grey for context) instead of putting 4-5 hues on one plot.
- Thin marks, hairline grid, 95% bootstrap CIs as error bars; titles state split and n.
- Deterministic output: no timestamps in PNG/PDF metadata.
"""

from __future__ import annotations

import textwrap
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from analysis.pipeline import (
    ALL_CONDITIONS,
    C4,
    COND_LABEL,
    COND_SHORT,
    MODEL_ORDER,
    NONE_LABEL,
    short,
)
from src.prompts import FLAW_CODES

MODEL_COLORS: dict[str, str] = {
    "claude-haiku-5-5": "#2a78d6",
    "claude-sonnet-5-5": "#eb6834",
    "claude-opus-5-5": "#1baf7a",
    "claude-fable-5-2": "#eda100",
    "lfm2.5-vl-1.6b": "#e87ba4",
}
FALLBACK_COLOR = "#52514e"
COND_MARKERS: dict[str, str] = {"C1_plain": "o", "C2_abstain": "s", "C3_guide": "^", C4: "D"}
INK, INK2, MUTED, GRID, AXIS, CONTEXT = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#d6d5cf"
SEQ = LinearSegmentedColormap.from_list(
    "aog_blue", ["#ffffff", "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#104281", "#0d366b"])
EFFORT_COLORS = {"low": "#86b6ef", "high": "#1c5cab"}  # ordinal blue ramp (steps 250 / 550)

RC = {
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED,
    "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
    "axes.linewidth": 0.8, "pdf.fonttype": 42, "savefig.dpi": 200, "figure.facecolor": "white",
    "axes.facecolor": "white", "svg.hashsalt": "aog", "legend.frameon": False,
}


def color(model: str) -> str:
    return MODEL_COLORS.get(model, FALLBACK_COLOR)


def ordered_models(models: Any) -> list[str]:
    present = list(dict.fromkeys(models))
    return [m for m in MODEL_ORDER if m in present] + [m for m in present if m not in MODEL_ORDER]


def save(fig: plt.Figure, out_dir: Path, name: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png, pdf = out_dir / f"{name}.png", out_dir / f"{name}.pdf"
    fig.savefig(png, bbox_inches="tight", metadata={"Software": None})
    fig.savefig(pdf, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    return [png, pdf]


def _n_range(values: Any) -> str:
    v = sorted({int(x) for x in values if pd.notna(x)})
    if not v:
        return "n/a"
    return str(v[0]) if len(v) == 1 else f"{v[0]}–{v[-1]}"


def _err(d: pd.DataFrame, k: str) -> np.ndarray:
    y = d[k].to_numpy(float)
    lo = np.nan_to_num(y - d[f"{k}_lo"].to_numpy(float), nan=0.0)
    hi = np.nan_to_num(d[f"{k}_hi"].to_numpy(float) - y, nan=0.0)
    return np.vstack([np.clip(lo, 0, None), np.clip(hi, 0, None)])


def _cond_handles(conds: list[str]) -> list[Line2D]:
    return [Line2D([], [], marker=COND_MARKERS.get(c, "o"), color=INK2, linestyle="none", markersize=6,
                   label=COND_LABEL.get(c, c)) for c in conds]


def _header(fig: plt.Figure, title: str, handles: list[Any] | None = None) -> None:
    """Wrapped title at the top, optional legend below it, panels laid out underneath (no overlap)."""
    w, h = fig.get_figwidth(), fig.get_figheight()
    lines = textwrap.wrap(title, width=max(40, int(w * 14)))
    title_in = 0.16 * len(lines) + 0.1
    leg_in = 0.32 if handles else 0.0
    fig.tight_layout(rect=(0, 0, 1, 1 - (title_in + leg_in) / h))
    fig.suptitle("\n".join(lines), y=1 - 0.05 / h, va="top", fontsize=8.5, color=INK)
    if handles:
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1 - title_in / h),
                   ncol=len(handles), frameon=False)


# =============================================================================================
# 1. Trade-off: accuracy vs abstention / hallucination
# =============================================================================================
def fig_tradeoff(main: pd.DataFrame, cfg: Any, out: Path) -> list[Path]:
    if main is None or main.empty:
        return []
    models = ordered_models(main["model"])
    conds = [c for c in ALL_CONDITIONS if c in set(main["condition"])]
    rows = [("abstention_rate", "Abstention rate"), ("hallucination_rate", "Hallucination rate")]
    with plt.rc_context(RC):
        fig, axes = plt.subplots(2, len(models), figsize=(2.35 * len(models) + 0.7, 5.2),
                                 sharey=True, squeeze=False)
        y_all = np.concatenate([main["answerable_accuracy_lo"].to_numpy(float), main["answerable_accuracy_hi"].to_numpy(float)])
        ylim = (max(0.0, np.nanmin(y_all) - 0.05), min(1.0, np.nanmax(y_all) + 0.05))
        for r, (xk, xlab) in enumerate(rows):
            x_all = np.concatenate([main[f"{xk}_lo"].to_numpy(float), main[f"{xk}_hi"].to_numpy(float)])
            pad = 0.04
            xlim = (max(0.0, np.nanmin(x_all) - pad), min(1.0, np.nanmax(x_all) + pad))
            for c, m in enumerate(models):
                ax = axes[r][c]
                other = main[main["model"] != m]
                ax.scatter(other[xk], other["answerable_accuracy"], s=12, color=CONTEXT, linewidths=0, zorder=1)
                d = main[main["model"] == m].copy()
                d["_o"] = d["condition"].map(lambda k: ALL_CONDITIONS.index(k) if k in ALL_CONDITIONS else 9)
                d = d.sort_values("_o")
                path = d[d["condition"] != C4]
                ax.plot(path[xk], path["answerable_accuracy"], color=color(m), lw=1.0, alpha=0.55, zorder=2)
                for _, p in d.iterrows():
                    pd1 = d.loc[[_]]
                    ax.errorbar(p[xk], p["answerable_accuracy"], xerr=_err(pd1, xk), yerr=_err(pd1, "answerable_accuracy"),
                                fmt=COND_MARKERS.get(p["condition"], "o"), color=color(m), ms=6.5, mec="white", mew=1.0,
                                elinewidth=0.9, capsize=0, zorder=3)
                    ax.annotate(COND_SHORT.get(p["condition"], p["condition"]), (p[xk], p["answerable_accuracy"]),
                                xytext=(5, 4), textcoords="offset points", fontsize=7.5, color=INK2)
                ax.set_xlim(*xlim)
                ax.set_ylim(*ylim)
                ax.set_xlabel(xlab)
                if r == 0:
                    ax.set_title(f"{short(m)} (n={int(d['n'].iloc[0])})", color=INK)
            axes[r][0].set_ylabel("Answerable accuracy (official)")
        _header(fig, f"Answerable accuracy vs abstention rate (all items, top) and hallucination rate (answered among "
                     f"gold-unanswerable items, bottom) — split {cfg.split}, prompts {cfg.prompt_version}, effort "
                     f"{cfg.effort}; per-model paired items; error bars = 95% bootstrap CIs; grey = other models",
                _cond_handles(conds))
        return save(fig, out, "tradeoff")


# =============================================================================================
# 2. Guidance correctness per flaw (C3) + 3. co-occurrence ("confusion") matrix
# =============================================================================================
def fig_guidance_per_flaw(gpc: pd.DataFrame, cfg: Any, out: Path) -> list[Path]:
    if gpc is None or gpc.empty:
        return []
    d = gpc[(gpc["condition"] == "C3_guide") & (gpc["subset"] == "unanswerable")]
    if d.empty:
        return []
    models = ordered_models(d["model"])
    k = len(models)
    width = 0.8 / k
    with plt.rc_context(RC):
        fig, axes = plt.subplots(3, 1, figsize=(7.6, 6.4), sharex=True)
        for i, (metric, label) in enumerate((("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"))):
            ax = axes[i]
            for j, m in enumerate(models):
                dm = d[d["model"] == m].set_index("flaw").reindex(FLAW_CODES)
                x = np.arange(len(FLAW_CODES)) + (j - (k - 1) / 2) * width
                y = dm[metric].to_numpy(float)
                ok = ~np.isnan(y)
                ax.bar(x[ok], y[ok], width * 0.86, color=color(m), label=short(m) if i == 0 else None, linewidth=0)
                e = _err(dm.reset_index(), metric)
                ax.errorbar(x[ok], y[ok], yerr=e[:, ok], fmt="none", ecolor=INK2, elinewidth=0.7, capsize=0)
            ax.set_ylim(0, 1.05)
            ax.set_ylabel(label)
            ax.grid(axis="x", visible=False)
        sup = {c: _n_range(d.loc[d["flaw"] == c, "support"]) for c in FLAW_CODES}
        axes[-1].set_xticks(np.arange(len(FLAW_CODES)))
        axes[-1].set_xticklabels([f"{c}\nn={sup[c]}" for c in FLAW_CODES])
        n_items = _n_range(d["n_items"])
        handles, _ = axes[0].get_legend_handles_labels()
        _header(fig, f"C3 guidance vs crowd flaws, per category — split {cfg.split}; gold-unanswerable items with "
                     f"crowd labels (n={n_items}; answering = no guidance); n under each category = crowd positives; "
                     f"95% CIs; missing bar = undefined (no prediction or no positive)", handles)
        return save(fig, out, "guidance_per_flaw")


def fig_confusion(conf: pd.DataFrame, cfg: Any, out: Path) -> list[Path]:
    if conf is None or conf.empty:
        return []
    keys = list(dict.fromkeys(zip(conf["model"], conf["condition"])))
    keys = sorted(keys, key=lambda mc: (ordered_models([k[0] for k in keys]).index(mc[0]),
                                        ALL_CONDITIONS.index(mc[1]) if mc[1] in ALL_CONDITIONS else 9))
    labs = list(FLAW_CODES) + [NONE_LABEL]
    with plt.rc_context({**RC, "axes.grid": False}):
        fig, axes = plt.subplots(1, len(keys), figsize=(3.1 * len(keys) + 0.9, 3.7), squeeze=False)
        im = None
        for i, (m, c) in enumerate(keys):
            ax = axes[0][i]
            d = conf[(conf["model"] == m) & (conf["condition"] == c)]
            cnt = d.pivot(index="gold", columns="pred", values="count").reindex(index=labs, columns=labs).fillna(0)
            shr = d.pivot(index="gold", columns="pred", values="share_of_gold_items").reindex(index=labs, columns=labs)
            im = ax.imshow(shr.fillna(0).to_numpy(float), cmap=SEQ, vmin=0, vmax=1, aspect="equal")
            for gi in range(len(labs)):
                for pj in range(len(labs)):
                    v = int(cnt.iloc[gi, pj])
                    if v:
                        s = shr.iloc[gi, pj]
                        ax.text(pj, gi, str(v), ha="center", va="center", fontsize=6,
                                color="white" if (pd.notna(s) and s > 0.55) else INK)
            ax.set_xticks(range(len(labs)))
            ax.set_xticklabels(labs, rotation=90)
            ax.set_yticks(range(len(labs)))
            ax.set_yticklabels(labs if i == 0 else [""] * len(labs))
            ax.set_xlabel("Predicted category")
            if i == 0:
                ax.set_ylabel("Crowd category (≥2 of 5 votes)")
            ax.set_title(f"{short(m)} {COND_SHORT.get(c, c)} (n={int(d['n_items'].iloc[0])})", color=INK)
            for sp in ax.spines.values():
                sp.set_visible(False)
        cb = fig.colorbar(im, ax=axes[0].tolist(), fraction=0.025, pad=0.02)
        cb.set_label("share of items with this crowd category", color=INK2)
        cb.outline.set_visible(False)
        lines = textwrap.wrap(f"Predicted vs crowd flaw categories (multi-label co-occurrence counts) — split "
                              f"{cfg.split}; abstained items with crowd labels; cell [g, p] = items with g in the crowd "
                              f"set and p predicted; 'none' = empty set; colour = count / items with crowd category g",
                              width=int(fig.get_figwidth() * 14))
        fig.suptitle("\n".join(lines), fontsize=8.5, color=INK, y=0.99 + 0.035 * len(lines))
        return save(fig, out, "guidance_confusion")


# =============================================================================================
# 4. Question type
# =============================================================================================
def fig_question_type(qt: pd.DataFrame, cfg: Any, out: Path) -> list[Path]:
    if qt is None or qt.empty:
        return []
    d = qt[qt["group"].isin(["reading_text", "other"])]
    conds = [c for c in ALL_CONDITIONS if c in set(d["condition"])]
    models = ordered_models(d["model"])
    k = len(models)
    width = 0.8 / k
    groups = ["reading_text", "other"]
    metrics = (("answerable_accuracy", "Answerable accuracy", "n_answerable"),
               ("hallucination_rate", "Hallucination rate", "n_unanswerable"))
    with plt.rc_context(RC):
        fig, axes = plt.subplots(2, len(conds), figsize=(2.7 * len(conds) + 0.8, 5.0), sharey="row", squeeze=False)
        for r, (mk, ml, nk) in enumerate(metrics):
            for ci, c in enumerate(conds):
                ax = axes[r][ci]
                dc = d[d["condition"] == c]
                for j, m in enumerate(models):
                    dm = dc[dc["model"] == m].set_index("group").reindex(groups)
                    if dm[mk].isna().all():
                        continue
                    x = np.arange(len(groups)) + (j - (k - 1) / 2) * width
                    y = dm[mk].to_numpy(float)
                    ok = ~np.isnan(y)
                    ax.bar(x[ok], y[ok], width * 0.86, color=color(m), linewidth=0,
                           label=short(m) if (r == 0 and ci == 0) else None)
                    e = _err(dm.reset_index(), mk)
                    ax.errorbar(x[ok], y[ok], yerr=e[:, ok], fmt="none", ecolor=INK2, elinewidth=0.7, capsize=0)
                ax.set_xticks(range(len(groups)))
                ax.set_xticklabels([f"{'Reading text' if g == 'reading_text' else 'Other types'}\n"
                                    f"n={_n_range(dc.loc[dc['group'] == g, nk])}" for g in groups])
                ax.grid(axis="x", visible=False)
                ax.set_ylim(0, 1.0)
                if r == 0:
                    ax.set_title(COND_LABEL.get(c, c), color=INK)
                if ci == 0:
                    ax.set_ylabel(ml)
        handles = [h for ax_row in axes for ax in ax_row for h in ax.get_legend_handles_labels()[0]][:k]
        _header(fig, f"By question type (rule-based question_type) — split {cfg.split}; per-model paired items; "
                     f"accuracy over answerable, hallucination over unanswerable items; 95% CIs", handles)
        return save(fig, out, "question_type")


# =============================================================================================
# 5. RQ5 effort ablation
# =============================================================================================
def fig_rq5(rq5: pd.DataFrame, cfg: Any, out: Path) -> list[Path]:
    if rq5 is None or rq5.empty:
        return []
    panels = (("hallucination_rate", "Hallucination rate"), ("abstention_f1", "Abstention F1"),
              ("answerable_accuracy", "Answerable accuracy"), ("mean_thinking_tokens", "Thinking tokens / query"))
    effs = list(rq5["effort"])
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, len(panels), figsize=(9.2, 2.7))
        for ax, (k, lab) in zip(axes, panels):
            y = rq5[k].to_numpy(float)
            ax.bar(range(len(effs)), y, 0.6, color=[EFFORT_COLORS.get(e, MUTED) for e in effs], linewidth=0)
            ax.errorbar(range(len(effs)), y, yerr=_err(rq5, k), fmt="none", ecolor=INK2, elinewidth=0.8, capsize=0)
            ax.set_xticks(range(len(effs)))
            ax.set_xticklabels([f"effort {e}" for e in effs])
            ax.set_title(lab, color=INK)
            ax.grid(axis="x", visible=False)
            if k != "mean_thinking_tokens":
                ax.set_ylim(0, 1.0)
        r0 = rq5.iloc[0]
        _header(fig, f"RQ5 — {short(r0['model'])} {COND_LABEL.get(r0['condition'], r0['condition'])}, effort low vs "
                     f"high ({cfg.ablation_split}, paired n={int(r0['n'])}); 95% bootstrap CIs")
        return save(fig, out, "rq5_effort")


# =============================================================================================
# 6. Assistance-score sensitivity
# =============================================================================================
def fig_assistance(summary: pd.DataFrame, n: int, cfg: Any, out: Path, n_combos: int) -> list[Path]:
    if summary is None or summary.empty:
        return []
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(max(5.0, 0.42 * len(summary) + 1.6), 3.3))
        for i, r in enumerate(summary.itertuples(index=False)):
            col = color(r.model)
            ax.vlines(i, r.score_min, r.score_max, color=col, lw=2.0, alpha=0.75)
            ax.scatter([i], [r.score_default], marker=COND_MARKERS.get(r.condition, "o"), color=col, s=34,
                       edgecolors="white", linewidths=1.0, zorder=3)
        ax.axhline(0, color=AXIS, lw=0.8)
        ax.set_xticks(range(len(summary)))
        ax.set_xticklabels(summary["system"], rotation=55, ha="right")
        ax.set_ylabel("Assistance score")
        ax.grid(axis="x", visible=False)
        _header(fig, f"Assistance score over {n_combos} weight combinations — split {cfg.split}, common items n={n}; "
                     f"marker = default weights, bar = min–max over the grid", _cond_handles(
                         [c for c in ALL_CONDITIONS if c in set(summary["condition"])]))
        return save(fig, out, "assistance_sensitivity")


def make_all(tables: Mapping[str, pd.DataFrame], meta: Mapping[str, Any], cfg: Any, out: Path,
             notes: list[str]) -> list[Path]:
    files: list[Path] = []
    jobs = [
        ("tradeoff", lambda: fig_tradeoff(tables.get("main_table"), cfg, out)),
        ("guidance_per_flaw", lambda: fig_guidance_per_flaw(tables.get("guidance_per_class"), cfg, out)),
        ("guidance_confusion", lambda: fig_confusion(tables.get("guidance_confusion"), cfg, out)),
        ("question_type", lambda: fig_question_type(tables.get("question_type"), cfg, out)),
        ("rq5_effort", lambda: fig_rq5(tables.get("rq5_effort"), cfg, out)),
        ("assistance_sensitivity", lambda: fig_assistance(
            tables.get("assistance_sensitivity_summary"), meta.get("assistance_n", 0), cfg, out,
            int(tables["assistance_sensitivity"]["combo"].nunique()) if tables.get("assistance_sensitivity") is not None
            and not tables["assistance_sensitivity"].empty else 0)),
    ]
    for name, job in jobs:
        made = job()
        if not made:
            notes.append(f"figure {name}: skipped (no data for it in this run)")
        files += made
    return files
