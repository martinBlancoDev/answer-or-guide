"""Generate every number used in the paper, the README TL;DR and the LEARNING cheat sheet.

    uv run python scripts/make_results.py        # 1. tables + figures from the response cache
    uv run python scripts/paper_numbers.py       # 2. this script: macros, table bodies, snippets
    tectonic -X compile paper/main.tex           # 3. the PDF (or: powershell -File paper/build.ps1)

No number in `paper/*.tex`, the README TL;DR or the cheat sheet is typed by hand. This script reads

    results/tables/*.csv, results/tables/run_info.json   (written by scripts/make_results.py)
    results/spend.csv, results/pilot_v{0,1}_summary.csv  (harness / pilot report)
    results/router/c4_<model>_eval_<gate>.json           (optional; RQ4, src.router evaluate)
    data/splits/*.json                                   (committed ID lists: split sizes only)
    configs/models.yaml, configs/router.yaml, .env.example
    docs/dataset_card.md, docs/local_model.md, scripts/verify_official_metric.py
                                                         (a few documented facts, parsed by regex)

and writes

    paper/generated/numbers.tex        \\newcommand macros (e.g. \\HalluCOneHaiku, \\HalluCOneHaikuCI)
    paper/generated/tab_*.tex          LaTeX table bodies (\\input inside a tabular)
    paper/generated/readme_tldr.md     README TL;DR (also injected into README.md between AUTO markers)
    paper/generated/cheatsheet.md      key numbers (also injected into LEARNING.md between AUTO markers)
    paper/generated/claims.txt         automated checks of every qualitative claim the paper makes

Missing results never become numbers. A model/condition without data (the on-device LFM2.5-VL-1.6B, the
C4 router) renders as a red ``\\pending{...}`` marker; a documented fact that cannot be parsed renders as
a red ``\\missingnum{...}`` marker. When the data arrives, re-run steps 1-3 and every macro, table row and
snippet fills in. If a qualitative claim in the text stops holding, ``\\ClaimWarning`` prints a red box
on page 1 of the paper and claims.txt says which one (``--check`` makes the script exit non-zero).

Reads files only; calls no model and spends nothing.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
TABLES = REPO / "results" / "tables"
OUT = REPO / "paper" / "generated"

# Model order in the paper: the Claude size ladder (configs/models.yaml size_rank 1-4), then the on-device model.
MODEL_KEYS: dict[str, str] = {  # model id -> macro key (letters only: LaTeX macro names cannot contain digits)
    "claude-haiku-5-5": "Haiku",
    "claude-sonnet-5-5": "Sonnet",
    "claude-opus-5-5": "Opus",
    "claude-fable-5-2": "Fable",
    "lfm2.5-vl-1.6b": "LFM",
}
CLAUDE = ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5", "claude-fable-5-2"]
LOCAL = ["lfm2.5-vl-1.6b"]
COND_KEYS: dict[str, str] = {"C1_plain": "COne", "C2_abstain": "CTwo", "C3_guide": "CThree", "C4_router": "CFour"}
COND_SHORT: dict[str, str] = {"C1_plain": "C1 Plain", "C2_abstain": "C2 Abstain", "C3_guide": "C3 Guide",
                              "C4_router": "C4 Router"}
FLAWS = ["BLR", "FRM", "OBS", "DRK", "BRT", "ROT", "OTH"]

# main_table.csv column -> (macro stem, kind). kind: pct = proportion shown as % with 1 decimal;
# dec2 = signed decimal with 2 places; int = integer count.
MAIN_METRICS: dict[str, tuple[str, str]] = {
    "answerable_accuracy": ("Acc", "pct"),
    "correct_rate_answerable": ("Correct", "pct"),
    "lenient_accuracy_answerable": ("Len", "pct"),
    "coverage": ("Cov", "pct"),
    "accuracy_when_answering": ("AccAns", "pct"),
    "abstention_rate": ("AbstRate", "pct"),
    "abstention_precision": ("AbstP", "pct"),
    "abstention_recall": ("AbstR", "pct"),
    "abstention_f1": ("AbstF", "pct"),
    "hallucination_rate": ("Hallu", "pct"),
    "guidance_micro_f1": ("GuidMicro", "pct"),
    "guidance_macro_f1": ("GuidMacro", "pct"),
    "assistance": ("Assist", "dec2"),
    "vizwiz_overall_accuracy": ("Overall", "pct"),
    "parse_failure_rate": ("ParseFail", "pct"),
    "refusal_rate": ("Refusal", "pct"),
    "truncation_rate": ("Trunc", "pct"),
}


# =============================================================================================
# Formatting
# =============================================================================================
def isnan(x: Any) -> bool:
    try:
        return x is None or (isinstance(x, float) and math.isnan(x)) or bool(pd.isna(x))
    except (TypeError, ValueError):
        return False


def tex_minus(s: str) -> str:
    return s.replace("-", "$-$")


def fmt(x: Any, kind: str) -> str:
    """Plain-text formatting (README / cheat sheet). TeX gets tex_minus() on top."""
    if isnan(x):
        return "n/a"
    x = float(x)
    if kind == "pct":
        return f"{100 * x:.1f}"
    if kind == "pp":  # signed percentage points
        return f"{100 * x:+.1f}"
    if kind == "dec2":
        return f"{x:.2f}"
    if kind == "dec3":
        return f"{x:.3f}"
    if kind == "dec1":
        return f"{x:.1f}"
    if kind == "int":
        return f"{round(x)}"
    if kind == "intc":  # thousands separator
        return f"{round(x):,}"
    if kind == "usd2":
        return f"{x:.2f}"
    if kind == "usd5":
        return f"{x:.5f}"
    raise ValueError(kind)


def fmt_p(p: Any) -> str:
    if isnan(p):
        return "n/a"
    p = float(p)
    if p < 0.001:
        return "<0.001"
    if p >= 0.995:
        return "1.00"
    return f"{p:.3f}" if p < 0.01 else f"{p:.2f}"


def tex_p(p: Any) -> str:
    s = fmt_p(p)
    return "$<$0.001" if s == "<0.001" else s


def join_names(names: Sequence[str]) -> str:
    names = list(names)
    if not names:
        return "none"
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + " and " + names[-1]


# =============================================================================================
# Macro registry
# =============================================================================================
@dataclass
class Macros:
    tex: dict[str, str] = field(default_factory=dict)
    plain: dict[str, str] = field(default_factory=dict)
    comment: dict[str, str] = field(default_factory=dict)
    pending: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)

    def add(self, name: str, tex: str, plain: str | None = None, comment: str = "") -> None:
        if not re.fullmatch(r"[A-Za-z]+", name):
            raise ValueError(f"invalid LaTeX macro name: {name!r}")
        if name in self.tex:
            raise ValueError(f"duplicate macro: {name}")
        self.tex[name] = tex
        self.plain[name] = tex if plain is None else plain
        self.comment[name] = comment

    def num(self, name: str, x: Any, kind: str, comment: str = "") -> None:
        s = fmt(x, kind)
        self.add(name, tex_minus(s), s, comment)

    def text(self, name: str, s: str, comment: str = "") -> None:
        esc = s.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")
        self.add(name, esc, s, comment)

    def mark_pending(self, name: str, what: str, comment: str = "") -> None:
        self.add(name, rf"\pending{{{what}}}", f"(pending: {what})", comment)
        self.pending.append(name)

    def mark_missing(self, name: str, what: str, comment: str = "") -> None:
        self.add(name, rf"\missingnum{{{what}}}", f"(missing: {what})", comment)
        self.missing.append(name)

    def get(self, name: str) -> str:
        return self.plain[name]

    def render(self) -> str:
        lines = [
            "% AUTO-GENERATED by scripts/paper_numbers.py -- do not edit by hand; re-run the script instead.",
            "% Every number in the paper comes from this file or from paper/generated/tab_*.tex.",
            r"\providecommand{\pending}[1]{\textcolor{red}{\textbf{[pending: #1]}}}",
            r"\providecommand{\missingnum}[1]{\textcolor{red}{\textbf{[missing: #1]}}}",
            r"\providecommand{\na}{--}",
            "",
        ]
        for k, v in self.tex.items():
            c = f"  % {self.comment[k]}" if self.comment[k] else ""
            lines.append(rf"\newcommand{{\{k}}}{{{v}}}{c}")
        return "\n".join(lines) + "\n"


# =============================================================================================
# Loading
# =============================================================================================
def read_csv(name: str) -> pd.DataFrame | None:
    p = TABLES / name
    return pd.read_csv(p) if p.exists() else None


def load_yaml(p: Path) -> dict[str, Any]:
    return yaml.safe_load(p.read_text(encoding="utf-8")) if p.exists() else {}


def model_names(models_cfg: dict[str, Any]) -> dict[str, str]:
    """Short display names from configs/models.yaml: 'Claude Haiku 5.5' -> 'Haiku 5.5'."""
    out = {}
    for mid in MODEL_KEYS:
        dn = (models_cfg.get("models", {}).get(mid, {}) or {}).get("display_name", mid)
        out[mid] = dn.replace("Claude ", "").split(" (")[0]
    return out


def regex_fact(path: Path, pattern: str, flags: int = 0) -> re.Match[str] | None:
    if not path.exists():
        return None
    return re.search(pattern, path.read_text(encoding="utf-8"), flags)


# =============================================================================================
# Sections
# =============================================================================================
def main_table_macros(M: Macros, main: pd.DataFrame | None, names: dict[str, str], prefix: str = "") -> None:
    """\\<Stem><Cond><Model> (+Lo/Hi/CI) for every metric x condition x model; pending if no row."""
    rows = {} if main is None else {(r.model, r.condition): r for r in main.itertuples(index=False)}
    for mid, mk in MODEL_KEYS.items():
        for cond, ck in COND_KEYS.items():
            r = rows.get((mid, cond))
            what = "C4" if cond == "C4_router" else ("LFM" if mid in LOCAL else f"{names[mid]} {cond[:2]}")
            for col, (stem, kind) in MAIN_METRICS.items():
                base = f"{prefix}{stem}{ck}{mk}"
                if r is None:
                    M.mark_pending(base, what)
                    if not prefix:
                        M.mark_pending(base + "CI", what)
                    continue
                v = getattr(r, col)
                M.num(base, v, kind, f"{names[mid]} {cond} {col}")
                if prefix:
                    continue
                lo, hi = getattr(r, col + "_lo", float("nan")), getattr(r, col + "_hi", float("nan"))
                if isnan(v) or isnan(lo) or isnan(hi):
                    M.add(base + "CI", r"\na", "n/a")
                else:
                    s = f"[{fmt(lo, kind)}, {fmt(hi, kind)}]"
                    M.add(base + "CI", tex_minus(s), s)
            if not prefix:
                base = f"GuidN{ck}{mk}"
                if r is None or isnan(r.guidance_n_items):
                    if r is None:
                        M.mark_pending(base, what)
                    else:
                        M.add(base, r"\na", "n/a")
                else:
                    M.num(base, r.guidance_n_items, "int")


def counts_macros(M: Macros, main: pd.DataFrame | None, run_info: dict[str, Any]) -> dict[str, int]:
    out: dict[str, int] = {}
    if main is None or main.empty:
        for k in ("NEval", "NAns", "NUnans"):
            M.mark_missing(k, "main_table.csv")
        return out
    for col, k in (("n", "NEval"), ("n_answerable", "NAns"), ("n_unanswerable", "NUnans")):
        vals = main[col].unique()
        if len(vals) != 1:  # per-model item sets differ: report the main split size instead
            M.text(k, "/".join(str(int(v)) for v in sorted(vals)))
        else:
            M.num(k, vals[0], "intc")
            out[k] = int(vals[0])
    M.num("NClaudeModels", sum(m in set(main.model) for m in CLAUDE), "int")
    M.num("NBoot", run_info.get("bootstrap", {}).get("n_resamples", float("nan")), "intc")
    M.num("BootSeed", run_info.get("bootstrap", {}).get("seed", float("nan")), "int")
    M.num("BootConf", 100 * run_info.get("bootstrap", {}).get("confidence", float("nan")), "int")
    M.text("PromptVersion", str(run_info.get("config", {}).get("prompt_version", "")))
    M.text("MainEffort", str(run_info.get("config", {}).get("effort", "")))
    M.num("NBorderline", run_info.get("borderline_n", float("nan")), "int")
    M.num("NExifSix", run_info.get("exif6_n", float("nan")), "int")
    return out


def splits_macros(M: Macros) -> None:
    for fname, k in (("eval.json", "NSplitEval"), ("dev.json", "NSplitDev"), ("pilot.json", "NSplitPilot"),
                     ("ablation_200.json", "NSplitAblation"), ("eval_500.json", "NSplitEvalFiveHundred")):
        p = REPO / "data" / "splits" / fname
        if p.exists():
            M.num(k, len(json.loads(p.read_text(encoding="utf-8"))), "intc")
        else:
            M.mark_missing(k, f"data/splits/{fname}")


def doc_facts(M: Macros, models_cfg: dict[str, Any], router_cfg: dict[str, Any]) -> None:
    # Official-metric differential test (scripts/verify_official_metric.py docstring).
    m = regex_fact(REPO / "scripts" / "verify_official_metric.py",
                   r"Result on [\d-]+: ([\d,]+) items compared, (\d+) accuracy mismatches, (\d+) normalization")
    if m:
        M.text("MetricVerifyN", m.group(1))
        M.text("MetricVerifyMismatch", m.group(2))
        M.text("MetricVerifyNormMismatch", m.group(3))
    else:
        for k in ("MetricVerifyN", "MetricVerifyMismatch", "MetricVerifyNormMismatch"):
            M.mark_missing(k, "verify_official_metric.py")
    # Dataset card: pool size and the "present" rule.
    card = REPO / "docs" / "dataset_card.md"
    m = regex_fact(card, r"All ([\d,]+) VQA-val items have quality labels")
    M.text("NPool", m.group(1)) if m else M.mark_missing("NPool", "dataset_card pool")
    m = regex_fact(card, r"A label counts as present when at least (\d) of the (\d) crowd workers")
    if m:
        M.text("PresentVotes", m.group(1))
        M.text("NRaters", m.group(2))
    else:
        M.mark_missing("PresentVotes", "dataset_card rule")
        M.mark_missing("NRaters", "dataset_card rule")
    # Harness configuration (configs/models.yaml).
    d = models_cfg.get("defaults", {})
    img = models_cfg.get("images", {})
    M.num("MaxLongEdge", img.get("max_long_edge", float("nan")), "intc")
    M.num("JpegQuality", img.get("jpeg_quality", float("nan")), "int")
    M.num("MaxTokensLow", (d.get("max_tokens") or {}).get("low", float("nan")), "intc")
    M.num("MaxTokensHigh", (d.get("max_tokens") or {}).get("high", float("nan")), "intc")
    M.text("ThinkingMode", str(d.get("thinking", "")))
    # Router (configs/router.yaml).
    r = router_cfg.get("router", {})
    e = router_cfg.get("encoder", {})
    p = router_cfg.get("probe", {})
    M.num("RouterMaxAccDropPts", 100 * r.get("max_acc_drop", float("nan")), "int")
    M.num("RouterBootstrap", r.get("bootstrap", float("nan")), "int")
    M.num("ProbeDim", e.get("dim", float("nan")), "int")
    M.num("ProbeImageSize", e.get("image_size", float("nan")), "int")
    M.num("ProbeCVFolds", p.get("cv_folds", float("nan")), "int")
    M.text("ProbeEncoderRepo", str(e.get("hf_repo", "")))
    # Budget (.env.example; never .env, which holds the API key).
    m = regex_fact(REPO / ".env.example", r"^MAX_USD=(\d+)", re.MULTILINE)
    M.text("BudgetUSD", m.group(1)) if m else M.mark_missing("BudgetUSD", ".env.example")
    # On-device timing (docs/local_model.md, measured on a loaded laptop CPU).
    lm = REPO / "docs" / "local_model.md"
    m = regex_fact(lm, r"\*\*real VizWiz pilot\*\*[^\n]*?\|\s*C1_plain\s*\|\s*(\d+)\s*\|\s*\*\*([\d.]+)\*\*")
    if m:
        M.text("LFMCpuNTimed", m.group(1))
        M.text("LFMCpuSecTiled", m.group(2))
    else:
        M.mark_missing("LFMCpuNTimed", "local_model.md")
        M.mark_missing("LFMCpuSecTiled", "local_model.md")
    m = regex_fact(lm, r"real pilot \(same 5 items\)\s*\|\s*C1_plain\s*\|\s*\d+\s*\|\s*\*\*([\d.]+)\*\*")
    M.text("LFMCpuSecSingleTile", m.group(1)) if m else M.mark_missing("LFMCpuSecSingleTile", "local_model.md")
    m = regex_fact(lm, r"downscaled to \*\*long edge (\d+) px\*\*")
    M.text("LFMSingleTileEdge", m.group(1)) if m else M.mark_missing("LFMSingleTileEdge", "local_model.md")


def paired_macros(M: Macros, pt: pd.DataFrame | None, names: dict[str, str]) -> dict[str, list[str]]:
    """\\PT<Outcome><Model><CondA><CondB><Field>: Delta = B - A in pp, its CI, Holm p, reject (yes/no)."""
    sig: dict[str, list[str]] = {}
    if pt is None:
        M.mark_missing("HolmFamily", "paired_tests.csv")
        return sig
    M.num("HolmFamily", pt["family_size"].iloc[0], "int")
    oc = {"abstain_decision": "Abst", "correct (vqa_acc>=0.5)": "Correct"}
    pt = pt.rename(columns={"reject_holm_0.05": "reject"})
    for r in pt.itertuples(index=False):
        o = oc.get(r.outcome)
        if o is None:
            continue
        if r.comparison == "condition":
            base = f"PT{o}{MODEL_KEYS[r.model_a]}{COND_KEYS[r.condition_a]}{COND_KEYS[r.condition_b]}"
        elif r.comparison == "model_size":
            base = f"PTSize{o}{COND_KEYS[r.condition_a]}{MODEL_KEYS[r.model_a]}{MODEL_KEYS[r.model_b]}"
        else:
            continue
        delta, lo, hi = -r.diff, -r.diff_hi, -r.diff_lo  # B - A, CI flipped accordingly
        M.num(base + "Delta", delta, "pp")
        s = f"[{fmt(lo, 'pp')}, {fmt(hi, 'pp')}]"
        M.add(base + "DeltaCI", tex_minus(s), s)
        M.add(base + "P", tex_p(r.p_holm), fmt_p(r.p_holm))
        M.add(base + "PRaw", tex_p(r.p_raw), fmt_p(r.p_raw))
        rej = str(r.reject).strip().lower() == "true"
        M.text(base + "Sig", "yes" if rej else "no")
        M.num(base + "N", r.n, "intc")
        M.num(base + "AOnly", r.n_a_only, "int")
        M.num(base + "BOnly", r.n_b_only, "int")
        if r.comparison == "condition":
            key = f"{o}{COND_KEYS[r.condition_a]}{COND_KEYS[r.condition_b]}"
            direction = "Down" if delta < 0 else "Up"
            sig.setdefault(key, [])
            sig.setdefault(key + direction, [])
            if rej:
                sig[key].append(names[r.model_a])
                sig[key + direction].append(names[r.model_a])
    for key in ("AbstCOneCTwo", "AbstCOneCThree", "AbstCTwoCThree", "CorrectCOneCTwo", "CorrectCOneCThree",
                "CorrectCTwoCThree"):
        for suffix in ("", "Down", "Up"):
            lst = sig.get(key + suffix, [])
            M.num(f"NSig{key}{suffix}", len(lst), "int")
            M.text(f"ModelsSig{key}{suffix}", join_names(lst))
    return sig


def cost_macros(M: Macros, cost: pd.DataFrame | None, names: dict[str, str]) -> None:
    rows = {} if cost is None else {(r.model, r.condition): r for r in cost.itertuples(index=False)}
    for mid, mk in MODEL_KEYS.items():
        for cond, ck in COND_KEYS.items():
            r = rows.get((mid, cond))
            what = "C4" if cond == "C4_router" else ("LFM" if mid in LOCAL else f"{names[mid]} cost")
            specs = (("USDk", "usd_per_1000_queries", "usd2"), ("InTok", "mean_input_tokens", "intc"),
                     ("OutTok", "mean_output_tokens", "int"), ("ThinkTok", "mean_thinking_tokens", "int"),
                     ("Lat", "latency_mean_s", "dec1"), ("LatMed", "latency_median_s", "dec1"),
                     ("LatN", "n_latency", "int"), ("USDTotal", "total_cost_usd", "usd2"))
            for stem, col, kind in specs:
                name = f"{stem}{ck}{mk}"
                if r is None:
                    M.mark_pending(name, what)
                else:
                    M.num(name, getattr(r, col), kind)
    if cost is not None and not cost.empty:
        c3 = cost[cost.condition == "C3_guide"].set_index("model")
        if {"claude-haiku-5-5", "claude-fable-5-2"} <= set(c3.index):
            ratio = c3.loc["claude-fable-5-2", "usd_per_1000_queries"] / c3.loc["claude-haiku-5-5", "usd_per_1000_queries"]
            M.num("CostRatioFableHaikuCThree", ratio, "int")
        else:
            M.mark_pending("CostRatioFableHaikuCThree", "cost")
        claude_c = cost[cost.model.isin(CLAUDE)]
        M.num("LatMinAll", claude_c["latency_mean_s"].min(), "dec1")
        M.num("LatMaxAll", claude_c["latency_mean_s"].max(), "dec1")
        M.num("LatNAll", claude_c["n_latency"].min(), "int")
        M.text("PriceBasis", str(claude_c["price_basis"].iloc[0]))


def spend_macros(M: Macros) -> None:
    p = REPO / "results" / "spend.csv"
    if not p.exists():
        M.mark_missing("TotalSpendUSD", "spend.csv")
        return
    s = pd.read_csv(p)
    M.num("TotalSpendUSD", s["cost_usd"].sum(), "usd2")
    M.num("NSpendRows", len(s), "intc")
    M.num("NBatchCalls", s.loc[s.source == "batch", "n_items"].sum(), "intc")


def pilot_macros(M: Macros) -> dict[str, float]:
    out: dict[str, float] = {}
    p0, p1 = REPO / "results" / "pilot_v0_summary.csv", REPO / "results" / "pilot_v1_summary.csv"
    if not (p0.exists() and p1.exists()):
        for k in ("PilotN", "PilotAccVZero", "PilotAccVOne"):
            M.mark_missing(k, "pilot summaries")
        return out
    v0, v1 = pd.read_csv(p0), pd.read_csv(p1)
    M.num("PilotN", v0["n"].iloc[0], "int")
    M.num("PilotNAns", v0["n_ans"].iloc[0], "int")
    M.num("PilotNUnans", v0["n_unans"].iloc[0], "int")
    M.num("PilotCells", len(v0), "int")
    for col, stem in (("acc_answerable", "Acc"), ("acc_lenient", "Len"), ("halluc_rate", "Hallu"),
                      ("abst_f1", "AbstF")):
        a, b = v0[col].mean(), v1[col].mean()
        M.num(f"Pilot{stem}VZero", a, "pct")
        M.num(f"Pilot{stem}VOne", b, "pct")
        out[f"{stem}0"], out[f"{stem}1"] = a, b
    g0 = v0.loc[v0.condition == "C3_guide", "guid_microF1"].mean()
    g1 = v1.loc[v1.condition == "C3_guide", "guid_microF1"].mean()
    M.num("PilotGuidVZero", g0, "pct")
    M.num("PilotGuidVOne", g1, "pct")
    M.num("PilotNAccUp", int((v1.set_index(["model", "condition"])["acc_answerable"]
                              > v0.set_index(["model", "condition"])["acc_answerable"]).sum()), "int")
    return out


def rq5_macros(M: Macros, eff: pd.DataFrame | None, diffs: pd.DataFrame | None, tests: pd.DataFrame | None,
               names: dict[str, str]) -> None:
    if eff is None or eff.empty:
        M.mark_pending("RQFiveN", "RQ5")
        return
    M.num("RQFiveN", eff["n"].iloc[0], "int")
    M.num("RQFiveNAns", eff["n_answerable"].iloc[0], "int")
    M.num("RQFiveNUnans", eff["n_unanswerable"].iloc[0], "int")
    M.text("RQFiveModel", names.get(eff["model"].iloc[0], eff["model"].iloc[0]))
    M.text("RQFiveCond", COND_SHORT.get(eff["condition"].iloc[0], eff["condition"].iloc[0]))
    specs = {"hallucination_rate": ("Hallu", "pct"), "abstention_f1": ("AbstF", "pct"),
             "answerable_accuracy": ("Acc", "pct"), "lenient_accuracy_answerable": ("Len", "pct"),
             "abstention_rate": ("AbstRate", "pct"), "guidance_micro_f1": ("GuidMicro", "pct"),
             "assistance": ("Assist", "dec2"), "mean_thinking_tokens": ("ThinkTok", "int"),
             "mean_output_tokens": ("OutTok", "int"), "usd_per_query": ("USDq", "usd5")}
    for r in eff.itertuples(index=False):
        ek = {"low": "Low", "high": "High"}.get(r.effort, r.effort.capitalize())
        for col, (stem, kind) in specs.items():
            M.num(f"RQFive{stem}{ek}", getattr(r, col), kind)
            lo, hi = getattr(r, col + "_lo"), getattr(r, col + "_hi")
            s = f"[{fmt(lo, kind)}, {fmt(hi, kind)}]"
            M.add(f"RQFive{stem}{ek}CI", tex_minus(s), s)
    if diffs is not None:
        for r in diffs.itertuples(index=False):
            stem, kind = specs.get(r.metric, (None, None))
            if stem is None:
                continue
            k = "pp" if kind == "pct" else "dec2"
            M.num(f"RQFive{stem}Delta", r.diff, k)
            s = f"[{fmt(r.diff_lo, k)}, {fmt(r.diff_hi, k)}]"
            M.add(f"RQFive{stem}DeltaCI", tex_minus(s), s)
            M.add(f"RQFive{stem}PBoot", tex_p(r.p_boot), fmt_p(r.p_boot))
    if tests is not None:
        for r in tests.itertuples(index=False):
            o = {"abstain_decision": "Abst", "correct (vqa_acc>=0.5)": "Correct"}.get(r.outcome)
            if o:
                M.add(f"RQFive{o}PHolm", tex_p(r.p_holm), fmt_p(r.p_holm))
                M.text(f"RQFive{o}Method", str(r.method))
                M.num(f"RQFive{o}Discordant", r.n_a_only + r.n_b_only, "int")
        M.num("RQFiveFamily", tests["family_size"].iloc[0], "int")


def guidance_class_macros(M: Macros, gpc: pd.DataFrame | None, names: dict[str, str]) -> dict[str, Any]:
    """Per-class F1 (abstained subset) and micro-F1 on the fixed gold-unanswerable item set."""
    info: dict[str, Any] = {}
    for mid in CLAUDE + LOCAL:
        mk = MODEL_KEYS[mid]
        sub = None if gpc is None else gpc[(gpc.model == mid) & (gpc.condition == "C3_guide")]
        for subset, sk in (("abstained", ""), ("unanswerable", "Unans")):
            s = None if sub is None else sub[sub.subset == subset].set_index("flaw")
            for f in FLAWS:
                for stem, col, kind in (("GuidF", "f1", "pct"), ("GuidPrec", "precision", "pct"),
                                        ("GuidRec", "recall", "pct"), ("GuidSup", "support", "int"),
                                        ("GuidPred", "n_pred", "int")):
                    name = f"{stem}{sk}{f}{mk}"
                    if s is None or s.empty or f not in s.index:
                        M.mark_pending(name, "LFM" if mid in LOCAL else "guidance")
                    else:
                        M.num(name, s.loc[f, col], kind)
            name = f"GuidMicro{sk}Calc{mk}"
            if s is None or s.empty:
                M.mark_pending(name, "LFM" if mid in LOCAL else "guidance")
                continue
            tp = (s["recall"].fillna(0) * s["support"]).round()
            fp = s["n_pred"] - tp
            fn = s["support"] - tp
            micro = 2 * tp.sum() / (2 * tp.sum() + fp.sum() + fn.sum())
            M.num(name, micro, "pct")
            info[(mid, subset)] = s
            if subset == "unanswerable":
                info[("micro_unans", mid)] = micro
    micros = [info[("micro_unans", m)] for m in CLAUDE if ("micro_unans", m) in info]
    if micros:
        M.num("GuidMicroUnansCalcMin", min(micros), "pct")
        M.num("GuidMicroUnansCalcMax", max(micros), "pct")
    # Supports of the fixed unanswerable item set are the same for every model.
    for f in FLAWS:
        vals = [info[(m, "unanswerable")].loc[f, "support"] for m in CLAUDE
                if (m, "unanswerable") in info and f in info[(m, "unanswerable")].index]
        if vals:
            M.num(f"GuidSupUnans{f}", vals[0], "int")
        else:
            M.mark_pending(f"GuidSupUnans{f}", "guidance")
    return info


def qtype_macros(M: Macros, qt: pd.DataFrame | None, names: dict[str, str]) -> None:
    groups = {"reading_text": "Read", "other": "NonRead"}
    for mid in CLAUDE + LOCAL:
        mk = MODEL_KEYS[mid]
        for cond, ck in list(COND_KEYS.items())[:3]:
            for g, gk in groups.items():
                sub = None if qt is None else qt[(qt.model == mid) & (qt.condition == cond) & (qt.group == g)]
                for stem, col in (("Acc", "answerable_accuracy"), ("Hallu", "hallucination_rate"),
                                  ("Len", "lenient_accuracy_answerable")):
                    name = f"Q{gk}{stem}{ck}{mk}"
                    if sub is None or sub.empty:
                        M.mark_pending(name, "LFM" if mid in LOCAL else "qtype")
                    else:
                        M.num(name, sub[col].iloc[0], "pct")
    if qt is not None and not qt.empty:
        for g, gk in groups.items():
            s = qt[(qt.group == g) & (qt.model == CLAUDE[0]) & (qt.condition == "C1_plain")]
            if not s.empty:
                M.num(f"Q{gk}NAns", s["n_answerable"].iloc[0], "int")
                M.num(f"Q{gk}NUnans", s["n_unanswerable"].iloc[0], "int")


def subset_macros(M: Macros, ss: pd.DataFrame | None) -> None:
    for mid in CLAUDE + LOCAL:
        mk = MODEL_KEYS[mid]
        for cond, ck in list(COND_KEYS.items())[:3]:
            for subset, sk in (("excl_borderline", "ExclBorder"), ("borderline_only", "Border"),
                               ("exif6_only", "ExifSix"), ("excl_exif6", "ExclExifSix")):
                sub = None if ss is None else ss[(ss.model == mid) & (ss.condition == cond) & (ss.subset == subset)]
                for stem, col in (("Acc", "answerable_accuracy"), ("Hallu", "hallucination_rate")):
                    name = f"{sk}{stem}{ck}{mk}"
                    if sub is None or sub.empty:
                        M.mark_pending(name, "LFM" if mid in LOCAL else "subsets")
                    else:
                        M.num(name, sub[col].iloc[0], "pct")


def error_macros(M: Macros, ec: pd.DataFrame | None) -> None:
    cats = {"verbose_correct_metric_artifact": "Verbose", "over_abstention": "OverAbst",
            "wrong_guidance": "WrongGuid", "hallucination_reading_text": "HalluReadCases"}
    for mid in CLAUDE + LOCAL:
        mk = MODEL_KEYS[mid]
        for cond, ck in list(COND_KEYS.items())[:3]:
            for cat, stem in cats.items():
                name = f"Err{stem}{ck}{mk}"
                sub = None if ec is None else ec[(ec.model == mid) & (ec.condition == cond) & (ec.category == cat)]
                if sub is None or sub.empty:
                    M.mark_pending(name, "LFM" if mid in LOCAL else "errors")
                else:
                    M.num(name, sub["n_cases"].iloc[0], "int")
                    if cat == "verbose_correct_metric_artifact":
                        M.num(name + "Pct", sub["n_cases"].iloc[0] / sub["n_answerable"].iloc[0], "pct")


def assistance_macros(M: Macros, asum: pd.DataFrame | None, agrid: pd.DataFrame | None,
                      names: dict[str, str]) -> dict[str, Any]:
    info: dict[str, Any] = {}
    if asum is None or asum.empty:
        M.mark_missing("AssistNCombos", "assistance")
        return info
    M.num("AssistNCombos", agrid["combo"].nunique() if agrid is not None else float("nan"), "int")
    if agrid is not None:
        for col, stem in (("correct_answer", "Correct"), ("abstain_good_guidance", "GoodGuid"),
                          ("abstain_no_good_guidance", "NoGoodGuid"), ("hallucination", "Hallu")):
            vals = sorted(agrid[col].unique())
            s = ", ".join(f"{v:g}" for v in vals)
            M.add(f"AssistGrid{stem}", tex_minus(s), s)
    best = asum.sort_values(["share_rank1", "score_default"], ascending=False).iloc[0]
    M.text("AssistBestSystem", str(best.system))
    M.num("AssistBestShare", best.share_rank1, "pct")
    info["best"] = best
    for r in asum.itertuples(index=False):
        if r.model not in MODEL_KEYS or r.condition not in COND_KEYS:
            continue
        base = f"Assist{COND_KEYS[r.condition]}{MODEL_KEYS[r.model]}"
        M.num(base + "Min", r.score_min, "dec2")
        M.num(base + "Max", r.score_max, "dec2")
        M.num(base + "RankBest", r.rank_best, "int")
        M.num(base + "RankWorst", r.rank_worst, "int")
    M.num("AssistNSystems", len(asum), "int")
    return info


def router_macros(M: Macros, names: dict[str, str]) -> None:
    """RQ4 cost side (results/router/c4_<model>_eval_<gate>.json from `python -m src.router evaluate`)."""
    rdir = REPO / "results" / "router"
    avoided: list[float] = []
    for mid in CLAUDE + LOCAL:
        mk = MODEL_KEYS[mid]
        files = sorted(rdir.glob(f"c4_{mid}_eval_*.json")) if rdir.exists() else []
        primary = [f for f in files if f.stem.endswith("_unrec")] or files
        if not primary:
            for stem in ("RouterTau", "RouterCallsAvoided", "RouterSavingsPct"):
                M.mark_pending(f"{stem}{mk}", "C4")
            continue
        d = json.loads(primary[0].read_text(encoding="utf-8"))
        cost = d.get("cost", {}) or {}
        M.num(f"RouterTau{mk}", d.get("tau", float("nan")), "dec3")
        M.num(f"RouterCallsAvoided{mk}", cost.get("frac_calls_avoided", float("nan")), "pct")
        if mid in CLAUDE and not isnan(cost.get("frac_calls_avoided", float("nan"))):
            avoided.append(float(cost["frac_calls_avoided"]))
        sf = cost.get("savings_frac")
        M.num(f"RouterSavingsPct{mk}", float("nan") if sf is None else sf, "pct")
    if avoided:
        M.num("RouterCallsAvoidedMin", min(avoided), "pct", "Claude models")
        M.num("RouterCallsAvoidedMax", max(avoided), "pct", "Claude models")
    else:
        M.mark_pending("RouterCallsAvoidedMin", "C4")
        M.mark_pending("RouterCallsAvoidedMax", "C4")
    # probe quality on its held-out part of the training pool (results/probe/metrics_<encoder>_pooled.json)
    pm = sorted((REPO / "results" / "probe").glob("metrics_*_pooled.json"))
    probe_stems = ("ProbeAUROCUnrec", "ProbeAPUnrec", "ProbeMacroAUROC", "ProbeNEmbedded", "ProbeNPoolTotal",
                   "ProbeNHoldout")
    if not pm:
        for stem in probe_stems:
            M.mark_pending(stem, "C4")
        return
    d = json.loads(pm[0].read_text(encoding="utf-8"))
    unrec = d.get("per_label", {}).get("unrecognizable", {})
    M.num("ProbeAUROCUnrec", unrec.get("auroc", float("nan")), "dec2", "held-out AUROC, unrecognizable")
    M.num("ProbeAPUnrec", unrec.get("average_precision", float("nan")), "dec2", "held-out AP, unrecognizable")
    M.num("ProbeMacroAUROC", d.get("macro_auroc_main", float("nan")), "dec2", "macro AUROC, main labels")
    M.num("ProbeNEmbedded", d.get("n_stored", float("nan")), "intc", "training-pool images embedded")
    M.num("ProbeNPoolTotal", d.get("n_pool_total", float("nan")), "intc", "training pool size")
    M.num("ProbeNHoldout", d.get("n_holdout", float("nan")), "intc", "held-out part")


# =============================================================================================
# Ranges used in the text (computed, never typed)
# =============================================================================================
def range_macros(M: Macros, main: pd.DataFrame | None, names: dict[str, str]) -> None:
    if main is None:
        return
    claude = main[main.model.isin(CLAUDE)]
    for cond, ck in COND_KEYS.items():
        c = claude[claude.condition == cond]
        for col, (stem, kind) in MAIN_METRICS.items():
            if col not in ("hallucination_rate", "answerable_accuracy", "lenient_accuracy_answerable",
                           "abstention_f1", "guidance_micro_f1", "guidance_macro_f1", "abstention_precision",
                           "coverage", "assistance"):
                continue
            v = c[col].dropna()
            if v.empty:
                if cond == "C4_router":  # router not run yet: keep the text compilable
                    for suffix in ("Min", "Max", "ArgMin", "ArgMax"):
                        M.mark_pending(f"{stem}{ck}{suffix}", "C4")
                continue
            M.num(f"{stem}{ck}Min", v.min(), kind)
            M.num(f"{stem}{ck}Max", v.max(), kind)
            M.text(f"{stem}{ck}ArgMin", names[c.loc[v.idxmin(), "model"]])
            M.text(f"{stem}{ck}ArgMax", names[c.loc[v.idxmax(), "model"]])
    # format failures across every Claude cell (for "at most X% of responses")
    for col, stem in (("parse_failure_rate", "ParseFail"), ("refusal_rate", "Refusal"), ("truncation_rate", "Trunc")):
        M.num(f"Max{stem}", claude[col].max(), "pct")
    c3 = claude[claude.condition == "C3_guide"]["guidance_n_items"].dropna()
    if not c3.empty:
        M.num("GuidNCThreeMin", c3.min(), "int")
        M.num("GuidNCThreeMax", c3.max(), "int")
    # drop C1 -> C2/C3 across the Claude models, as unsigned percentage points (for "cut by X-Y points")
    wide = claude.set_index(["model", "condition"])
    for col, stem in (("hallucination_rate", "Hallu"), ("answerable_accuracy", "Acc")):
        for b in ("C2_abstain", "C3_guide", "C4_router"):
            drops = [wide.loc[(m, "C1_plain"), col] - wide.loc[(m, b), col] for m in CLAUDE
                     if (m, "C1_plain") in wide.index and (m, b) in wide.index]
            if drops:
                M.num(f"Drop{stem}COne{COND_KEYS[b]}Min", min(drops), "pct")
                M.num(f"Drop{stem}COne{COND_KEYS[b]}Max", max(drops), "pct")
            elif b == "C4_router":
                M.mark_pending(f"Drop{stem}COne{COND_KEYS[b]}Min", "C4")
                M.mark_pending(f"Drop{stem}COne{COND_KEYS[b]}Max", "C4")
    # change C1 -> C3 / C1 -> C2 per model (pp)
    for mid in CLAUDE + LOCAL:
        mk = MODEL_KEYS[mid]
        rows = main[main.model == mid].set_index("condition")
        for col, stem in (("hallucination_rate", "Hallu"), ("answerable_accuracy", "Acc"),
                          ("lenient_accuracy_answerable", "Len"), ("coverage", "Cov"),
                          ("accuracy_when_answering", "AccAns")):
            for a, b in (("C1_plain", "C2_abstain"), ("C1_plain", "C3_guide"), ("C1_plain", "C4_router")):
                name = f"Chg{stem}{COND_KEYS[a]}{COND_KEYS[b]}{mk}"
                if a in rows.index and b in rows.index:
                    M.num(name, rows.loc[b, col] - rows.loc[a, col], "pp")
                else:
                    M.mark_pending(name, "LFM" if mid in LOCAL else "data")


# =============================================================================================
# Table bodies
# =============================================================================================
def cell(x: Any, kind: str) -> str:
    return r"\na" if isnan(x) else tex_minus(fmt(x, kind))


def cell_ci(x: Any, lo: Any, hi: Any, kind: str) -> str:
    if isnan(x):
        return r"\na"
    if isnan(lo) or isnan(hi):
        return cell(x, kind)
    return tex_minus(fmt(x, kind)) + r"\,{\tiny[" + tex_minus(fmt(lo, kind)) + "," + tex_minus(fmt(hi, kind)) + "]}"


def tab_main(main: pd.DataFrame | None, cost: pd.DataFrame | None, names: dict[str, str]) -> str:
    """Body of the main results table (10 columns)."""
    ncol = 10
    rows = {} if main is None else {(r.model, r.condition): r for r in main.itertuples(index=False)}
    usd = {} if cost is None else {(r.model, r.condition): r.usd_per_1000_queries for r in cost.itertuples()}
    out = ["% AUTO-GENERATED by scripts/paper_numbers.py from results/tables/main_table.csv + cost_latency.csv"]
    any_c4 = any(c == "C4_router" for (_, c) in rows)
    for i, mid in enumerate(CLAUDE + LOCAL):
        conds = [c for c in COND_KEYS if (mid, c) in rows]
        if i:
            out.append(r"\midrule")
        if not conds:
            label = names[mid] + (" (on-device)" if mid in LOCAL else "")
            out.append(rf"{label} & \multicolumn{{{ncol - 1}}}{{l}}{{C1--C3: \pending{{LFM}}}} \\")
            continue
        for j, cond in enumerate(conds):
            r = rows[(mid, cond)]
            name = names[mid] if j == 0 else ""
            out.append(" & ".join([
                name, COND_SHORT[cond].split()[0],
                cell_ci(r.answerable_accuracy, r.answerable_accuracy_lo, r.answerable_accuracy_hi, "pct"),
                cell(r.lenient_accuracy_answerable, "pct"),
                cell(r.abstention_rate, "pct"),
                cell(r.abstention_f1, "pct"),
                cell_ci(r.hallucination_rate, r.hallucination_rate_lo, r.hallucination_rate_hi, "pct"),
                cell(r.guidance_micro_f1, "pct"),
                cell(r.assistance, "dec2"),
                cell(usd.get((mid, cond), float("nan")), "usd2"),
            ]) + r" \\")
    if not any_c4:
        out.append(r"\midrule")
        out.append(rf"\multicolumn{{{ncol}}}{{l}}{{C4 Router (all models): \pending{{C4}}}} \\")
    return "\n".join(out) + "\n"


def tab_paired(pt: pd.DataFrame | None, names: dict[str, str]) -> str:
    out = ["% AUTO-GENERATED by scripts/paper_numbers.py from results/tables/paired_tests.csv"]
    if pt is None:
        return out[0] + "\n" + r"\multicolumn{6}{l}{\missingnum{paired tests}} \\" + "\n"
    pt = pt[pt.comparison == "condition"]
    first = True
    for mid in CLAUDE + LOCAL:
        sub = pt[pt.model_a == mid]
        if sub.empty:
            if mid in LOCAL:
                out.append(r"\midrule")
                out.append(rf"{names[mid]} & \multicolumn{{5}}{{l}}{{\pending{{LFM}}}} \\")
            continue
        if not first:
            out.append(r"\midrule")
        first = False
        for j, (a, b) in enumerate((("C1_plain", "C2_abstain"), ("C1_plain", "C3_guide"))):
            cells = [names[mid] if j == 0 else "", f"{a[:2]}$\\to${b[:2]}"]
            for outcome in ("abstain_decision", "correct (vqa_acc>=0.5)"):
                r = sub[(sub.condition_a == a) & (sub.condition_b == b) & (sub.outcome == outcome)]
                if r.empty:
                    cells += [r"\na", r"\na"]
                    continue
                r = r.iloc[0]
                d, lo, hi = -r["diff"], -r["diff_hi"], -r["diff_lo"]
                sig = str(r["reject_holm_0.05"]).strip().lower() == "true"
                dtxt = tex_minus(fmt(d, "pp"))
                if sig:
                    dtxt = r"\textbf{" + dtxt + "}"
                cells.append(dtxt + r"\,{\tiny[" + tex_minus(fmt(lo, "pp")) + "," + tex_minus(fmt(hi, "pp")) + "]}")
                cells.append(tex_p(r["p_holm"]))
            out.append(" & ".join(cells) + r" \\")
    return "\n".join(out) + "\n"


def tab_rq5(eff: pd.DataFrame | None, diffs: pd.DataFrame | None) -> str:
    out = ["% AUTO-GENERATED by scripts/paper_numbers.py from results/tables/rq5_effort.csv + rq5_diffs.csv"]
    if eff is None or eff.empty:
        return out[0] + "\n" + r"\multicolumn{4}{l}{\pending{RQ5}} \\" + "\n"
    e = eff.set_index("effort")
    d = None if diffs is None else diffs.set_index("metric")
    specs = [("hallucination_rate", "Hallucination rate (\\%)", "pct"),
             ("abstention_f1", "Abstention F1 (\\%)", "pct"),
             ("answerable_accuracy", "Answerable acc., official (\\%)", "pct"),
             ("guidance_micro_f1", "Guidance micro-F1 (\\%)", "pct"),
             ("mean_thinking_tokens", "Thinking tokens / query", "int"),
             ("usd_per_query", "USD / 1k queries", "usd2k")]
    for col, label, kind in specs:
        vals = []
        for eff_name in ("low", "high"):
            if eff_name not in e.index:
                vals.append(r"\na")
                continue
            v = e.loc[eff_name, col]
            vals.append(cell(v * 1000, "usd2") if kind == "usd2k" else cell(v, kind))
        if d is not None and col in d.index:
            k = "pp" if kind == "pct" else "dec2"
            dd = d.loc[col]
            delta = tex_minus(fmt(dd["diff"], k)) + r"\,{\tiny[" + tex_minus(fmt(dd["diff_lo"], k)) + "," \
                + tex_minus(fmt(dd["diff_hi"], k)) + "]}"
        else:
            delta = r"\na"
        out.append(" & ".join([label, *vals, delta]) + r" \\")
    return "\n".join(out) + "\n"


def tab_guidance(info: dict[str, Any], names: dict[str, str]) -> str:
    """Per-class F1 on abstained items (C3), with crowd support per model."""
    out = ["% AUTO-GENERATED by scripts/paper_numbers.py from results/tables/guidance_per_class.csv (subset=abstained)"]
    for f in FLAWS:
        cells = [f]
        for mid in CLAUDE + LOCAL:
            s = info.get((mid, "abstained"))
            if s is None or f not in s.index:
                cells.append(r"\pending{LFM}" if mid in LOCAL else r"\na")
            else:
                cells.append(cell(s.loc[f, "f1"], "pct") + r"\,{\tiny(" + fmt(s.loc[f, "support"], "int") + ")}")
        out.append(" & ".join(cells) + r" \\")
    return "\n".join(out) + "\n"


def tab_cost(cost: pd.DataFrame | None, names: dict[str, str]) -> str:
    out = ["% AUTO-GENERATED by scripts/paper_numbers.py from results/tables/cost_latency.csv"]
    rows = {} if cost is None else {(r.model, r.condition): r for r in cost.itertuples(index=False)}
    for i, mid in enumerate(CLAUDE + LOCAL):
        conds = [c for c in list(COND_KEYS)[:3] if (mid, c) in rows]
        if not conds:
            out.append(r"\midrule")
            out.append(rf"{names[mid]} & \multicolumn{{6}}{{l}}{{\pending{{LFM}}}} \\")
            continue
        if i:
            out.append(r"\midrule")
        for j, cond in enumerate(conds):
            r = rows[(mid, cond)]
            out.append(" & ".join([names[mid] if j == 0 else "", cond[:2], cell(r.usd_per_1000_queries, "usd2"),
                                   cell(r.mean_input_tokens, "intc"), cell(r.mean_output_tokens, "int"),
                                   cell(r.mean_thinking_tokens, "int"), cell(r.latency_mean_s, "dec1")]) + r" \\")
    return "\n".join(out) + "\n"


# =============================================================================================
# Claim checks: every qualitative statement in paper/*.tex that is not itself a macro
# =============================================================================================
@dataclass
class Claim:
    cid: str
    text: str
    ok: bool | None  # None = cannot be checked yet (data missing)


def claims(main: pd.DataFrame | None, pt: pd.DataFrame | None, gpc_info: dict[str, Any],
           eff_diffs: pd.DataFrame | None, asum: pd.DataFrame | None, qt: pd.DataFrame | None,
           ss: pd.DataFrame | None, cost: pd.DataFrame | None, pilot: dict[str, float]) -> list[Claim]:
    out: list[Claim] = []

    def add(cid: str, text: str, fn: Callable[[], bool]) -> None:
        try:
            out.append(Claim(cid, text, bool(fn())))
        except (KeyError, IndexError, TypeError, ValueError, AttributeError):
            out.append(Claim(cid, text, None))

    m = None if main is None else main[main.model.isin(CLAUDE)].set_index(["model", "condition"])

    def v(mid: str, cond: str, col: str) -> float:
        return float(m.loc[(mid, cond), col])

    add("rq1_hallu_monotone", "C1 hallucination does not increase along Haiku -> Sonnet -> Opus -> Fable",
        lambda: all(v(a, "C1_plain", "hallucination_rate") >= v(b, "C1_plain", "hallucination_rate")
                    for a, b in itertools.pairwise(CLAUDE)))
    add("rq1_hallu_step", "C1 hallucination CIs: Sonnet and Opus do not overlap (step between them)",
        lambda: v("claude-sonnet-5-5", "C1_plain", "hallucination_rate_lo")
        > v("claude-opus-5-5", "C1_plain", "hallucination_rate_hi"))
    add("rq1_hallu_pairs_overlap", "C1 hallucination CIs overlap within the pairs Haiku/Sonnet and Opus/Fable",
        lambda: v("claude-haiku-5-5", "C1_plain", "hallucination_rate_lo")
        <= v("claude-sonnet-5-5", "C1_plain", "hallucination_rate_hi")
        and v("claude-opus-5-5", "C1_plain", "hallucination_rate_lo")
        <= v("claude-fable-5-2", "C1_plain", "hallucination_rate_hi"))
    def size_sig(outcome: str) -> list[tuple[str, str]]:
        s = pt[(pt.comparison == "model_size") & (pt.condition_a == "C1_plain") & (pt.outcome == outcome)]
        return [(r["model_a"], r["model_b"]) for _, r in s.iterrows()
                if str(r["reject_holm_0.05"]).strip().lower() == "true"]

    add("rq1_size_sig_only_sonnet_opus",
        "C1 abstain decisions of adjacent tiers differ (Holm) only between Sonnet and Opus",
        lambda: size_sig("abstain_decision") == [("claude-sonnet-5-5", "claude-opus-5-5")])
    add("rq1_acc_haiku_best", "C1 official answerable accuracy: Haiku highest, Fable lowest of the four",
        lambda: max(CLAUDE, key=lambda x: v(x, "C1_plain", "answerable_accuracy")) == "claude-haiku-5-5"
        and min(CLAUDE, key=lambda x: v(x, "C1_plain", "answerable_accuracy")) == "claude-fable-5-2")
    add("rq1_lenient_reverses", "C1 lenient accuracy: Fable highest, Haiku lowest (official ranking reverses)",
        lambda: max(CLAUDE, key=lambda x: v(x, "C1_plain", "lenient_accuracy_answerable")) == "claude-fable-5-2"
        and min(CLAUDE, key=lambda x: v(x, "C1_plain", "lenient_accuracy_answerable")) == "claude-haiku-5-5")
    add("rq1_verbose_more_large", "C1 verbose-correct artifacts: Haiku has fewer than each larger model",
        lambda: True)  # replaced below when error table is available
    add("rq2_hallu_order", "For every Claude model: hallucination C3 < C2 < C1",
        lambda: all(v(x, "C3_guide", "hallucination_rate") < v(x, "C2_abstain", "hallucination_rate")
                    < v(x, "C1_plain", "hallucination_rate") for x in CLAUDE))
    add("rq2_abstf_up", "For every Claude model: abstention F1 C3 > C1 and C2 > C1",
        lambda: all(v(x, "C3_guide", "abstention_f1") > v(x, "C1_plain", "abstention_f1")
                    and v(x, "C2_abstain", "abstention_f1") > v(x, "C1_plain", "abstention_f1") for x in CLAUDE))
    add("rq2_precision_down", "For every Claude model: abstention precision C3 < C1 (more over-abstention)",
        lambda: all(v(x, "C3_guide", "abstention_precision") < v(x, "C1_plain", "abstention_precision")
                    for x in CLAUDE))
    add("rq2_opus_format", "Opus C1->C3: official accuracy falls more than twice as much as lenient accuracy",
        lambda: (v("claude-opus-5-5", "C1_plain", "answerable_accuracy") - v("claude-opus-5-5", "C3_guide",
                                                                             "answerable_accuracy"))
        > 2 * (v("claude-opus-5-5", "C1_plain", "lenient_accuracy_answerable")
               - v("claude-opus-5-5", "C3_guide", "lenient_accuracy_answerable")))
    add("rq2_sonnet_coverage", "Sonnet C1->C3: coverage falls by more than 10 points",
        lambda: v("claude-sonnet-5-5", "C1_plain", "coverage") - v("claude-sonnet-5-5", "C3_guide", "coverage") > 0.10)
    add("rq2_abst_sig_all", "C1 vs C3 abstain decisions differ after Holm for every Claude model",
        lambda: all(str(r["reject_holm_0.05"]).lower() == "true" for _, r in pt[
            (pt.comparison == "condition") & pt.model_a.isin(CLAUDE) & (pt.condition_a == "C1_plain")
            & (pt.condition_b == "C3_guide") & (pt.outcome == "abstain_decision")].iterrows())
        and len(pt[(pt.comparison == "condition") & pt.model_a.isin(CLAUDE) & (pt.condition_a == "C1_plain")
                   & (pt.condition_b == "C3_guide") & (pt.outcome == "abstain_decision")]) == len(CLAUDE))

    def cls_ok() -> bool:
        for mid in CLAUDE:
            for subset in ("abstained", "unanswerable"):
                s = gpc_info[(mid, subset)]
                f1 = s["f1"].fillna(0)
                if set(f1.sort_values(ascending=False).index[:2]) != {"BLR", "FRM"}:
                    return False
                if set(f1.sort_values().index[:2]) != {"OBS", "OTH"}:
                    return False
        return True

    add("rq3_class_order", "Per-class F1 (C3; abstained and unanswerable subsets): BLR and FRM highest, OBS and "
        "OTH lowest, every model", cls_ok)

    def sig_set(a: str, b: str, outcome: str, sign: int) -> set[str]:
        s = pt[(pt.comparison == "condition") & pt.model_a.isin(CLAUDE) & (pt.condition_a == a)
               & (pt.condition_b == b) & (pt.outcome == outcome)]
        return {r["model_a"] for _, r in s.iterrows()
                if str(r["reject_holm_0.05"]).strip().lower() == "true" and sign * r["diff"] > 0}

    add("rq2_c3_drop_sonnet_opus_only", "C1 -> C3 significant correctness drop for exactly Sonnet and Opus",
        lambda: sig_set("C1_plain", "C3_guide", "correct (vqa_acc>=0.5)", +1)
        == {"claude-sonnet-5-5", "claude-opus-5-5"})
    add("rq2_opus_less_coverage_loss", "C1 -> C3 coverage loss: Opus loses less than Sonnet",
        lambda: v("claude-opus-5-5", "C1_plain", "coverage") - v("claude-opus-5-5", "C3_guide", "coverage")
        < v("claude-sonnet-5-5", "C1_plain", "coverage") - v("claude-sonnet-5-5", "C3_guide", "coverage"))
    add("rq3_overpredict", "DRK and BRT are predicted more often than the crowd marks them (every model, C3)",
        lambda: all(gpc_info[(mid, "abstained")].loc[f, "n_pred"] > gpc_info[(mid, "abstained")].loc[f, "support"]
                    for mid in CLAUDE for f in ("DRK", "BRT")))
    add("rq5_null", "RQ5: the CI of the hallucination difference (high - low) contains 0",
        lambda: float(eff_diffs.set_index("metric").loc["hallucination_rate", "diff_lo"]) <= 0
        <= float(eff_diffs.set_index("metric").loc["hallucination_rate", "diff_hi"]))
    add("assist_order", "Assistance (default weights): C3 > C2 > C1 for every Claude model",
        lambda: all(v(x, "C3_guide", "assistance") > v(x, "C2_abstain", "assistance") > v(x, "C1_plain", "assistance")
                    for x in CLAUDE))
    add("assist_c1_last", "Assistance: every C1 system ranks below every C3 system for every weight combination",
        lambda: asum[asum.condition == "C1_plain"]["rank_best"].min() > asum[asum.condition == "C3_guide"]["rank_worst"].max())
    add("qtype_read_acc_lower", "C1: reading-text accuracy < accuracy on other questions, every Claude model",
        lambda: all(qt[(qt.model == x) & (qt.condition == "C1_plain") & (qt.group == "reading_text")][
            "answerable_accuracy"].iloc[0] < qt[(qt.model == x) & (qt.condition == "C1_plain")
                                                & (qt.group == "other")]["answerable_accuracy"].iloc[0]
            for x in CLAUDE))
    add("qtype_read_hallu_lower", "C1: reading-text hallucination < hallucination on other questions, every model",
        lambda: all(qt[(qt.model == x) & (qt.condition == "C1_plain") & (qt.group == "reading_text")][
            "hallucination_rate"].iloc[0] < qt[(qt.model == x) & (qt.condition == "C1_plain")
                                               & (qt.group == "other")]["hallucination_rate"].iloc[0]
            for x in CLAUDE))
    add("borderline_up", "Excluding borderline items raises C1 accuracy for every Claude model",
        lambda: all(ss[(ss.model == x) & (ss.condition == "C1_plain") & (ss.subset == "excl_borderline")][
            "answerable_accuracy"].iloc[0] > v(x, "C1_plain", "answerable_accuracy") for x in CLAUDE))
    add("cost_order", "C3 cost per query increases Haiku < Sonnet < Opus < Fable",
        lambda: list(cost[(cost.condition == "C3_guide") & cost.model.isin(CLAUDE)]
                     .sort_values("usd_per_1000_queries")["model"]) == CLAUDE)
    add("pilot_acc_up", "Pilot: prompts v1 raised mean answerable accuracy over v0",
        lambda: pilot["Acc1"] > pilot["Acc0"])
    add("rq2_prompt_beats_size", "Every Claude model under C2 or C3 hallucinates less than every Claude model under C1",
        lambda: max(v(x, c, "hallucination_rate") for x in CLAUDE for c in ("C2_abstain", "C3_guide"))
        < min(v(x, "C1_plain", "hallucination_rate") for x in CLAUDE))
    add("rq2_c2_no_sig_drop", "C1 -> C2: no Claude model loses binary correctness significantly (Holm)",
        lambda: not any(str(r["reject_holm_0.05"]).lower() == "true" and r["diff"] > 0 for _, r in pt[
            (pt.comparison == "condition") & pt.model_a.isin(CLAUDE) & (pt.condition_a == "C1_plain")
            & (pt.condition_b == "C2_abstain") & (pt.outcome == "correct (vqa_acc>=0.5)")].iterrows()))
    add("rq2_fable_c2_up", "Fable C1 -> C2: binary correctness rises significantly (Holm)",
        lambda: any(str(r["reject_holm_0.05"]).lower() == "true" and r["diff"] < 0 for _, r in pt[
            (pt.comparison == "condition") & (pt.model_a == "claude-fable-5-2") & (pt.condition_a == "C1_plain")
            & (pt.condition_b == "C2_abstain") & (pt.outcome == "correct (vqa_acc>=0.5)")].iterrows()))
    add("rq2_opus_vs_sonnet_mechanism",
        "C1 -> C3: Opus accuracy-when-answering falls by > 5 pp; Sonnet's changes by < 1 pp (its loss is coverage)",
        lambda: v("claude-opus-5-5", "C1_plain", "accuracy_when_answering")
        - v("claude-opus-5-5", "C3_guide", "accuracy_when_answering") > 0.05
        and abs(v("claude-sonnet-5-5", "C1_plain", "accuracy_when_answering")
                - v("claude-sonnet-5-5", "C3_guide", "accuracy_when_answering")) < 0.01)
    add("rq3_unans_lower", "Guidance micro-F1 on the fixed unanswerable set < on abstained items, every model",
        lambda: all(gpc_info[("micro_unans", x)] < v(x, "C3_guide", "guidance_micro_f1") for x in CLAUDE))
    add("assist_haiku_fable_overlap", "C3 assistance CIs of Haiku and Fable overlap",
        lambda: v("claude-haiku-5-5", "C3_guide", "assistance_hi") >= v("claude-fable-5-2", "C3_guide", "assistance_lo"))
    add("rq5_low_no_thinking", "RQ5: at effort low the model produced (almost) no thinking tokens (mean < 1)",
        lambda: True)  # replaced in build() where rq5_effort.csv is available
    add("rq5_tests_ns", "RQ5: neither McNemar test is significant after Holm", lambda: True)  # replaced in build()
    add("assist_best_all", "The best assistance system ranks first under every weight combination",
        lambda: float(asum["share_rank1"].max()) == 1.0)
    # RQ4 (C4 router): only checked once the C4 rows exist, so a missing router run is not a failed claim
    if m is not None and any(c == "C4_router" for _, c in m.index):
        def drop(x: str, col: str) -> float:
            return v(x, "C1_plain", col) - v(x, "C4_router", col)

        add("rq4_hallu_between", "For every Claude model: hallucination C3 < C4 < C1",
            lambda: all(v(x, "C3_guide", "hallucination_rate") < v(x, "C4_router", "hallucination_rate")
                        < v(x, "C1_plain", "hallucination_rate") for x in CLAUDE))
        add("rq4_acc_small", "C1 -> C4: official answerable accuracy falls by at most 2.5 points, every model",
            lambda: all(0 <= drop(x, "answerable_accuracy") <= 0.025 for x in CLAUDE))
        add("rq4_haiku_most", "C1 -> C4: the hallucination drop is largest for Haiku",
            lambda: max(CLAUDE, key=lambda x: drop(x, "hallucination_rate")) == "claude-haiku-5-5")
        add("rq4_haiku_over_dev_limit", "C1 -> C4: Haiku's eval accuracy drop exceeds the 2-point limit set on dev",
            lambda: drop("claude-haiku-5-5", "answerable_accuracy") > 0.02)
        add("rq4_assist_between", "Assistance (default weights): C1 < C4 < C3 for every Claude model",
            lambda: all(v(x, "C1_plain", "assistance") < v(x, "C4_router", "assistance")
                        < v(x, "C3_guide", "assistance") for x in CLAUDE))
    return out


# =============================================================================================
# README / LEARNING snippets
# =============================================================================================
def readme_snippet(M: Macros, names: dict[str, str], cl: dict[str, bool | None]) -> str:
    g = M.get
    h = [f"{names[m]} {g('HalluCOne' + MODEL_KEYS[m])}%" for m in CLAUDE]
    lines = [
        (f"- **Data.** {g('NEval')} VizWiz-VQA validation questions asked by blind people "
        f"({g('NUnans')} unanswerable according to the crowd), each with VizWiz-QualityIssues flaw labels."),
        f"- **RQ1: a plain prompt hallucinates.** Asked to just answer (C1), the four Claude models still answered "
        f"{g('HalluCOneMin')}–{g('HalluCOneMax')}% of the unanswerable questions ({'; '.join(h)}). "
        + ("Hallucination falls with model size, mostly in one step between Sonnet 5.5 and Opus 5.5. "
           if cl.get("rq1_hallu_monotone") and cl.get("rq1_hallu_step") else "")
        + ("Under the official exact-match VizWiz accuracy the smallest model is the most accurate "
           f"({g('AccCOneHaiku')}% vs {g('AccCOneFable')}% for Fable 5.2), but a lenient containment metric reverses "
           f"the order ({g('LenCOneHaiku')}% vs {g('LenCOneFable')}%): larger models more often give correct answers "
           "that are not verbatim crowd answers."
           if cl.get("rq1_acc_haiku_best") and cl.get("rq1_lenient_reverses") else ""),
        (f"- **RQ2: asking to abstain or to guide helps.** The Guide prompt (C3) cuts hallucination to "
        f"{g('HalluCThreeMin')}–{g('HalluCThreeMax')}% and raises abstention F1 to {g('AbstFCThreeMin')}–"
        f"{g('AbstFCThreeMax')}%. Answerable accuracy drops significantly (McNemar, Holm-corrected) for "
        f"{g('ModelsSigCorrectCOneCThreeDown')} only."),
        f"- **RQ3: guidance matches crowd flaws moderately.** When C3 abstains, its flaw categories match the crowd "
        f"labels with micro-F1 {g('GuidMicroCThreeMin')}–{g('GuidMicroCThreeMax')}%"
        + (" (blur and framing well, obstruction and 'other' poorly)." if cl.get("rq3_class_order") else "."),
        (f"- **RQ5: more reasoning effort did not help.** {g('RQFiveModel')}, effort low → high on {g('RQFiveN')} items: "
        f"hallucination {g('RQFiveHalluDelta')} pp (95% CI {g('RQFiveHalluDeltaCI')})."),
        (f"- **Cost.** ${g('USDkCThreeHaiku')} (Haiku 5.5) to ${g('USDkCThreeFable')} (Fable 5.2) per 1,000 Guide "
        f"queries at batch prices; logged API spend so far ${g('TotalSpendUSD')} (cap ${g('BudgetUSD')})."),
    ]
    c4_ready = "pending" not in g("HalluCFourHaiku")
    if c4_ready:
        lines.insert(4, (  # before RQ5
            f"- **RQ4: a cheap router helps a little.** A linear probe on frozen SigLIP embeddings skips the VLM on "
            f"photos it judges unrecognizable ({g('RouterCallsAvoidedMin')}–{g('RouterCallsAvoidedMax')}% of "
            f"queries) and returns template guidance. It cuts C1 hallucination by {g('DropHalluCOneCFourMin')}–"
            f"{g('DropHalluCOneCFourMax')} points at a cost of {g('DropAccCOneCFourMin')}–{g('DropAccCOneCFourMax')} "
            f"points of answerable accuracy, far less than the Guide prompt."))
    lines.append("- **Pending.** The on-device LFM2.5-VL-1.6B runs. Its rows show `[pending]` in the paper until the "
                 "data exists." if c4_ready else
                 "- **Pending.** RQ4 (C4 quality-flaw router) and the on-device LFM2.5-VL-1.6B runs. Their rows show "
                 "`[pending]` in the paper until the data exists.")
    return "\n".join(lines) + "\n"


def cheatsheet_snippet(M: Macros, names: dict[str, str]) -> str:
    g = M.get
    head = "| | " + " | ".join(names[m] for m in CLAUDE) + " |"
    sep = "|---|" + "---|" * len(CLAUDE)
    rows = []
    for label, stem, unit in (("Hallucination, C1 Plain", "HalluCOne", "%"), ("Hallucination, C3 Guide", "HalluCThree", "%"),
                              ("Answerable acc. (official), C1", "AccCOne", "%"),
                              ("Answerable acc. (lenient), C1", "LenCOne", "%"),
                              ("Answerable acc. (official), C3", "AccCThree", "%"),
                              ("Abstention F1, C3", "AbstFCThree", "%"), ("Guidance micro-F1, C3", "GuidMicroCThree", "%"),
                              ("Assistance score, C3", "AssistCThree", ""), ("USD per 1k queries, C3", "USDkCThree", "")):
        rows.append(f"| {label} | " + " | ".join(g(stem + MODEL_KEYS[m]) + unit for m in CLAUDE) + " |")
    extra = [
        "",
        (f"- Eval set: {g('NEval')} items ({g('NAns')} answerable, {g('NUnans')} unanswerable); "
        f"{g('NBoot')} bootstrap resamples, seed {g('BootSeed')}; McNemar + Holm over a family of {g('HolmFamily')} tests."),
        f"- Significant C1→C3 accuracy drop (Holm): {g('ModelsSigCorrectCOneCThreeDown')}.",
        (f"- RQ5 ({g('RQFiveModel')}, n={g('RQFiveN')}): hallucination {g('RQFiveHalluLow')}% → {g('RQFiveHalluHigh')}% "
        f"(Δ {g('RQFiveHalluDelta')} pp, CI {g('RQFiveHalluDeltaCI')}); thinking tokens/query "
        f"{g('RQFiveThinkTokLow')} → {g('RQFiveThinkTokHigh')}."),
        (f"- Pilot (prompts v0 → v1, {g('PilotN')} items, {g('PilotCells')} cells): mean official answerable accuracy "
        f"{g('PilotAccVZero')}% → {g('PilotAccVOne')}%."),
        (f"- Official metric port checked against the official VizWiz code on {g('MetricVerifyN')} cases "
        f"({g('MetricVerifyMismatch')} mismatches). Total API spend ${g('TotalSpendUSD')} (cap ${g('BudgetUSD')})."),
    ]
    if "pending" not in g("HalluCFourHaiku"):
        extra += [
            (f"- RQ4 (C4 router, τ tuned on dev): calls avoided {g('RouterCallsAvoidedMin')}–"
             f"{g('RouterCallsAvoidedMax')}%; C1 hallucination cut by {g('DropHalluCOneCFourMin')}–"
             f"{g('DropHalluCOneCFourMax')} points for {g('DropAccCOneCFourMin')}–{g('DropAccCOneCFourMax')} points of "
             f"accuracy; probe held-out AUROC (unrecognizable) {g('ProbeAUROCUnrec')}."),
            "- Pending: the on-device LFM2.5-VL-1.6B.",
        ]
    else:
        extra.append("- Pending: C4 router (RQ4) and the on-device LFM2.5-VL-1.6B.")
    return "\n".join([head, sep, *rows, *extra]) + "\n"


def inject(path: Path, tag: str, body: str) -> bool:
    """Replace the text between '<!-- BEGIN AUTO: tag -->' and '<!-- END AUTO: tag -->' (markers kept)."""
    if not path.exists():
        return False
    text = path.read_text(encoding="utf-8")
    begin, end = f"<!-- BEGIN AUTO: {tag} -->", f"<!-- END AUTO: {tag} -->"
    i, j = text.find(begin), text.find(end)
    if i < 0 or j < 0 or j < i:
        return False
    new = text[: i + len(begin)] + "\n" + body + text[j:]
    if new != text:
        path.write_text(new, encoding="utf-8", newline="\n")
    return True


# =============================================================================================
# Main
# =============================================================================================
def build(no_inject: bool = False) -> tuple[Macros, list[Claim]]:
    models_cfg = load_yaml(REPO / "configs" / "models.yaml")
    router_cfg = load_yaml(REPO / "configs" / "router.yaml")
    names = model_names(models_cfg)
    run_info_p = TABLES / "run_info.json"
    run_info = json.loads(run_info_p.read_text(encoding="utf-8")) if run_info_p.exists() else {}

    main = read_csv("main_table.csv")
    common = read_csv("main_table_common.csv")
    pt = read_csv("paired_tests.csv")
    cost = read_csv("cost_latency.csv")
    eff, diffs, tests = read_csv("rq5_effort.csv"), read_csv("rq5_diffs.csv"), read_csv("rq5_tests.csv")
    gpc = read_csv("guidance_per_class.csv")
    qt = read_csv("question_type.csv")
    ss = read_csv("sensitivity_subsets.csv")
    ec = read_csv("error_category_counts.csv")
    asum, agrid = read_csv("assistance_sensitivity_summary.csv"), read_csv("assistance_sensitivity.csv")

    M = Macros()
    for mid, mk in MODEL_KEYS.items():
        M.text(f"Name{mk}", names[mid])
    counts_macros(M, main, run_info)
    if common is not None and not common.empty:
        M.num("NCommon", common["n"].iloc[0], "intc")
        M.text("CommonEqualsMain", "yes" if main is not None and set(common["n"]) == set(main["n"]) else "no")
    splits_macros(M)
    doc_facts(M, models_cfg, router_cfg)
    main_table_macros(M, main, names)
    range_macros(M, main, names)
    paired_macros(M, pt, names)
    cost_macros(M, cost, names)
    spend_macros(M)
    pilot = pilot_macros(M)
    rq5_macros(M, eff, diffs, tests, names)
    gpc_info = guidance_class_macros(M, gpc, names)
    qtype_macros(M, qt, names)
    subset_macros(M, ss)
    error_macros(M, ec)
    assistance_macros(M, asum, agrid, names)
    router_macros(M, names)

    cl = claims(main, pt, gpc_info, diffs, asum, qt, ss, cost, pilot)
    # verbose-artifact claim needs the error table
    if ec is not None:
        e = ec[(ec.category == "verbose_correct_metric_artifact") & (ec.condition == "C1_plain")].set_index("model")
        ok = all(e.loc["claude-haiku-5-5", "n_cases"] < e.loc[x, "n_cases"] for x in CLAUDE[1:])
        cl = [Claim(c.cid, c.text, ok) if c.cid == "rq1_verbose_more_large" else c for c in cl]
    else:
        cl = [Claim(c.cid, c.text, None) if c.cid == "rq1_verbose_more_large" else c for c in cl]
    low = None if eff is None else eff[eff.effort == "low"]
    ok5 = None if low is None or low.empty else bool(low["mean_thinking_tokens"].iloc[0] < 1)
    cl = [Claim(c.cid, c.text, ok5) if c.cid == "rq5_low_no_thinking" else c for c in cl]
    ns = None if tests is None or tests.empty else not tests["reject_holm_0.05"].astype(str).str.lower().eq("true").any()
    cl = [Claim(c.cid, c.text, ns) if c.cid == "rq5_tests_ns" else c for c in cl]
    if ec is not None:
        e3 = ec[(ec.category == "verbose_correct_metric_artifact") & (ec.model == "claude-opus-5-5")].set_index("condition")
        cl.append(Claim("rq2_opus_verbose_up", "Opus: more verbose-correct answers under C3 than under C1",
                        bool(e3.loc["C3_guide", "n_cases"] > e3.loc["C1_plain", "n_cases"])))
    n_fail = sum(c.ok is False for c in cl)
    M.num("NClaimsFailed", n_fail, "int")
    M.num("NClaimsChecked", sum(c.ok is not None for c in cl), "int")
    if n_fail or M.missing:
        M.add("ClaimWarning", r"\noindent\fcolorbox{red}{white}{\parbox{0.95\columnwidth}{\textcolor{red}{\textbf{"
              rf"Automated checks: {n_fail} qualitative claim(s) no longer hold and {len(M.missing)} documented "
              r"fact(s) could not be parsed. See paper/generated/claims.txt before submitting.}}}}\par\medskip",
              f"{n_fail} claims failed, {len(M.missing)} missing")
    else:
        M.add("ClaimWarning", "", "")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "numbers.tex").write_text(M.render(), encoding="utf-8", newline="\n")
    (OUT / "tab_main.tex").write_text(tab_main(main, cost, names), encoding="utf-8", newline="\n")
    (OUT / "tab_paired.tex").write_text(tab_paired(pt, names), encoding="utf-8", newline="\n")
    (OUT / "tab_rq5.tex").write_text(tab_rq5(eff, diffs), encoding="utf-8", newline="\n")
    (OUT / "tab_guidance.tex").write_text(tab_guidance(gpc_info, names), encoding="utf-8", newline="\n")
    (OUT / "tab_cost.tex").write_text(tab_cost(cost, names), encoding="utf-8", newline="\n")

    cl_map = {c.cid: c.ok for c in cl}
    readme = readme_snippet(M, names, cl_map)
    cheat = cheatsheet_snippet(M, names)
    (OUT / "readme_tldr.md").write_text(readme, encoding="utf-8", newline="\n")
    (OUT / "cheatsheet.md").write_text(cheat, encoding="utf-8", newline="\n")
    report = ["# Claim checks (scripts/paper_numbers.py)", ""]
    for c in cl:
        status = {True: "OK     ", False: "FAILED ", None: "UNKNOWN"}[c.ok]
        report.append(f"{status} {c.cid}: {c.text}")
    report += ["", f"pending macros: {len(M.pending)} (data not yet available: C4 router, LFM2.5-VL-1.6B)",
               f"missing documented facts: {len(M.missing)} {M.missing}"]
    (OUT / "claims.txt").write_text("\n".join(report) + "\n", encoding="utf-8", newline="\n")

    if not no_inject:
        for path, tag, body in ((REPO / "README.md", "tldr", readme), (REPO / "LEARNING.md", "cheatsheet", cheat)):
            if not inject(path, tag, body):
                print(f"note: no '<!-- BEGIN AUTO: {tag} -->' markers in {path.name}; snippet not injected")
    return M, cl


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="exit 1 if a claim check fails or a fact is missing")
    ap.add_argument("--no-inject", action="store_true", help="do not update README.md / LEARNING.md")
    args = ap.parse_args(list(argv) if argv is not None else None)
    M, cl = build(no_inject=args.no_inject)
    n_fail = sum(c.ok is False for c in cl)
    print(f"wrote {OUT.relative_to(REPO).as_posix()}/: numbers.tex ({len(M.tex)} macros, {len(M.pending)} pending, "
          f"{len(M.missing)} missing), tab_main/tab_paired/tab_rq5/tab_guidance/tab_cost.tex, readme_tldr.md, "
          f"cheatsheet.md, claims.txt")
    for c in cl:
        if c.ok is not True:
            print(f"  claim {'FAILED' if c.ok is False else 'UNKNOWN'}: {c.cid}: {c.text}")
    print(f"claim checks: {sum(c.ok is True for c in cl)} ok, {n_fail} failed, {sum(c.ok is None for c in cl)} unknown")
    if args.check and (n_fail or M.missing):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
