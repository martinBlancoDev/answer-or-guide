"""Pilot report: one metrics row per model x condition, plus raw-output samples for prompt review.

Usage:
    uv run python scripts/pilot_report.py [--split pilot] [--prompt-version v0] [--effort low]
                                          [--samples 10] [--out results/pilot_v0_summary.csv]

- The aggregate table (no item content) is printed and written to --out (safe to commit).
- Raw-output samples are written ONLY to results/raw/ (git-ignored): model outputs and
  questions may transcribe private text from blind users' photos.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run as a plain script from anywhere

from src.cache import ResponseCache as Cache  # noqa: E402
from src.data import load_joined, load_split  # noqa: E402
from src.metrics import cost_latency_summary, make_items, score_items, summarize  # noqa: E402

MODELS = ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5", "claude-fable-5-2", "lfm2.5-vl-1.6b"]
CONDITIONS = ["C1_plain", "C2_abstain", "C3_guide"]


def select(records: dict, model: str, prompt_version: str, effort: str) -> list[dict]:
    out = []
    for r in records.values():
        if r.get("prompt_version") != prompt_version:
            continue
        if model.startswith("claude-") and r.get("effort") != effort:
            continue
        out.append(r)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="pilot")
    ap.add_argument("--prompt-version", default="v0")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--samples", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ids = load_split(args.split)
    gold = load_joined("val")
    gold = gold[gold["question_id"].isin(set(ids))].reset_index(drop=True)
    cache = Cache()

    rows, per_cond = [], {c: {} for c in CONDITIONS}
    for model in MODELS:
        for cond in CONDITIONS:
            recs = select(cache.successes(model, cond), model, args.prompt_version, args.effort)
            if not recs:
                continue
            items = make_items(gold, recs, cond, missing="skip")
            df = score_items(items)
            s = summarize(df, items)
            cl = cost_latency_summary(recs)
            rows.append({
                "model": model,
                "condition": cond,
                "n": s["n_items"],
                "n_ans": s["n_answerable"],
                "n_unans": s["n_unanswerable"],
                "acc_answerable": s["answerable_accuracy"],
                "acc_lenient": s["lenient_accuracy_answerable"],  # secondary (src/metrics.py docstring)
                "abst_f1": s["abstention_f1"],
                "abst_rate": s["abstention_rate"],
                "halluc_rate": s["hallucination_rate"],
                "parse_ok": 1.0 - s["parse_failure_rate"],
                "repaired": s["repair_rate"],
                "refusals": s["n_refusals"],
                "truncated": s["truncation_rate"],
                "guid_microF1": s["guidance_micro_f1"],
                "cost_usd": cl["total_cost_usd"],
                "usd_per_item": cl["mean_cost_usd"],
                "lat_s_mean": cl["mean_latency_ms"] / 1000.0,
                "lat_s_p90": cl["p90_latency_ms"] / 1000.0,
                "out_tok": cl["mean_output_tokens"],
                "think_tok": cl["mean_thinking_tokens"],
            })
            by_qid = {r["question_id"]: r for r in recs}
            scored = df.set_index("question_id")
            for qid, r in by_qid.items():
                if qid in scored.index:
                    per_cond[cond].setdefault(qid, {})[model] = (r.get("text"), scored.loc[qid])

    if not rows:
        print("No cached records for this split / prompt version / effort.")
        return
    table = pd.DataFrame(rows)
    with pd.option_context("display.width", 250, "display.max_columns", 50, "display.float_format", "{:.3f}".format):
        print(table.to_string(index=False))
    print(f"\nTOTAL cost of these records: ${table['cost_usd'].sum():.4f}")
    out = Path(args.out or f"results/{args.split}_{args.prompt_version}_summary.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False, float_format="%.4f")
    print(f"Aggregate table written to {out}")

    gold_by_qid = gold.set_index("question_id")
    rng = random.Random(args.seed)
    raw_path = Path("results/raw") / f"{args.split}_{args.prompt_version}_samples.md"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    with open(raw_path, "w", encoding="utf-8") as f:
        f.write(f"# Raw pilot samples ({args.split}, prompts {args.prompt_version}) — PRIVATE, do not commit\n\n")
        for cond in CONDITIONS:
            qids = sorted(per_cond[cond])
            if not qids:
                continue
            f.write(f"## {cond}\n\n")
            for qid in rng.sample(qids, min(args.samples, len(qids))):
                g = gold_by_qid.loc[qid]
                answers = list(g["answers"])
                top = max(set(answers), key=answers.count)
                f.write(f"### {qid} — answerable={bool(g['answerable'])} — gold flaws={list(g['flaws_present'] or [])}\n")
                f.write(f"- question: {g['question']}\n- most common human answer: {top}\n")
                for model, (text, sc) in per_cond[cond][qid].items():
                    flat = " ".join(str(text).split())
                    f.write(f"- **{model}** [abstain={bool(sc['abstained'])}, acc={sc['vqa_acc']:.1f}, "
                            f"lenient={bool(sc['lenient_correct'])}, "
                            f"parse_ok={bool(sc['parse_ok'])}]: `{flat[:300]}`\n")
                f.write("\n")
    print(f"Raw samples (private, git-ignored) written to {raw_path}")


if __name__ == "__main__":
    main()
