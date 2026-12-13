"""Tests for the results pipeline (analysis/): fast, synthetic data only (no real cache, no images)."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from analysis import errors, pipeline, report
from analysis.bootstrap import counts_matrix, item_arrays, metrics_with_ci, paired_diff
from src.cache import ResponseCache, make_record
from src.metrics import (
    abstention_prf,
    answerable_accuracy,
    guidance_scores,
    score_items,
    summarize,
)
from src.stats import bootstrap_ci, paired_bootstrap_diff

HAIKU, SONNET, OPUS, LFM = "claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5", "lfm2.5-vl-1.6b"
MODEL_CFG = {"models": {HAIKU: {"provider": "anthropic"}, SONNET: {"provider": "anthropic"},
                        OPUS: {"provider": "anthropic"}, LFM: {"provider": "local", "effort": None}}}
N_ITEMS = 40


# ---------------------------------------------------------------------------------------------
# Synthetic gold + cache
# ---------------------------------------------------------------------------------------------
def make_gold(n: int = N_ITEMS) -> pd.DataFrame:
    rows = []
    for i in range(n):
        answerable = i % 2 == 0
        if answerable:
            answers = ["red"] * 6 + ["blue"] * 4 if i % 10 else ["unanswerable"] * 5 + ["red"] * 5  # i%10==0: borderline
        else:
            answers = ["unanswerable"] * 8 + ["red"] * 2
        flaws = [["BLR"], ["FRM"], ["BLR", "FRM"], [], ["DRK"]][i % 5]
        rows.append({"question_id": f"VizWiz_val_{i:08d}",
                     "question": "What does the label say?" if i % 3 == 0 else "What color is this?",
                     "answers": answers, "answerable": answerable, "flaws_present": flaws})
    return pd.DataFrame(rows)


def c1_text(i: int, skill: int) -> str:
    if i % 2 == 0:  # answerable
        return "red" if (i + skill) % 3 else "green"
    return "unanswerable" if (i + skill) % 4 == 0 else "red"


def c23_text(i: int, skill: int, guide: bool) -> str:
    abstain = (i % 2 == 1 and (i + skill) % 3 != 0) or (i % 2 == 0 and (i + skill) % 7 == 0)
    flaws = [["BLR"], ["FRM"], ["BLR"], ["OBS"], ["DRK"]][(i + skill) % 5] if guide else []
    guidance = {"BLR": ["HOLD_STEADY"], "FRM": ["MOVE_BACK"], "OBS": ["REMOVE_OBSTRUCTION"],
                "DRK": ["MORE_LIGHT"]}[flaws[0]] if guide else []
    return json.dumps({"can_answer": not abstain, "answer": None if abstain else ("red" if (i + skill) % 3 else "blue"),
                       "flaws": flaws, "guidance": guidance, "confidence": 0.5})


def fill_cache(root, plan: dict[tuple[str, str], range], effort: str = "low", prompt_version: str = "v1",
               latency: float | None = None) -> ResponseCache:
    """Writes cache JSONL files in the src.cache format (direct write: per-record fsync is slow on Windows)."""
    cache = ResponseCache(root)
    skill = {HAIKU: 0, SONNET: 1, OPUS: 2, LFM: 3}
    for (model, cond), idx in plan.items():
        eff = "none" if model == LFM else effort
        lines = []
        for i in idx:
            text = c1_text(i, skill[model]) if cond == "C1_plain" else c23_text(i, skill[model], cond == "C3_guide")
            lines.append(make_record(model=model, condition=cond, prompt_version=prompt_version, effort=eff,
                                  question_id=f"VizWiz_val_{i:08d}", text=text, input_tokens=100, output_tokens=20,
                                  thinking_tokens=5 if effort == "high" else 0, latency_ms=latency,
                                  cost_usd=0.001 * (1 + skill[model]), source="batch" if latency is None else "sync",
                                  meta={"stop_reason": "refusal" if (cond == "C2_abstain" and i == 5) else "end_turn"}))
        path = cache.path_for(model, cond)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in lines)
    return cache


def no_c4(model, gold, c1_records, prompt_version, effort):
    return None, f"C4 {model}: skipped (test)"


@pytest.fixture()
def gold() -> pd.DataFrame:
    return pipeline.enrich_gold(make_gold())


def cfg_for(tmp_path, **kw) -> pipeline.RunConfig:
    base = {"split": "pilot", "out_dir": tmp_path / "out", "raw_dir": tmp_path / "raw", "exif": False,
            "figures": False, "notebook": False, "n_resamples": 200}
    base.update(kw)
    return pipeline.RunConfig(**base)


# ---------------------------------------------------------------------------------------------
# Bootstrap: identical to src.stats, point estimates identical to src.metrics
# ---------------------------------------------------------------------------------------------
def scored_system(tmp_path, gold, model=HAIKU, cond="C3_guide"):
    cache = fill_cache(tmp_path / "cache", {(model, cond): range(N_ITEMS)})
    systems, _, _ = pipeline.load_systems(cfg_for(tmp_path), gold, cache, MODEL_CFG, c4_loader=None)
    return systems[f"{model}|{cond}"]


def test_vectorised_ci_equals_src_stats_bootstrap(tmp_path, gold):
    s = scored_system(tmp_path, gold)
    df = s.scored().reset_index(drop=True)
    a = item_arrays(df)
    ours = metrics_with_ci(a, ["answerable_accuracy", "abstention_f1"], n_resamples=300, seed=42)
    ref_acc = bootstrap_ci(df, answerable_accuracy, n_resamples=300, seed=42)
    ref_f1 = bootstrap_ci(df, lambda d: abstention_prf(d)["f1"], n_resamples=300, seed=42)
    assert (ours["answerable_accuracy"].estimate, ours["answerable_accuracy"].low, ours["answerable_accuracy"].high) \
        == pytest.approx(ref_acc.as_tuple())
    assert (ours["abstention_f1"].estimate, ours["abstention_f1"].low, ours["abstention_f1"].high) \
        == pytest.approx(ref_f1.as_tuple())


def test_counts_matrix_rows_sum_to_n_and_is_cached():
    c = counts_matrix(17, 50, 42)
    assert c.shape == (50, 17) and np.all(c.sum(axis=1) == 17)
    assert counts_matrix(17, 50, 42) is c  # cached, read-only
    with pytest.raises(ValueError):
        c[0, 0] = 1


def test_point_estimates_match_summarize(tmp_path, gold):
    s = scored_system(tmp_path, gold)
    qids = sorted(s.qids)
    row = pipeline.system_row(s, qids, pipeline.Ctx.build(cfg_for(tmp_path), gold))  # cross-checks internally
    ref = summarize(s.scored().reset_index(drop=True), s.items)
    for k in ("answerable_accuracy", "hallucination_rate", "abstention_f1", "guidance_micro_f1",
              "guidance_macro_f1", "assistance", "vizwiz_overall_accuracy", "lenient_accuracy_answerable"):
        assert row[k] == pytest.approx(ref[k], nan_ok=True), k
    g = guidance_scores(s.scored(), "abstained")
    assert row["guidance_n_items"] == g["n_items"]
    assert row["guidance_support_BLR"] == g["per_class"]["BLR"]["support"]
    assert row["guidance_micro_f1_lo"] <= row["guidance_micro_f1"] <= row["guidance_micro_f1_hi"]


def test_guidance_metrics_not_applicable_to_c1(tmp_path, gold):
    s = scored_system(tmp_path, gold, cond="C1_plain")
    row = pipeline.system_row(s, sorted(s.qids), pipeline.Ctx.build(cfg_for(tmp_path), gold))
    assert math.isnan(row["guidance_micro_f1"]) and "guidance_support" not in row


def test_paired_diff_matches_src_stats_paired_bootstrap(tmp_path, gold):
    cache = fill_cache(tmp_path / "cache", {(HAIKU, "C1_plain"): range(N_ITEMS), (HAIKU, "C3_guide"): range(N_ITEMS)})
    systems, _, _ = pipeline.load_systems(cfg_for(tmp_path), gold, cache, MODEL_CFG, c4_loader=None)
    a = systems[f"{HAIKU}|C3_guide"].scored().reset_index(drop=True)
    b = systems[f"{HAIKU}|C1_plain"].scored().reset_index(drop=True)
    ours = paired_diff(item_arrays(a), item_arrays(b), ["hallucination_rate"], n_resamples=300)["hallucination_rate"]
    from src.metrics import hallucination_rate

    ref = paired_bootstrap_diff(a, b, hallucination_rate, n_resamples=300)
    assert ours == pytest.approx((ref.estimate, ref.low, ref.high, ref.p_value))


# ---------------------------------------------------------------------------------------------
# Pairing / intersection logic
# ---------------------------------------------------------------------------------------------
def test_item_sets_are_intersections(tmp_path, gold):
    plan = {(HAIKU, "C1_plain"): range(40), (HAIKU, "C2_abstain"): range(30),
            (HAIKU, "C3_guide"): range(10, 40), (SONNET, "C1_plain"): range(5, 25)}
    cache = fill_cache(tmp_path / "cache", plan)
    systems, cov, _ = pipeline.load_systems(cfg_for(tmp_path), gold, cache, MODEL_CFG, c4_loader=None)
    pm = pipeline.per_model_sets(systems)
    assert len(pm[HAIKU]) == 20 and pm[HAIKU][0] == "VizWiz_val_00000010"   # 10..29
    assert len(pm[SONNET]) == 20
    assert len(pipeline.intersect(systems.values())) == 15                 # 10..24
    status = cov.set_index(["model", "condition"])["status"]
    assert status[(HAIKU, "C1_plain")] == "complete" and status[(HAIKU, "C2_abstain")] == "partial"
    assert status[(SONNET, "C2_abstain")] == "missing" and status[(LFM, "C1_plain")] == "missing"
    main, common = pipeline.main_tables(systems, pipeline.Ctx.build(cfg_for(tmp_path), gold), [])
    assert set(main.loc[main["model"] == HAIKU, "n"]) == {20}
    assert set(common["n"]) == {15}


def test_paired_tests_use_pair_intersection_and_holm(tmp_path, gold):
    plan = {(HAIKU, c): range(40) for c in pipeline.CONDITIONS}
    plan.update({(SONNET, "C1_plain"): range(26), (SONNET, "C3_guide"): range(40)})
    cache = fill_cache(tmp_path / "cache", plan)
    systems, _, _ = pipeline.load_systems(cfg_for(tmp_path), gold, cache, MODEL_CFG, c4_loader=None)
    pt = pipeline.paired_tests(systems, pipeline.Ctx.build(cfg_for(tmp_path), gold), [])
    kinds = set(zip(pt["comparison"], pt["system_a"], pt["system_b"]))
    assert ("model_size", "Haiku 5.5 C1", "Sonnet 5.5 C1") in kinds
    assert ("condition", "Sonnet 5.5 C1", "Sonnet 5.5 C3") in kinds
    assert not any(a == "Haiku 5.5 C2" and b == "Sonnet 5.5 C2" for _, a, b in kinds)   # Sonnet C2 missing
    r = pt[(pt["system_a"] == "Haiku 5.5 C1") & (pt["system_b"] == "Sonnet 5.5 C1")]
    assert set(r.loc[r["outcome"] == "abstain_decision", "n"]) == {26}
    assert set(r.loc[r["outcome"] != "abstain_decision", "n"]) == {13}           # answerable items only
    # Holm: adjusted p = cumulative max of (m - rank) * p over sorted p, capped at 1
    p = pt["p_raw"].to_numpy()
    m = len(p)
    order = np.argsort(p)
    adj_sorted = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[order]))
    adj = np.empty(m)
    adj[order] = adj_sorted
    assert pt["p_holm"].to_numpy() == pytest.approx(adj)
    assert set(pt["family_size"]) == {m}


def test_add_holm_known_values():
    df = pd.DataFrame({"p_raw": [0.01, 0.04, 0.03, 0.2]})
    out = pipeline.add_holm(df)
    assert out["p_holm"].tolist() == pytest.approx([0.04, 0.09, 0.09, 0.2])
    assert out["reject_holm_0.05"].tolist() == [True, False, False, False]
    assert pipeline.add_holm(pd.DataFrame()).empty


# ---------------------------------------------------------------------------------------------
# Gold helpers, co-occurrence matrix, error cases, markdown
# ---------------------------------------------------------------------------------------------
def test_borderline_flags():
    assert pipeline.borderline_flags(["unanswerable"] * 4 + ["red"] * 4 + ["blue"] * 2) == (True, False)
    assert pipeline.borderline_flags(["unanswerable"] * 5 + ["red"] * 3 + ["blue"] * 2) == (True, True)
    assert pipeline.borderline_flags(["unanswerable"] * 3 + ["red"] * 5 + ["blue"] * 2) == (False, False)
    g = pipeline.enrich_gold(make_gold())
    # only answerable items can be borderline; i % 10 == 0 are constructed borderline
    assert g["borderline"].sum() == 4 and not g.loc[~g["answerable"], "borderline"].any()
    assert set(g["qtype_group"]) == {"reading_text", "other"}


def test_cooccurrence_matrix_construction():
    m = pipeline.cooccurrence_matrix(
        [{"BLR"}, {"DRK"}, set(), set(), {"BLR"}],
        [{"BLR", "FRM"}, set(), {"OBS"}, set(), None])  # last item: gold unknown -> skipped
    assert m.loc["BLR", "BLR"] == 1 and m.loc["FRM", "BLR"] == 1
    assert m.loc["none", "DRK"] == 1 and m.loc["OBS", "none"] == 1 and m.loc["none", "none"] == 1
    assert int(m.to_numpy().sum()) == 5


def test_select_cases_deterministic_unique_and_redistributed():
    pop = pd.DataFrame([{"category": c, "model": mdl, "condition": "C3_guide", "question_id": f"q{c[:3]}{mdl[7:10]}{i}"}
                        for c in ("hallucination_reading_text", "wrong_guidance", "over_abstention")
                        for mdl in (HAIKU, SONNET) for i in range(6)]
                       + [{"category": "wrong_guidance", "model": HAIKU, "condition": "C3_guide",
                           "question_id": "qhalhai0"}])  # same qid in two categories: selected at most once
    a = errors.select_cases(pop, 20, 42)
    b = errors.select_cases(pop, 20, 42)
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 20 and a["question_id"].is_unique
    counts = a["category"].value_counts()
    # quotas 4/4/4 for these categories; the 8 unused slots of empty categories are redistributed in priority order
    assert counts["hallucination_reading_text"] >= 4 and counts["wrong_guidance"] >= 4 and counts["over_abstention"] >= 4
    assert len(errors.select_cases(pop.iloc[:0], 20, 42)) == 0
    assert set(a.loc[a["category"] == "hallucination_reading_text", "model"]) == {HAIKU, SONNET}
    assert a["case_id"].iloc[0] == "E01"


def test_md_table_formats_ci_and_p_values():
    df = pd.DataFrame({"model": ["x"], "acc": [0.5], "acc_lo": [0.4], "acc_hi": [0.61], "p_raw": [0.00001],
                       "n": [12]})
    md = report.md_table(df)
    assert "0.500 [0.400, 0.610]" in md and "1.0e-05" in md and "acc_lo" not in md and "| 12 |" in md


# ---------------------------------------------------------------------------------------------
# End to end on synthetic data: graceful skipping of missing models / C4 / RQ5
# ---------------------------------------------------------------------------------------------
def test_run_end_to_end_skips_missing_parts(tmp_path, gold):
    plan = {(HAIKU, c): range(N_ITEMS) for c in pipeline.CONDITIONS}
    plan[(SONNET, "C1_plain")] = range(30)  # partial; Sonnet C2/C3, Opus and LFM missing
    cache = fill_cache(tmp_path / "cache", plan)
    cfg = cfg_for(tmp_path, figures=True)
    res = pipeline.run(cfg, cache=cache, gold=gold, model_cfg=MODEL_CFG, c4_loader=no_c4, log=lambda s: None)
    out = tmp_path / "out"
    for name in ("main_table", "paired_tests", "refusal_policy", "question_type", "sensitivity_subsets",
                 "guidance_per_class", "cost_latency", "coverage", "error_categories"):
        assert (out / "tables" / f"{name}.csv").exists(), name
    assert (out / "figures" / "tradeoff.png").exists() and (out / "figures" / "tradeoff.pdf").exists()
    assert not (out / "tables" / "rq5_effort.csv").exists()
    notes = " ".join(res.notes)
    assert "RQ5" in notes and "LFM2.5-VL-1.6B" in notes and "C4" in notes and "EXIF" in notes
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "PILOT (n=40) — not results" in summary and "PARTIAL" in summary and "Sonnet 5.5 C1 (30/40)" in summary
    assert summary.count("\n- **") == 5
    pub = pd.read_csv(out / "tables" / "error_categories.csv")
    assert list(pub.columns)[-1] == "privacy_checked" and not pub["privacy_checked"].any()
    assert (tmp_path / "raw" / "error_cases.md").exists()
    # refusal policy appendix has both policies; the synthetic refusal changes nothing but is counted
    rp = res.tables["refusal_policy"]
    assert set(rp["refusal_policy"]) == {"abstain", "wrong_answer"}
    assert rp.loc[(rp["condition"] == "C2_abstain"), "n_refusals"].max() == 1
    info = json.loads((out / "tables" / "run_info.json").read_text(encoding="utf-8"))
    assert info["incomplete_cells"]["partial"] == ["Sonnet 5.5 C1 (30/40)"]


def test_run_with_no_records_does_not_crash(tmp_path, gold):
    res = pipeline.run(cfg_for(tmp_path), cache=ResponseCache(tmp_path / "empty"), gold=gold, model_cfg=MODEL_CFG,
                       c4_loader=no_c4, log=lambda s: None)
    assert "nothing to analyse" in " ".join(res.notes)
    assert "No system has records" in (tmp_path / "out" / "summary.md").read_text(encoding="utf-8")


def test_privacy_flags_survive_reruns(tmp_path, gold):
    plan = {(HAIKU, c): range(N_ITEMS) for c in pipeline.CONDITIONS}
    cache = fill_cache(tmp_path / "cache", plan)
    kw = {"cache": cache, "gold": gold, "model_cfg": MODEL_CFG, "c4_loader": no_c4, "log": lambda s: None}
    pipeline.run(cfg_for(tmp_path), **kw)
    p = tmp_path / "out" / "tables" / "error_categories.csv"
    pub = pd.read_csv(p)
    pub.loc[0, "privacy_checked"] = True
    pub.to_csv(p, index=False)
    pipeline.run(cfg_for(tmp_path), **kw)
    again = pd.read_csv(p)
    assert bool(again.loc[again["question_id"] == pub.loc[0, "question_id"], "privacy_checked"].iloc[0])
    assert int(again["privacy_checked"].sum()) == 1


def test_default_c4_loader_skips_without_tau():
    ok, note = pipeline.load_c4_system("no-such-model", make_gold(), [], "v1", "low")
    assert ok is None and "skipped" in note


def test_injected_c4_system_joins_tables_and_tests(tmp_path, gold):
    from src.router import RouteDecision, make_router_items

    def c4_loader(model, g, c1_records, prompt_version, effort):
        decisions = [RouteDecision(q, 0.9 if not a else 0.1, routed=not a,
                                   flaws=("BLR",) if not a else (), guidance=("HOLD_STEADY",) if not a else ())
                     for q, a in zip(g["question_id"], g["answerable"])]
        items = make_router_items(g, c1_records, decisions, prompt_version=prompt_version, effort=effort)
        return pipeline.System(model, pipeline.C4, effort, items, [r for r in c1_records]), "C4 test"

    cache = fill_cache(tmp_path / "cache", {(HAIKU, c): range(N_ITEMS) for c in pipeline.CONDITIONS})
    res = pipeline.run(cfg_for(tmp_path), cache=cache, gold=gold, model_cfg=MODEL_CFG, c4_loader=c4_loader,
                       log=lambda s: None)
    main = res.tables["main_table"]
    c4 = main[main["condition"] == pipeline.C4].iloc[0]
    assert c4["hallucination_rate"] == 0.0 and c4["n"] == N_ITEMS   # every unanswerable item routed
    assert not math.isnan(c4["guidance_micro_f1"])
    pt = res.tables["paired_tests"]
    assert (pt["comparison"] == "router").sum() == 4                    # (C4 vs C1, C4 vs C3) x 2 outcomes


def test_score_items_frame_has_no_exclusions_by_default(tmp_path, gold):
    s = scored_system(tmp_path, gold)
    assert not score_items(s.items)["excluded"].any()
