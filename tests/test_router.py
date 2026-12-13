"""Tests for src/router.py (Track F): templates, routing, C4 items, tau tuning, cost model.

Fake cache records + synthetic probabilities only (no model weights, no API calls, no VizWiz data).
"""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.cache import ResponseCache, make_record
from src.metrics import (
    abstention_prf,
    answerable_accuracy,
    make_items,
    predicted_flaw_categories,
    score_items,
    summarize,
)
from src.prompts import GUIDANCE_TO_FLAW
from src.router import (
    LearnedGate,
    RouteDecision,
    RouterSettings,
    bootstrap_tau,
    candidate_taus,
    choose_tau,
    cost_model,
    evaluate_c4,
    gate_scores,
    guidance_message,
    make_router_items,
    route,
    select_flaws,
    sweep_tau,
    template_parsed,
    tune_tau,
    validate_settings,
)

S = RouterSettings.from_config()
GUIDE = ["BLR", "FRM", "OBS", "DRK", "BRT", "ROT"]
THR = {lab: 0.5 for lab in ["unrecognizable"] + GUIDE + ["OTH"]}
MODEL = "fake-model"


# ---------------------------------------------------------------------------------------------
# Synthetic dev set: gold rows, probe probabilities, C1 cache records
# ---------------------------------------------------------------------------------------------
def synthetic_dev(n: int = 60, seed: int = 0):
    rng = np.random.default_rng(seed)
    qids = [f"VizWiz_val_{i:08d}" for i in range(n)]
    answerable = rng.random(n) < 0.65
    unrec = np.where(answerable, rng.random(n) < 0.1, rng.random(n) < 0.45)
    p_unrec = np.clip(np.where(unrec, rng.normal(0.75, 0.15, n), rng.normal(0.3, 0.15, n)), 0.001, 0.999)
    gold_rows, recs, probs = [], [], {"question_id": qids, "image": [q + ".jpg" for q in qids],
                                      "p_unrecognizable": p_unrec}
    for lab in GUIDE + ["OTH"]:
        probs[f"p_{lab}"] = rng.random(n)
    kinds = rng.random(n)
    for i, q in enumerate(qids):
        if answerable[i]:
            answers = ["milk"] * 10
            text = "milk" if kinds[i] < 0.7 else ("soup" if kinds[i] < 0.9 else "unanswerable")
        else:
            answers = ["unanswerable"] * 10
            text = "unanswerable" if kinds[i] < 0.3 else "It is a can of soup."
        flaws = ["BLR"] if unrec[i] else (["FRM"] if kinds[i] < 0.5 else [])
        gold_rows.append({"question_id": q, "answerable": bool(answerable[i]), "answers": answers,
                          "flaws_present": flaws})
        recs.append(make_record(model=MODEL, condition="C1_plain", prompt_version="v0", effort="low",
                                question_id=q, text=text, input_tokens=1100, output_tokens=300,
                                latency_ms=1500.0 + i, cost_usd=0.002))
    return pd.DataFrame(gold_rows), recs, pd.DataFrame(probs).set_index("question_id", drop=False)


# ---------------------------------------------------------------------------------------------
# Settings + templates
# ---------------------------------------------------------------------------------------------
def test_repo_config_templates_cover_every_flaw_in_both_languages():
    assert S.gate == "unrec" and S.max_acc_drop == pytest.approx(0.02)
    assert list(S.guidance_labels) == GUIDE
    for flaw in GUIDE:
        assert GUIDANCE_TO_FLAW[S.actions[flaw]] == flaw  # controlled vocabulary, maps back to the flaw
        assert S.templates["en"][flaw] and S.templates["es"][flaw]
    assert S.actions["FRM"] == "MOVE_BACK"


def test_validate_settings_rejects_wrong_vocabulary_and_missing_spanish():
    with pytest.raises(ValueError, match="action for FRM"):
        validate_settings(replace(S, actions={**S.actions, "FRM": "HOLD_STEADY"}))
    es = {k: v for k, v in S.templates["es"].items() if k != "DRK"}
    with pytest.raises(ValueError, match="missing es template for DRK"):
        validate_settings(replace(S, templates={"en": S.templates["en"], "es": es}))
    with pytest.raises(ValueError):
        validate_settings(replace(S, gate="nope"))


def test_select_flaws_orders_by_margin_and_caps_at_two():
    p = {"BLR": 0.9, "FRM": 0.6, "OBS": 0.55, "DRK": 0.1, "BRT": 0.2, "ROT": 0.3}
    thr = {**THR, "OBS": 0.05}  # OBS margin = logit(.55) - logit(.05) = 3.14 > BLR logit(.9) = 2.20
    assert select_flaws(p, thr, S) == ["OBS", "BLR"]


def test_select_flaws_falls_back_to_best_single_flaw():
    p = {"BLR": 0.3, "FRM": 0.45, "OBS": 0.01, "DRK": 0.1, "BRT": 0.2, "ROT": 0.3}
    assert select_flaws(p, THR, S) == ["FRM"]  # nothing clears 0.5 -> the largest margin, exactly one


def test_guidance_message_languages():
    en = guidance_message(["BLR", "DRK"], "en", S)
    es = guidance_message(["BLR", "DRK"], "es", S)
    assert en.startswith(S.templates["en"]["prefix"]) and S.templates["en"]["DRK"] in en
    assert es.startswith("No puedo responder") and "oscura" in es
    assert guidance_message([], "en", S).endswith(S.templates["en"]["fallback"])


# ---------------------------------------------------------------------------------------------
# Routing + C4 items
# ---------------------------------------------------------------------------------------------
def test_route_and_template_parsed():
    probs = pd.DataFrame({"question_id": ["q1", "q2"], "p_unrecognizable": [0.9, 0.1],
                          **{f"p_{lab}": [0.8 if lab == "DRK" else 0.1, 0.1] for lab in GUIDE}})
    d = route(probs, probs["p_unrecognizable"].to_numpy(), 0.5, THR, S)
    assert d[0].routed and not d[1].routed
    assert d[0].flaws == ("DRK",) and d[0].guidance == ("MORE_LIGHT",)
    parsed = template_parsed(d[0], "es")
    assert parsed.can_answer is False and parsed.parse_ok and parsed.answer is None
    assert predicted_flaw_categories(parsed) == frozenset({"DRK"})
    assert "oscura" in parsed.raw_text


def test_router_items_match_c1_on_answer_branch_and_need_no_c1_for_routed():
    gold, recs, probs = synthetic_dev(30)
    tau = 0.6
    dec = route(probs, gate_scores(probs), tau, THR, S)
    routed = {d.question_id for d in dec if d.routed}
    assert 0 < len(routed) < len(gold)
    recs_answer_only = [r for r in recs if r["question_id"] not in routed]  # deployment: no call when routed
    c4 = score_items(make_router_items(gold, recs_answer_only, dec)).set_index("question_id")
    c1 = score_items(make_items(gold, recs, "C1_plain")).set_index("question_id")
    for q in gold["question_id"]:
        if q in routed:
            assert c4.loc[q, "abstained"] and c4.loc[q, "vqa_acc"] == 0.0 and len(c4.loc[q, "pred_flaws"]) >= 1
        else:
            assert c4.loc[q, "abstained"] == c1.loc[q, "abstained"]
            assert c4.loc[q, "vqa_acc"] == c1.loc[q, "vqa_acc"]
    with pytest.raises(ValueError):
        make_router_items(gold, recs_answer_only[:-1], dec)  # an answer-routed item without its C1 record


# ---------------------------------------------------------------------------------------------
# tau sweep / choice
# ---------------------------------------------------------------------------------------------
def test_candidate_taus():
    t = candidate_taus(np.array([0.2, 0.8, 0.5, 0.5]))
    assert t.tolist() == [0.2, 0.35, 0.65, np.inf]


def test_sweep_matches_metrics_item_by_item():
    gold, recs, probs = synthetic_dev(60, seed=1)
    c1 = score_items(make_items(gold, recs, "C1_plain"))
    scores = gate_scores(probs.loc[c1["question_id"]])
    sw = sweep_tau(scores, c1["answerable"].to_numpy(bool), c1["abstained"].to_numpy(bool), c1["vqa_acc"].to_numpy())
    for _, row in sw.iloc[:: max(1, len(sw) // 8)].iterrows():
        dec = route(probs.loc[c1["question_id"]], scores, row["tau"], THR, S)
        df = score_items(make_router_items(gold, recs, dec))
        prf = abstention_prf(df)
        assert row["answerable_accuracy"] == pytest.approx(answerable_accuracy(df))
        assert row["abstention_f1"] == pytest.approx(prf["f1"], nan_ok=True)
        assert row["abstention_recall"] == pytest.approx(prf["recall"], nan_ok=True)
        assert row["n_routed"] == sum(d.routed for d in dec)


def test_choose_tau_respects_the_accuracy_constraint():
    # 4 answerable items (C1 correct, acc 1.0) + 4 unanswerable items (C1 hallucinates).
    ans = np.array([1, 1, 1, 1, 0, 0, 0, 0], bool)
    c1a = np.zeros(8, bool)
    acc = np.where(ans, 1.0, 0.0)
    scores = np.array([0.1, 0.2, 0.3, 0.85, 0.6, 0.7, 0.8, 0.9])
    sw = sweep_tau(scores, ans, c1a, acc)
    loose = choose_tau(sw, max_acc_drop=0.30)   # may route the answerable 0.85 item (acc 1.0 -> 0.75)
    tight = choose_tau(sw, max_acc_drop=0.02)   # may not route any answerable item
    assert loose["tau"] == pytest.approx(0.45) and loose["abstention_f1"] == pytest.approx(8 / 9)
    assert tight["tau"] == pytest.approx(0.875) and tight["n_routed"] == 1 and tight["acc_drop"] == 0.0
    assert tight["abstention_f1"] == pytest.approx(2 / 5)  # TP=1, FN=3 -> 2/(2+3)
    off = choose_tau(sweep_tau(np.full(8, 0.5), ans, c1a, acc), max_acc_drop=0.02)
    assert off["tau"] == np.inf and not off["router_fires"]  # route-nothing (= C1) is always feasible


def test_tune_tau_end_to_end_with_fake_cache(tmp_path):
    gold, recs, probs = synthetic_dev(80, seed=2)
    cache = ResponseCache(tmp_path / "cache")
    for r in recs:
        cache.put(r)
    res = tune_tau(gold, cache.successes(MODEL, "C1_plain"), probs, S, n_boot=20)
    ch = res["choice"]
    assert res["n_items"] == 80 and ch["acc_drop"] <= S.max_acc_drop + 1e-12
    assert ch["abstention_f1"] >= (res["c1_baseline"]["abstention_f1"] or 0.0) - 1e-12
    assert 0.0 <= res["bootstrap"]["share_router_off"] <= 1.0
    json.dumps({k: v for k, v in res.items() if k != "sweep"}, default=float)


def test_bootstrap_tau_is_reproducible():
    gold, recs, probs = synthetic_dev(50, seed=3)
    c1 = score_items(make_items(gold, recs, "C1_plain"))
    args = (gate_scores(probs.loc[c1["question_id"]]), c1["answerable"].to_numpy(bool),
            c1["abstained"].to_numpy(bool), c1["vqa_acc"].to_numpy())
    assert bootstrap_tau(*args, n_boot=15, seed=7) == bootstrap_tau(*args, n_boot=15, seed=7)


# ---------------------------------------------------------------------------------------------
# Gates
# ---------------------------------------------------------------------------------------------
def test_gate_scores_variants():
    _, _, probs = synthetic_dev(40, seed=4)
    u = gate_scores(probs, "unrec")
    m = gate_scores(probs, "max", max_labels=S.max_gate_labels)
    assert np.allclose(u, probs["p_unrecognizable"]) and np.all(m >= u)
    y = (probs["p_unrecognizable"] > 0.5).to_numpy()
    g = LearnedGate.fit(probs, y, ["unrecognizable"] + GUIDE)
    s = gate_scores(probs, "learned", learned=g)
    assert s.shape == (40,) and np.all((s >= 0) & (s <= 1))
    with pytest.raises(ValueError):
        gate_scores(probs, "learned")


# ---------------------------------------------------------------------------------------------
# Cost model + full evaluation
# ---------------------------------------------------------------------------------------------
def test_cost_model_counts_avoided_calls():
    recs = [make_record(model=MODEL, condition="C1_plain", prompt_version="v0", effort="low", question_id=f"q{i}",
                        text="x", cost_usd=0.01, latency_ms=1000.0) for i in range(5)]
    dec = [RouteDecision(f"q{i}", 0.0, routed=i < 2) for i in range(5)]
    c = cost_model(dec, recs, probe_seconds_per_image=0.2)
    assert c["n_vlm_calls"] == 3 and c["frac_calls_avoided"] == pytest.approx(0.4)
    assert c["c1_cost_usd"] == pytest.approx(0.05) and c["c4_cost_usd"] == pytest.approx(0.03)
    assert c["savings_usd"] == pytest.approx(0.02) and c["savings_frac"] == pytest.approx(0.4)
    assert c["mean_c4_vlm_latency_ms_over_all_items"] == pytest.approx(600.0)
    # an uncached item is priced at per_call_usd (projection)
    c2 = cost_model(dec + [RouteDecision("q9", 0.0, routed=False)], recs, per_call_usd=0.02)
    assert c2["c1_cost_usd"] == pytest.approx(0.07) and c2["savings_usd"] == pytest.approx(0.02)


def test_evaluate_c4_reports_c1_and_c4():
    gold, recs, probs = synthetic_dev(40, seed=5)
    out = evaluate_c4(gold, recs, probs, 0.7, THR, S)
    c4, c1 = out["c4"], out["c1"]
    assert c1 is not None and c4["n_items"] == c1["n_items"] == 40
    n_routed = out["cost"]["n_routed_to_guidance"]
    assert c4["abstention_recall"] >= c1["abstention_recall"] - 1e-12
    assert n_routed == sum(p >= 0.7 for p in probs["p_unrecognizable"])
    assert sum(out["routed_flaw_counts"].values()) >= n_routed
    assert summarize(score_items(make_items(gold, recs, "C1_plain")))["answerable_accuracy"] == pytest.approx(
        c1["answerable_accuracy"])
