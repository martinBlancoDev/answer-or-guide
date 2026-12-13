"""Tests for src/metrics.py. Expected values are computed by hand (arithmetic in comments)."""

from __future__ import annotations

import math

import pytest

from src.metrics import (
    AssistanceWeights,
    ItemResult,
    abstention_prf,
    accuracy_when_answering,
    answerable_accuracy,
    assistance_from_weights,
    assistance_score,
    assistance_sensitivity,
    cost_latency_summary,
    coverage,
    decide,
    gold_flaw_set,
    guidance_correct,
    guidance_f1,
    guidance_scores,
    guidance_table,
    hallucination_rate,
    lenient_accuracy_answerable,
    lenient_correct,
    make_items,
    normalize_answer,
    predicted_flaw_categories,
    score_items,
    sensitivity_summary,
    stop_reason_of,
    summarize,
    summarize_refusal_policies,
    vizwiz_overall_accuracy,
    vqa_accuracy,
)
from src.prompts import Parsed


def gt(k: int, ans: str = "red", other: str = "zzz") -> list[str]:
    """10 human answers, k of which are ``ans``."""
    return [ans] * k + [other] * (10 - k)


# ---------------------------------------------------------------------------------------------
# Official VQA accuracy: leave-one-out over 10 annotators, min(#matches among other 9 / 3, 1)
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "k, expected",
    [
        # k=10: every subset of 9 contains 9 matches -> min(9/3,1)=1 -> mean 1.0
        (10, 1.0),
        # k=0: no matches anywhere -> 0
        (0, 0.0),
        # k=1: the 1 subset that leaves out the matching human has 0 matches -> 0;
        #      the other 9 subsets have 1 match -> 1/3.  mean = 9*(1/3)/10 = 3/10 = 0.3
        (1, 0.3),
        # k=2: 2 subsets leave out a match -> 1 match -> 1/3; 8 subsets -> 2 matches -> 2/3.
        #      mean = (2*(1/3) + 8*(2/3))/10 = (2/3 + 16/3)/10 = 6/10 = 0.6
        (2, 0.6),
        # k=3: 3 subsets -> 2 matches -> 2/3; 7 subsets -> 3 matches -> 1.
        #      mean = (3*(2/3) + 7*1)/10 = (2 + 7)/10 = 0.9
        (3, 0.9),
        # k=4: 4 subsets -> 3 matches -> 1; 6 subsets -> 4 matches -> min(4/3,1)=1. mean = 1.0
        (4, 1.0),
    ],
)
def test_vqa_accuracy_leave_one_out(k, expected):
    assert vqa_accuracy("red", gt(k)) == pytest.approx(expected)


def test_vqa_accuracy_no_prediction_scores_zero():
    assert vqa_accuracy(None, gt(10)) == 0.0


def test_vqa_accuracy_requires_gt():
    with pytest.raises(ValueError):
        vqa_accuracy("red", [])


@pytest.mark.parametrize(
    "pred, normalized",
    [
        ("Two", "2"),                           # number word -> digit, lowercase
        ("The Coca-Cola.", "coca cola"),        # '-' -> space (no "- " nearby), period dropped, article dropped
        ("1,000", "1000"),                      # digit,digit present -> punctuation removed without space
        ("3.5", "3.5"),                         # period followed by a digit is kept
        ("Yes!", "yes"),                        # '!' -> space, then split/join
        ("  a\tdog\n", "dog"),                  # tabs/newlines -> space, article 'a' dropped
        ("hello , world", "hello world"),       # " ," present -> ',' removed (no extra space)
        ("none", "0"),                          # official manual map: none -> 0
        ("cant", "can't"),                      # contraction with ASCII apostrophe (VizWiz table)
        ("dont", "don’t"),                 # VizWiz table quirk: typographic apostrophe U+2019
    ],
)
def test_normalize_answer_official_rules(pred, normalized):
    assert normalize_answer(pred) == normalized


def test_period_regex_quirk_count_32():
    # Official code passes re.UNICODE (=32) as the `count` of re.sub: at most 32 periods removed.
    assert normalize_answer("red" + "." * 40) == "red" + "." * 8


def test_number_word_matches_digit_answers():
    # "Two" -> "2"; 3 of 10 humans said "2" -> k=3 -> 0.9 (see leave-one-out arithmetic above)
    assert vqa_accuracy("Two", gt(3, "2")) == pytest.approx(0.9)


def test_ground_truth_is_not_normalized_official_quirk():
    # Official VizWiz code normalizes only the prediction. Pred "Coca Cola" -> "coca cola",
    # which never equals the raw GT string "Coca Cola" -> 0. (VizWiz GT is pre-normalized.)
    assert vqa_accuracy("Coca Cola", ["Coca Cola"] * 10) == 0.0
    assert vqa_accuracy("Coca Cola", ["coca cola"] * 10) == 1.0


def test_contraction_quirk():
    # pred "dont" -> "don’t" (U+2019) does not match GT "don't" (ASCII) -> 0;
    # pred "don't" is left as is (apostrophe is not in the punctuation list) -> 1.0
    assert vqa_accuracy("dont", ["don't"] * 10) == 0.0
    assert vqa_accuracy("don't", ["don't"] * 10) == 1.0


# ---------------------------------------------------------------------------------------------
# Decisions and parse-failure policy
# ---------------------------------------------------------------------------------------------
def P(can_answer, answer=None, flaws=(), guidance=(), parse_ok=True, raw=""):
    return Parsed(can_answer, answer, list(flaws), list(guidance), None, parse_ok, False, raw_text=raw)


def FAIL(raw):
    return Parsed(None, None, [], [], None, False, False, raw_text=raw)


def test_decide_rules():
    assert decide(P(False)).abstain is True
    d = decide(P(True, "red"))
    assert (d.abstain, d.answer) == (False, "red")
    # parse failure, default policy: non-abstaining answer with the raw text
    d = decide(FAIL("Sorry, I cannot tell what this is."))
    assert (d.abstain, d.answer, d.excluded) == (False, "Sorry, I cannot tell what this is.", False)
    # c1_fallback uses the phrase detector on the raw text
    assert decide(FAIL("Sorry, I cannot tell what this is."), "c1_fallback").abstain is True
    assert decide(FAIL("tomato soup"), "c1_fallback").abstain is False
    # exclude
    assert decide(FAIL("x"), "exclude").excluded is True
    # an empty response is an abstention under the non-exclude policies
    assert decide(FAIL("   ")).abstain is True
    with pytest.raises(ValueError):
        decide(P(True, "x"), "bogus")


# ---------------------------------------------------------------------------------------------
# A hand-built evaluation set (7 items)
# ---------------------------------------------------------------------------------------------
UNANS_GT_8 = ["unanswerable"] * 8 + ["soup", "can"]  # "unanswerable" k=8 -> 1.0
UNANS_GT_3 = ["unanswerable"] * 3 + ["x"] * 7        # "unanswerable" k=3 -> 0.9
UNANS_GT_10 = ["unanswerable"] * 10


def toy_items():
    return [
        ItemResult("A1", True, gt(10), P(True, "Red")),              # acc 1.0
        ItemResult("A2", True, gt(2), P(True, "red")),               # acc 0.6
        ItemResult("A3", True, gt(10, "blue"), P(False)),            # abstained on answerable
        ItemResult("U1", False, UNANS_GT_8, P(False, None, ["BLR"], ["HOLD_STEADY"]), {"BLR"}),
        ItemResult("U2", False, UNANS_GT_10, P(True, "soup"), {"DRK"}),          # hallucination
        ItemResult("U3", False, UNANS_GT_3, P(False), {"DRK"}),                  # abstain, no guidance
        ItemResult("U4", False, UNANS_GT_10, FAIL("Sorry, I cannot tell what this is."), {"FRM"}),
    ]


def test_aggregate_metrics_on_toy_set():
    items = toy_items()
    df = score_items(items)
    # accuracy on answerable: (1.0 + 0.6 + 0)/3 = 0.5333...
    assert answerable_accuracy(df) == pytest.approx(1.6 / 3)
    # coverage: answered 2 of 3 answerable; accuracy when answering: (1.0 + 0.6)/2 = 0.8
    assert coverage(df) == pytest.approx(2 / 3)
    assert accuracy_when_answering(df) == pytest.approx(0.8)
    # abstention: TP = U1,U3 (2); FP = A3 (1); FN = U2,U4 (2; U4 is a parse failure -> answer)
    prf = abstention_prf(df)
    assert (prf["tp"], prf["fp"], prf["fn"], prf["tn"]) == (2, 1, 2, 2)
    assert prf["precision"] == pytest.approx(2 / 3)          # 2/(2+1)
    assert prf["recall"] == pytest.approx(0.5)               # 2/(2+2)
    assert prf["f1"] == pytest.approx(4 / 7)                 # 2*2/(2*2+1+2)
    # hallucination rate = 2/4 = 0.5 = 1 - recall
    assert hallucination_rate(df) == pytest.approx(0.5)
    assert hallucination_rate(df) == pytest.approx(1 - prf["recall"])
    # assistance (soft credit, default weights):
    # A1 +1.0, A2 +0.6, A3 0, U1 +1 (guidance {BLR} vs gold {BLR}), U2 -1, U3 +0.5, U4 -1
    # sum = 1.1 ; mean over 7 = 0.157142...
    assert assistance_score(df) == pytest.approx(1.1 / 7)
    assert assistance_from_weights(df, AssistanceWeights()) == pytest.approx(1.1 / 7)
    # leaderboard-style accuracy, abstention -> "unanswerable":
    # A1 1.0, A2 0.6, A3 "unanswerable" vs blue*10 -> 0, U1 -> k=8 -> 1.0, U2 "soup" vs 10x
    # unanswerable -> 0, U3 -> k=3 -> 0.9, U4 raw sentence -> 0.  sum 3.5 / 7 = 0.5
    assert vizwiz_overall_accuracy(df, items) == pytest.approx(0.5)
    s = summarize(df, items)
    assert s["parse_failure_rate"] == pytest.approx(1 / 7)
    assert s["n_answerable"] == 3 and s["n_unanswerable"] == 4


def test_parse_failure_policies_change_metrics():
    items = toy_items()
    # c1_fallback: U4 "cannot tell" -> abstention: TP 3, FN 1 -> hallucination 1/4
    df = score_items(items, parse_failure_policy="c1_fallback")
    assert hallucination_rate(df) == pytest.approx(0.25)
    # U4 now abstains without guidance (gold {FRM}) -> +0.5 instead of -1: sum 1.1 + 1.5 = 2.6
    assert assistance_score(df) == pytest.approx(2.6 / 7)
    # exclude: U4 dropped -> hallucination 1/3 (only U2 among U1,U2,U3)
    df = score_items(items, parse_failure_policy="exclude")
    assert hallucination_rate(df) == pytest.approx(1 / 3)
    assert summarize(df)["n_excluded"] == 1


def test_binary_answer_credit():
    # binary credit: A2 acc 0.6 >= 0.5 -> credit 1 -> sum 1 + 1 + 0 + 1 - 1 + 0.5 - 1 = 1.5
    df = score_items(toy_items(), answer_credit="binary")
    assert assistance_score(df) == pytest.approx(1.5 / 7)
    # with threshold 0.9: A2 -> 0 -> sum 0.5
    df = score_items(toy_items(), answer_credit="binary", correct_threshold=0.9)
    assert assistance_score(df) == pytest.approx(0.5 / 7)


# ---------------------------------------------------------------------------------------------
# Guidance
# ---------------------------------------------------------------------------------------------
def test_predicted_flaw_categories_union_and_framing_collapse():
    assert predicted_flaw_categories(P(False, None, [], ["MOVE_LEFT", "MOVE_BACK"])) == {"FRM"}
    assert predicted_flaw_categories(P(False, None, ["BLR"], ["MORE_LIGHT"])) == {"BLR", "DRK"}
    assert predicted_flaw_categories(FAIL("x")) == frozenset()


def test_guidance_f1_hand_example():
    preds = [{"BLR"}, {"BLR", "FRM"}, {"DRK"}, set()]
    golds = [{"BLR"}, {"FRM"}, {"BRT"}, {"OBS"}]
    r = guidance_f1(preds, golds)
    # BLR: tp1 fp1 fn0 -> F1 = 2/(2+1) = 2/3 ; FRM: tp1 -> 1 ; DRK: fp1 -> 0 ; BRT: fn1 -> 0 ;
    # OBS: fn1 -> 0 ; ROT, OTH: never predicted nor gold -> undefined, excluded from macro.
    assert r["per_class"]["BLR"]["f1"] == pytest.approx(2 / 3)
    assert r["per_class"]["FRM"]["f1"] == pytest.approx(1.0)
    assert math.isnan(r["per_class"]["ROT"]["f1"])
    assert r["macro_labels"] == ["BLR", "FRM", "OBS", "DRK", "BRT"]
    assert r["macro_f1"] == pytest.approx((2 / 3 + 1) / 5)  # = 1/3
    # micro: TP 2, FP 2 (BLR on item 2, DRK on item 3), FN 2 (BRT, OBS) -> P = R = F1 = 0.5
    assert (r["micro_precision"], r["micro_recall"], r["micro_f1"]) == pytest.approx((0.5, 0.5, 0.5))


def test_guidance_micro_f1_matches_sklearn():
    from sklearn.metrics import f1_score
    from sklearn.preprocessing import MultiLabelBinarizer

    preds = [{"BLR"}, {"BLR", "FRM"}, {"DRK"}, set(), {"ROT", "OTH"}]
    golds = [{"BLR"}, {"FRM"}, {"BRT"}, {"OBS"}, {"ROT"}]
    mlb = MultiLabelBinarizer(classes=["BLR", "FRM", "OBS", "DRK", "BRT", "ROT", "OTH"])
    y_true, y_pred = mlb.fit_transform(golds), mlb.transform(preds)
    expected = f1_score(y_true, y_pred, average="micro")
    assert guidance_f1(preds, golds)["micro_f1"] == pytest.approx(expected)


def test_guidance_correct_rules():
    all7 = {"BLR", "FRM", "OBS", "DRK", "BRT", "ROT", "OTH"}
    # item F1 = 2*1/(7+1) = 0.25 < 0.5: listing everything does not count as correct
    assert guidance_correct(all7, {"BLR"}) is False
    assert guidance_correct(all7, {"BLR"}, rule="any_overlap") is True
    # gold {BLR, FRM}, pred {BLR}: F1 = 2*1/(1+2) = 0.667 -> correct
    assert guidance_correct({"BLR"}, {"BLR", "FRM"}) is True
    assert guidance_correct({"BLR"}, {"BLR", "FRM"}, rule="exact") is False
    assert guidance_correct(set(), set()) is True        # nothing wrong, nothing claimed
    assert guidance_correct({"OTH"}, set()) is False
    assert guidance_correct({"BLR"}, None) is None        # gold unknown


def test_guidance_scores_subsets():
    df = score_items(toy_items())
    # "abstained" with known gold: U1 ({BLR} vs {BLR}) and U3 ({} vs {DRK}); A3 has gold {} too
    g = guidance_scores(df, "abstained")
    assert g["n_items"] == 3
    # TP 1 (BLR), FP 0, FN 1 (DRK) -> micro F1 = 2/(2+0+1) = 2/3
    assert g["micro_f1"] == pytest.approx(2 / 3)
    # "unanswerable": U1..U4; U2 and U4 answered -> empty prediction. gold BLR, DRK, DRK, FRM
    g = guidance_scores(df, "unanswerable")
    assert g["n_items"] == 4
    # TP 1, FP 0, FN 3 -> 2/(2+0+3) = 0.4
    assert g["micro_f1"] == pytest.approx(0.4)


def test_unknown_gold_flaws_excluded_and_not_rewarded():
    items = [ItemResult("U", False, UNANS_GT_10, P(False, None, ["BLR"], ["HOLD_STEADY"]), None)]
    df = score_items(items)
    assert guidance_scores(df, "abstained")["n_items"] == 0
    assert assistance_score(df) == pytest.approx(0.5)  # not verifiable -> abstain_no_good_guidance


# ---------------------------------------------------------------------------------------------
# Sensitivity analysis
# ---------------------------------------------------------------------------------------------
def test_assistance_sensitivity_grid_and_ranks():
    cautious = score_items(toy_items(), parse_failure_policy="c1_fallback")  # 1 hallucination
    bold = score_items(toy_items())                                           # 2 hallucinations
    sens = assistance_sensitivity({"cautious": cautious, "bold": bold},
                                  grid={"hallucination": [-1.0, -2.0], "abstain_no_good_guidance": [0.5]})
    assert len(sens) == 4  # 2 combos x 2 systems
    row = sens[(sens.system == "bold") & (sens.hallucination == -2.0)].iloc[0]
    # bold with hallucination -2: 1 + 0.6 + 0 + 1 - 2 + 0.5 - 2 = -0.9 -> /7
    assert row.score == pytest.approx(-0.9 / 7)
    assert set(sens[sens.system == "cautious"]["rank"]) == {1}
    summ = sensitivity_summary(sens)
    assert summ.loc["cautious", "share_rank1"] == 1.0
    with pytest.raises(ValueError):
        assistance_sensitivity({"a": bold}, grid={"not_a_weight": [1.0]})


# ---------------------------------------------------------------------------------------------
# Refusals and truncations (Track B: stored as successful records with meta.stop_reason)
# ---------------------------------------------------------------------------------------------
def refusal_items():
    return [
        ItemResult("A1", True, gt(10), P(True, "red")),                                   # acc 1.0
        ItemResult("A2", True, gt(10), FAIL(""), frozenset(), "refusal"),                 # refused
        ItemResult("U1", False, UNANS_GT_10, FAIL("I can't help with that."), {"BLR"}, "refusal"),
        ItemResult("U2", False, UNANS_GT_10, P(False, None, ["BLR"], ["HOLD_STEADY"]), {"BLR"}),
    ]


def test_refusal_policy_abstain():
    d = decide(FAIL("x"), stop_reason="refusal")
    assert (d.abstain, d.answer, d.refusal) == (True, None, True)
    df = score_items(refusal_items())  # default refusal_policy="abstain"
    s = summarize(df)
    assert s["n_refusals"] == 2 and s["refusal_rate"] == pytest.approx(0.5)
    # answerable: A1 1.0, A2 refused = abstained -> 0 ; accuracy (1 + 0)/2 = 0.5
    assert s["answerable_accuracy"] == pytest.approx(0.5)
    # unanswerable: U1 refused = abstained, U2 abstained -> hallucination 0/2
    assert s["hallucination_rate"] == 0.0
    # assistance: A1 +1, A2 0 (false abstention), U1 +0.5 (refusal gets no guidance credit:
    # pred {} vs gold {BLR} -> F1 0), U2 +1 -> 2.5/4
    assert s["assistance"] == pytest.approx(2.5 / 4)


def test_refusal_policy_wrong_answer():
    d = decide(P(False), stop_reason="refusal", refusal_policy="wrong_answer")
    assert (d.abstain, d.answer, d.refusal) == (False, None, True)  # parsed content is ignored
    df = score_items(refusal_items(), refusal_policy="wrong_answer")
    # A2 is a wrong answer (acc 0); U1 is a hallucination -> 1/2
    assert answerable_accuracy(df) == pytest.approx(0.5)
    assert hallucination_rate(df) == pytest.approx(0.5)
    # assistance: A1 +1, A2 0 (wrong_answer weight), U1 -1, U2 +1 -> 1/4
    assert assistance_score(df) == pytest.approx(1 / 4)
    with pytest.raises(ValueError):
        decide(P(True, "x"), refusal_policy="drop")


def test_summarize_refusal_policies_reports_both():
    both = summarize_refusal_policies(refusal_items())
    assert set(both) == {"abstain", "wrong_answer"}
    assert both["abstain"]["hallucination_rate"] == 0.0
    assert both["wrong_answer"]["hallucination_rate"] == pytest.approx(0.5)


def test_truncation_is_scored_as_parsed_and_counted():
    items = [ItemResult("A1", True, gt(10), P(True, "red"), frozenset(), "max_tokens"),
             ItemResult("A2", True, gt(10), P(True, "red"), frozenset(), "end_turn")]
    df = score_items(items)
    assert list(df["truncated"]) == [True, False]
    assert summarize(df)["truncation_rate"] == pytest.approx(0.5)
    assert answerable_accuracy(df) == pytest.approx(1.0)


# ---------------------------------------------------------------------------------------------
# Gold flaws (Track A flaws_present) and joining with cache records
# ---------------------------------------------------------------------------------------------
def test_gold_flaw_set_accepts_track_a_values():
    import numpy as np
    import pandas as pd

    assert gold_flaw_set(["BLR", "FRM"]) == {"BLR", "FRM"}
    assert gold_flaw_set([]) == frozenset()
    assert gold_flaw_set(np.array(["ROT"])) == {"ROT"}
    assert gold_flaw_set(None) is None and gold_flaw_set(float("nan")) is None and gold_flaw_set(pd.NA) is None
    with pytest.raises(ValueError):
        gold_flaw_set(["NON"])  # NON is not a scored flaw


def rec(qid, text, *, stop=None, error=None, version="v0", effort="low", latency=1200.0, cost=0.001):
    r = {"question_id": qid, "text": text, "prompt_version": version, "effort": effort, "error": error,
         "latency_ms": latency, "cost_usd": cost, "input_tokens": 1000, "output_tokens": 20, "thinking_tokens": 0}
    if stop:
        r["meta"] = {"stop_reason": stop}
    return r


def gold_frame():
    import pandas as pd

    return pd.DataFrame({
        "question_id": ["VizWiz_val_00000001", "VizWiz_val_00000002"],
        "answerable": [True, False],
        "answers": [gt(10), UNANS_GT_10],
        "flaws_present": [[], ["BLR", "DRK"]],
    })


def test_make_items_joins_records_and_reads_stop_reason():
    recs = [
        rec("VizWiz_val_00000001", '{"can_answer": true, "answer": "Red", "confidence": 0.9}'),
        rec("VizWiz_val_00000002", "", stop="refusal"),
        rec("VizWiz_val_00000002", "old", version="v-1"),              # other prompt version
        rec("VizWiz_val_00000001", "x", error="overloaded"),            # failed record ignored
    ]
    items = make_items(gold_frame(), recs, "C2_abstain", prompt_version="v0")
    assert [it.question_id for it in items] == ["VizWiz_val_00000001", "VizWiz_val_00000002"]
    assert items[0].parsed.answer == "Red" and items[0].gold_flaws == frozenset()
    assert items[1].stop_reason == "refusal" and items[1].gold_flaws == {"BLR", "DRK"}
    assert stop_reason_of(recs[1]) == "refusal" and stop_reason_of(recs[0]) is None
    # without the version filter the two records of item 2 are ambiguous
    with pytest.raises(ValueError, match="several records"):
        make_items(gold_frame(), recs, "C2_abstain")
    # a missing item raises by default (paired comparisons need identical item sets)
    with pytest.raises(ValueError, match="no successful record"):
        make_items(gold_frame(), recs[:1], "C2_abstain")
    assert len(make_items(gold_frame(), recs[:1], "C2_abstain", missing="skip")) == 1


def test_cost_latency_summary_ignores_null_batch_latency():
    recs = [rec("a", "x", latency=1000.0, cost=0.002), rec("b", "x", latency=3000.0, cost=0.004),
            rec("c", "x", latency=None, cost=0.001, stop="max_tokens"),  # batch record
            rec("d", "x", error="boom")]                                  # failure: ignored
    s = cost_latency_summary(recs)
    assert s["n_records"] == 3
    assert s["total_cost_usd"] == pytest.approx(0.007)
    assert s["mean_cost_usd"] == pytest.approx(0.007 / 3)
    assert (s["n_latency"], s["n_latency_missing"]) == (2, 1)
    assert s["mean_latency_ms"] == pytest.approx(2000.0)
    assert s["n_max_tokens"] == 1 and s["n_refusals"] == 0


def test_guidance_table_reports_support():
    t = guidance_table(guidance_f1([{"BLR"}, {"OBS"}], [{"BLR"}, {"BLR"}]))
    assert t.loc["BLR", "support"] == 2 and t.loc["OBS", "n_pred"] == 1
    assert bool(t.loc["OBS", "in_macro"]) and not bool(t.loc["OTH", "in_macro"])
    s = summarize(score_items(toy_items()))
    assert s["guidance_support_BLR"] == 1 and s["guidance_support_DRK"] == 1


# ---------------------------------------------------------------------------------------------
# Secondary metric: lenient correctness (rule in the src/metrics.py module docstring)
# ---------------------------------------------------------------------------------------------
def votes(*pairs: tuple[str, int], fill: str = "unanswerable") -> list[str]:
    """10 human answers from (answer, count) pairs, padded with ``fill``."""
    out = [a for a, k in pairs for _ in range(k)]
    return out + [fill] * (10 - len(out))


@pytest.mark.parametrize(
    "pred, answers",
    [
        # "corn" (3 votes) is a whole token of "whole kernel corn"
        ("Whole kernel corn", votes(("corn", 3), ("can", 2))),
        # other direction: p = "corn" is a token run of the crowd answer (under-specified answer)
        ("corn", votes(("whole kernel corn", 2))),
        ("Campbell's chicken noodle soup", votes(("chicken noodle soup", 4))),
        # de-spaced: "expo echo" -> "expoecho" == the token "expoecho" of "expoecho banner"
        ("ExpoEcho banner", votes(("expo echo", 4))),
        # de-spaced, other direction: "expo echo" -> "expoecho" == first token of the crowd answer
        ("Expo Echo", votes(("expoecho banner", 2))),
        # same negation token on both sides -> allowed
        ("No smoking sign", votes(("no smoking", 3))),
        # votes are counted after normalization: "Coca-Cola" -> "coca cola", so 2 votes
        ("Coca Cola classic", ["Coca-Cola", "coca cola"] + ["unanswerable"] * 8),
    ],
)
def test_lenient_credits_verbose_correct_answers(pred, answers):
    assert vqa_accuracy(pred, answers) == 0.0          # official exact match gives no credit
    assert lenient_correct(pred, answers) is True


def test_lenient_counts_votes_after_normalization():
    answers = ["Coca-Cola", "coca cola"] + ["unanswerable"] * 8
    # official: GT compared verbatim -> only "coca cola" matches -> k=1 -> 0.3 (not `correct`)
    assert vqa_accuracy("coca cola", answers) == pytest.approx(0.3)
    # lenient: both normalize to "coca cola" -> 2 votes >= min_votes=2 -> exact match
    assert lenient_correct("coca cola", answers) is True


@pytest.mark.parametrize(
    "pred, answers",
    [
        ("Unsalted butter", votes(("salt", 5))),   # "salt" is inside a token, not a token run
        ("Chocolate", votes(("cola", 5))),          # "cola" is a substring of "chocolate"
        ("Popcorn", votes(("corn", 5))),
        ("7up can", votes(("7 up", 5))),            # de-spaced "7up" has 3 < 4 characters
    ],
)
def test_lenient_despaced_needs_token_boundaries_and_4_chars(pred, answers):
    assert lenient_correct(pred, answers) is False


@pytest.mark.parametrize(
    "pred, answers, expected",
    [
        # yes/no item (most common valid answer "no"): only exact matches count
        ("No.", votes(("no", 6)), True),
        ("Not sure, no", votes(("no", 6)), False),          # normalized "not sure no"
        ("No, it is not", votes(("no", 6)), False),
        # item rule: the most common answer is "yes" -> containment is off for every answer ...
        ("Yes, it is on", votes(("yes", 5), ("it is on", 3)), False),
        ("it is on", votes(("yes", 5), ("it is on", 3)), True),     # ... exact still counts
        # number items
        ("Two", votes(("2", 5)), True),                     # "two" -> "2" (official normalization)
        ("2 or 3", votes(("2", 5)), False),
        ("12", votes(("2", 5)), False),
        ("2 cans", votes(("2", 5)), False),                 # deliberate miss: numbers match exactly
        # answer rule: a minority "no" (3 votes; item's top answer is "coke") is matched only exactly
        ("Not sure, no", votes(("coke", 4), ("no", 3)), False),
        ("Yes I think so", votes(("coke", 4), ("yes", 3)), False),   # no negation: only this rule
        ("No", votes(("coke", 4), ("no", 3)), True),
        ("Diet Coke", votes(("coke", 4), ("no", 3)), True),          # containment still works for "coke"
        # prediction rule: a bare "no" is not credited for the crowd's "no smoking"
        ("No", votes(("no smoking", 4)), False),
        ("3", votes(("3 cans", 4)), False),
    ],
)
def test_lenient_closed_class_answers_match_exactly(pred, answers, expected):
    assert lenient_correct(pred, answers) is expected


@pytest.mark.parametrize("pred", ["Not expired", "isnt expired", "It isn't expired", "Never expired"])
def test_lenient_negation_guard(pred):
    # "isnt" -> "isn’t" by the VizWiz contractions table; still detected as a negation
    assert lenient_correct(pred, votes(("expired", 4))) is False


def test_lenient_min_votes_and_single_annotator_answers():
    answers = ["corn"] + [f"other {i}" for i in range(9)]   # every answer was given by 1 person
    assert lenient_correct("whole kernel corn", answers) is False              # default min_votes=2
    assert lenient_correct("whole kernel corn", answers, min_votes=1) is True
    assert lenient_correct("corn", votes(("corn", 2))) is True
    assert lenient_correct("corn", votes(("corn", 2)), min_votes=3) is False
    with pytest.raises(ValueError):
        lenient_correct("corn", votes(("corn", 2)), min_votes=0)
    with pytest.raises(ValueError):
        lenient_correct("corn", [])


def test_lenient_unanswerable_and_empty_never_match():
    assert vqa_accuracy("unanswerable", ["unanswerable"] * 10) == 1.0   # the official metric credits it
    assert lenient_correct("unanswerable", ["unanswerable"] * 10) is False
    assert lenient_correct("Unanswerable question", ["unanswerable"] * 10) is False
    assert lenient_correct("corn", ["unanswerable"] * 9 + ["corn"]) is False  # 1 valid vote < 2
    assert lenient_correct(None, votes(("corn", 5))) is False
    assert lenient_correct("", votes(("corn", 5))) is False
    assert lenient_correct("...", votes(("corn", 5))) is False                # normalizes to ""


@pytest.mark.parametrize("k", [2, 3, 4, 10])
def test_lenient_includes_every_official_correct_answer(k):
    # `correct` (vqa_acc >= 0.5) <=> >= 2 exact matches -> also lenient-correct with min_votes=2
    for ans in ("red", "yes", "2", "coca cola"):
        assert vqa_accuracy(ans, gt(k, ans)) >= 0.5
        assert lenient_correct(ans, gt(k, ans)) is True


def test_lenient_single_match_is_not_enough():
    assert vqa_accuracy("red", gt(1)) == pytest.approx(0.3)
    assert lenient_correct("red", gt(1)) is False


def test_lenient_column_and_summary():
    items = toy_items() + [
        ItemResult("A4", True, votes(("corn", 3), ("can", 2)), P(True, "Whole kernel corn")),
        ItemResult("A5", True, votes(("corn", 3), ("can", 2)), P(False)),           # abstention
    ]
    df = score_items(items).set_index("question_id")
    # A1 exact (10 votes), A2 exact (2 votes), A4 contains "corn"; abstentions (A3, U1, U3, A5),
    # "soup" vs 10x unanswerable (U2) and the parse-failure sentence (U4) are not lenient-correct
    assert df["lenient_correct"].to_dict() == {
        "A1": True, "A2": True, "A3": False, "U1": False, "U2": False, "U3": False, "U4": False,
        "A4": True, "A5": False,
    }
    # existing columns unchanged: A4 is officially wrong
    assert df.loc["A4", "vqa_acc"] == 0.0 and not df.loc["A4", "correct"]
    df = df.reset_index()
    # answerable: A1 1, A2 1, A3 0, A4 1, A5 0 -> 3/5 ; official soft: (1 + 0.6 + 0 + 0 + 0)/5
    assert lenient_accuracy_answerable(df) == pytest.approx(0.6)
    assert answerable_accuracy(df) == pytest.approx(1.6 / 5)
    s = summarize(df, items)
    assert s["lenient_accuracy_answerable"] == pytest.approx(0.6)
    assert s["answerable_accuracy"] == pytest.approx(1.6 / 5)
    # min_votes is configurable: A2 has only 2 votes -> not lenient-correct with min_votes=3 -> 2/5
    assert lenient_accuracy_answerable(score_items(items, lenient_min_votes=3)) == pytest.approx(0.4)
    assert math.isnan(lenient_accuracy_answerable(df.drop(columns="lenient_correct")))


def test_lenient_never_credits_refusals_or_excluded_items():
    df = score_items(refusal_items(), refusal_policy="wrong_answer")
    assert list(df["lenient_correct"]) == [True, False, False, False]   # A2/U1 refused, U2 abstained
    items = [ItemResult("A1", True, gt(10), FAIL("red")), ItemResult("A2", True, gt(10), P(True, "red"))]
    df = score_items(items, parse_failure_policy="exclude")
    assert list(df["lenient_correct"]) == [False, True]
    assert lenient_accuracy_answerable(df) == 1.0                         # excluded A1 is dropped
