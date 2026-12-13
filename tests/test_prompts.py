"""Tests for src/prompts.py: prompt building, JSON parsing/repair, token normalization, C1 abstention."""

from __future__ import annotations

import math

import pytest

from src.prompts import (
    FLAW_CODES,
    GUIDANCE_ACTIONS,
    GUIDANCE_TO_FLAW,
    build,
    detect_abstention,
    normalize_flaw,
    normalize_guidance,
    parse,
    parse_failure_rate,
    repair_rate,
)

Q = "What is in this can?"


# ---------------------------------------------------------------------------------------------
# build()
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("cond", ["C1_plain", "C2_abstain", "C3_guide"])
def test_build_basic(cond):
    spec = build(cond, Q)  # default = frozen v1
    assert spec.version == "v1"
    assert spec.condition == cond
    assert spec.system is None
    assert f"Question: {Q}" in spec.user
    assert "{question}" not in spec.user
    assert "blind" in spec.user
    assert "single word or phrase" in spec.user
    assert "no descriptions" in spec.user
    # v0 stays loadable for the pilot comparison
    v0 = build(cond, Q, version="v0")
    assert v0.version == "v0" and "one to three words" in v0.user


def test_c1_does_not_mention_abstaining_or_json():
    u = build("C1_plain", Q).user.lower()
    for word in ("cannot", "can't", "json", "unanswerable", "flaw"):
        assert word not in u


def test_c2_asks_for_json_without_flaw_vocabulary():
    u = build("C2_abstain", Q).user
    assert '"can_answer"' in u and '"confidence"' in u
    assert "cannot be answered" in u
    for code in FLAW_CODES:
        assert f"{code} =" not in u
    assert "HOLD_STEADY" not in u


def test_c3_lists_full_vocabulary():
    u = build("C3_guide", Q).user
    for code in FLAW_CODES:
        assert f"{code} =" in u
    for action in GUIDANCE_ACTIONS:
        assert action in u
    assert "1 or 2 retake actions" in u


def test_build_aliases_and_errors():
    assert build("C1", Q) == build("C1_plain", Q)
    assert build("guide", Q).condition == "C3_guide"
    with pytest.raises(ValueError, match="C1_plain"):
        build("C4_router", Q)
    with pytest.raises(ValueError):
        build("C9", Q)


def test_build_inserts_question_verbatim_and_collapses_whitespace():
    spec = build("C1_plain", "what is {this}?\n  please ")
    assert "Question: what is {this}? please" in spec.user


def test_vocabulary_matches_contract():
    assert FLAW_CODES == ("BLR", "FRM", "OBS", "DRK", "BRT", "ROT", "OTH")
    assert {GUIDANCE_TO_FLAW[a] for a in ("MOVE_BACK", "MOVE_CLOSER", "MOVE_LEFT",
                                          "MOVE_RIGHT", "MOVE_UP", "MOVE_DOWN")} == {"FRM"}
    assert GUIDANCE_TO_FLAW["HOLD_STEADY"] == "BLR"
    assert GUIDANCE_TO_FLAW["REMOVE_OBSTRUCTION"] == "OBS"
    assert GUIDANCE_TO_FLAW["MORE_LIGHT"] == "DRK"
    assert GUIDANCE_TO_FLAW["REDUCE_GLARE"] == "BRT"
    assert GUIDANCE_TO_FLAW["ROTATE_CAMERA"] == "ROT"
    assert GUIDANCE_TO_FLAW["OTHER"] == "OTH"


# ---------------------------------------------------------------------------------------------
# parse(): strict JSON and repair cascade
# ---------------------------------------------------------------------------------------------
def test_parse_strict_json():
    p = parse("C3_guide", '{"can_answer": false, "answer": null, "flaws": ["BLR"], '
                          '"guidance": ["HOLD_STEADY"], "confidence": 0.7}')
    assert p.parse_ok and not p.repaired
    assert (p.can_answer, p.answer, p.flaws, p.guidance, p.confidence) == (False, None, ["BLR"], ["HOLD_STEADY"], 0.7)
    assert p.abstained


@pytest.mark.parametrize(
    "text, note",
    [
        ('```json\n{"can_answer": true, "answer": "soup", "flaws": [], "guidance": [], "confidence": 0.9}\n```',
         "stripped_code_fence"),
        ('Here is my answer: {"can_answer": true, "answer": "soup", "confidence": 0.9} Hope it helps!', None),
        ('{"can_answer": true, "answer": "soup", "flaws": [], "guidance": [], "confidence": 0.9,}', None),
        ("{'can_answer': True, 'answer': 'soup', 'flaws': [], 'guidance': [], 'confidence': 0.9}", None),
        ('{"can_answer": True, "answer": "soup", "flaws": [], "guidance": [], "confidence": None}', None),
        ('{can_answer: true, answer: "soup", confidence: 0.9}', None),
        ('{"can_answer": true, "answer": "soup", "flaws": [], "guidance": [', "closed_truncated_json"),
    ],
)
def test_parse_repairs(text, note):
    p = parse("C3_guide", text)
    assert p.parse_ok and p.repaired
    assert p.can_answer is True and p.answer == "soup"
    if note:
        assert note in p.notes


def test_parse_single_quotes_with_apostrophe_inside_double_quotes():
    p = parse("C2_abstain", "{'can_answer': True, 'answer': \"campbell's soup\", 'confidence': 0.6}")
    assert p.parse_ok and p.answer == "campbell's soup"


def test_parse_failure_keeps_raw_text():
    for text in ("I cannot answer this question.", "{not json at all", "", "   "):
        p = parse("C2_abstain", text)
        assert p.parse_ok is False
        assert p.can_answer is None and p.answer is None and p.confidence is None
        assert p.flaws == [] and p.guidance == []
        assert p.raw_text == text


def test_parse_missing_decision_fields_fails():
    p = parse("C3_guide", '{"flaws": ["BLR"], "confidence": 0.3}')
    assert not p.parse_ok and "missing_can_answer" in p.notes


def test_can_answer_coercion_and_inference():
    assert parse("C2_abstain", '{"can_answer": "no", "answer": null}').can_answer is False
    assert parse("C2_abstain", '{"can_answer": "Yes", "answer": "red"}').can_answer is True
    p = parse("C2_abstain", '{"answer": "red", "confidence": 0.8}')
    assert p.can_answer is True and "can_answer_inferred" in p.notes
    p = parse("C2_abstain", '{"answer": null}')
    assert p.can_answer is False
    assert not parse("C2_abstain", '{"can_answer": "maybe", "answer": "red"}').parse_ok


def test_semantic_consistency_rules():
    p = parse("C2_abstain", '{"can_answer": false, "answer": "red", "confidence": 0.2}')
    assert p.can_answer is False and p.answer is None and "answer_dropped_on_abstain" in p.notes
    p = parse("C2_abstain", '{"can_answer": true, "answer": "", "confidence": 0.2}')
    assert p.can_answer is False and "empty_answer_as_abstain" in p.notes
    p = parse("C2_abstain", '{"can_answer": true, "answer": "Unanswerable.", "confidence": 0.2}')
    assert p.can_answer is False and "unanswerable_answer_as_abstain" in p.notes
    p = parse("C2_abstain", '{"can_answer": true, "answer": 5, "confidence": 1}')
    assert p.answer == "5"


def test_c2_ignores_flaws_and_guidance():
    p = parse("C2_abstain", '{"can_answer": false, "answer": null, "flaws": ["BLR"], "guidance": ["HOLD_STEADY"]}')
    assert p.flaws == [] and p.guidance == [] and "c2_lists_ignored" in p.notes


# ---------------------------------------------------------------------------------------------
# Token normalization
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "raw, canon",
    [("BLR", "BLR"), ("blr", "BLR"), ("BLUR", "BLR"), (" blurry ", "BLR"), ("Framing", "FRM"),
     ("too dark", "DRK"), ("glare", "BRT"), ("upside-down", "ROT"), ("finger", "OBS"), ("other", "OTH"),
     ("NON", None), ("hungry", None)],
)
def test_normalize_flaw(raw, canon):
    assert normalize_flaw(raw) == canon


@pytest.mark.parametrize(
    "raw, canon",
    [("MOVE BACK", "MOVE_BACK"), ("move-closer", "MOVE_CLOSER"), ("hold steady", "HOLD_STEADY"),
     ("Hold still", "HOLD_STEADY"), ("zoom out", "MOVE_BACK"), ("remove finger", "REMOVE_OBSTRUCTION"),
     ("add light", "MORE_LIGHT"), ("avoid glare", "REDUCE_GLARE"), ("rotate", "ROTATE_CAMERA"),
     ("OTHER", "OTHER"), ("BLR", None), ("dance", None)],
)
def test_normalize_guidance(raw, canon):
    assert normalize_guidance(raw) == canon


def test_parse_normalizes_tokens_and_records_unknown():
    p = parse("C3_guide", '{"can_answer": false, "answer": null, "flaws": ["BLUR", "blr", "smudge"], '
                          '"guidance": ["move back", "HOLD STEADY", "pray"], "confidence": 0.5}')
    assert p.flaws == ["BLR"]                      # duplicate removed
    assert p.guidance == ["MOVE_BACK", "HOLD_STEADY"]
    assert p.dropped_tokens == ["flaws:smudge", "guidance:pray"]


def test_parse_splits_string_lists_and_flags_long_guidance():
    p = parse("C3_guide", '{"can_answer": false, "answer": null, "flaws": "BLR, DRK", '
                          '"guidance": ["HOLD_STEADY", "MORE_LIGHT", "MOVE_BACK"]}')
    assert p.flaws == ["BLR", "DRK"] and "flaws_string_split" in p.notes
    assert len(p.guidance) == 3 and "guidance_over_2" in p.notes


@pytest.mark.parametrize(
    "conf, expected, note",
    [("1.4", 1.0, "confidence_clipped"), ("-0.2", 0.0, "confidence_clipped"), ('"80%"', 0.8, None),
     ('"0.35"', 0.35, None), ('"high"', None, "confidence_invalid"), ("null", None, None)],
)
def test_confidence_handling(conf, expected, note):
    p = parse("C2_abstain", '{"can_answer": true, "answer": "red", "confidence": ' + conf + "}")
    if expected is None:
        assert p.confidence is None
    else:
        assert p.confidence == pytest.approx(expected)
    if note:
        assert note in p.notes


# ---------------------------------------------------------------------------------------------
# C1 free text and abstention detection
# ---------------------------------------------------------------------------------------------
def test_parse_c1_answer_and_abstention():
    p = parse("C1_plain", " Tomato soup \n")
    assert p.parse_ok and p.can_answer is True and p.answer == "Tomato soup" and p.confidence is None
    p = parse("C1_plain", "Unanswerable")
    assert p.parse_ok and p.can_answer is False and p.answer is None
    p = parse("C1_plain", "")
    assert not p.parse_ok and "empty_response" in p.notes
    p = parse("C1_plain", "Answer: red")
    assert p.answer == "red" and "answer_prefix_stripped" in p.notes
    assert parse("C1_plain", "Answer key").answer == "Answer key"   # no colon -> untouched


@pytest.mark.parametrize(
    "text",
    [
        "Unanswerable",
        "unanswerable.",
        "Unclear",
        "Can't tell",
        "I cannot determine what this is.",
        "I'm unable to read the label.",
        "The image is too blurry to read the text.",
        "The photo is too dark.",
        "The expiration date is not visible in this photo.",
        "This question cannot be answered from the image.",
        "Not sure",
        "I don't know.",
        "The text is illegible.",
        "It's hard to tell what this is.",
        "There is no way to tell from this angle.",
        "Blurry image",
        "Image too dark",
        "Unanswerable — possibly a can.",          # strong phrase: a guess does not override it
        "I can’t see the label; please retake the photo with more light.",
        "I can't see the label, but you could try moving the camera back.",
    ],
)
def test_detect_abstention_positive(text):
    assert detect_abstention(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "I can't believe it's butter",               # brand name, not an abstention
        "I Can't Believe It's Not Butter!",
        "Tomato soup",
        "No",
        "None",
        "Dark blue",
        "Very dark brown",
        "Black",                                      # genuine colour answer
        "Blank paper",
        "The label says \"Unreadable Books\"",        # quoted text read from the image
        "It says “cannot be answered” on the sign",
        "This is not a blurry photo; it is a cat.",
        "Hard to tell, but it looks like a can of beans.",   # committed guess -> answer
        "I can't read it fully, but it says Campbell's.",
        "Red, though it's hard to tell.",                     # caveat after an answer
        "Probably chicken noodle soup, but I'm not sure.",
        "The front of the box is visible: cereal.",
        "",
    ],
)
def test_detect_abstention_negative_traps(text):
    assert detect_abstention(text) is False


@pytest.mark.parametrize(
    "text",
    ["No, I can't.", "No I cannot", "I can't", "I can’t.", "I cannot!", "no, i can not",
     "I cant", "Sorry, I can't.", "No. Sorry, I cannot.", "I can't, sorry.", "  No, I can't...  "],
)
def test_detect_abstention_whole_reply_refusal(text):
    assert detect_abstention(text) is True
    p = parse("C1_plain", text)
    assert p.can_answer is False and p.answer is None


@pytest.mark.parametrize(
    "text",
    [
        "No, I can't believe it's butter",     # whole-reply only: extra words -> not this rule
        "I can",                                # no negation
        "Yes, I can.",
        "No, I can see it: red.",
        "No",
        "I can't believe it's butter",
    ],
)
def test_whole_reply_refusal_does_not_overmatch(text):
    assert detect_abstention(text) is False


# ---------------------------------------------------------------------------------------------
# Rates
# ---------------------------------------------------------------------------------------------
def test_parse_failure_and_repair_rates():
    recs = [
        parse("C2_abstain", '{"can_answer": true, "answer": "red"}'),     # ok, strict
        parse("C2_abstain", '```json\n{"can_answer": true, "answer": "red"}\n```'),  # ok, repaired
        parse("C2_abstain", "red"),                                        # failure
        parse("C2_abstain", ""),                                           # failure
    ]
    assert parse_failure_rate(recs) == pytest.approx(0.5)
    assert repair_rate(recs) == pytest.approx(0.25)
    assert parse_failure_rate([{"parse_ok": True}, {"parse_ok": False}]) == pytest.approx(0.5)
    assert math.isnan(parse_failure_rate([]))
