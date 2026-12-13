"""Tests for src/data.py (Track A). Synthetic fixtures + one integration test on the real annotations."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # tests run without installing the project
    sys.path.insert(0, str(REPO_ROOT))

from src import data  # noqa: E402
from src.data import (  # noqa: E402
    FLAW_CODES,
    PRESENT_THRESHOLD,
    QUALITY_CODES,
    SPLIT_NAMES,
    add_present_labels,
    build_splits,
    excluded_images,
    image_path,
    largest_remainder_allocation,
    load_joined,
    load_quality,
    load_split,
    load_vqa,
    probe_training_pool,
    question_type,
    split_of,
    stratified_sample,
)


# --------------------------------------------------------------------------------------
# Synthetic fixture: a tiny VIZWIZ_ROOT with the real JSON structure
# --------------------------------------------------------------------------------------
def _answers(answer: str, n_unans: int = 0) -> list[dict]:
    out = [{"answer": "unanswerable", "answer_confidence": "maybe"} for _ in range(n_unans)]
    out += [{"answer": answer, "answer_confidence": "yes"} for _ in range(10 - n_unans)]
    return out


def _flaws(**votes: int) -> dict:
    return {c: votes.get(c, 0) for c in ("FRM", "BLR", "DRK", "BRT", "OBS", "OTH", "NON", "ROT")}


@pytest.fixture
def fake_root(tmp_path, monkeypatch) -> Path:
    vqa = tmp_path / "annotations" / "vqa"
    qual = tmp_path / "annotations" / "quality"
    vqa.mkdir(parents=True)
    qual.mkdir(parents=True)
    val_vqa = [
        {"image": "VizWiz_val_00000000.jpg", "question": "What color is this shirt?",
         "answers": _answers("blue"), "answer_type": "other", "answerable": 1},
        {"image": "VizWiz_val_00000001.jpg", "question": "What does the label say?",
         "answers": _answers("unanswerable", 10), "answer_type": "unanswerable", "answerable": 0},
        {"image": "VizWiz_val_00000002.jpg", "question": "Is the light on?",
         "answers": _answers("yes"), "answer_type": "yes/no", "answerable": 1},
        {"image": "VizWiz_val_00000003.jpg", "question": "What is this?",
         "answers": _answers("unanswerable", 7), "answer_type": "unanswerable", "answerable": 0},
    ]
    val_q = [
        # 1 vote = below threshold everywhere
        {"image": "VizWiz_val_00000000.jpg", "unrecognizable": 1, "flaws": _flaws(BLR=1, NON=4)},
        # exactly at threshold: BLR + DRK present, unrecognizable present
        {"image": "VizWiz_val_00000001.jpg", "unrecognizable": 2, "flaws": _flaws(BLR=2, DRK=5, FRM=1)},
        # NON present only -> has_flaw False even though NON >= 2
        {"image": "VizWiz_val_00000002.jpg", "unrecognizable": 0, "flaws": _flaws(NON=5)},
        # caption-only image (not in VQA)
        {"image": "VizWiz_val_00000999.jpg", "unrecognizable": 0, "flaws": _flaws(ROT=3, FRM=2)},
        # VizWiz_val_00000003 intentionally has NO quality labels
    ]
    test_vqa = [{"image": "VizWiz_test_00000000.jpg", "question": "What is this?"}]
    test_q = [{"image": "VizWiz_test_00000000.jpg"}]
    files = {
        vqa / "val.json": val_vqa, vqa / "train.json": [], vqa / "test.json": test_vqa,
        qual / "val.json": val_q, qual / "train.json": [], qual / "test.json": test_q,
    }
    for path, content in files.items():
        path.write_text(json.dumps(content), encoding="utf-8")
    monkeypatch.setenv("VIZWIZ_ROOT", str(tmp_path))
    return tmp_path


# --------------------------------------------------------------------------------------
# Loaders
# --------------------------------------------------------------------------------------
def test_data_root_env_override(fake_root):
    assert data.data_root() == fake_root
    assert data.layout_path("annotations_vqa") == fake_root / "annotations" / "vqa"


def test_load_vqa_val(fake_root):
    df = load_vqa("val")
    assert list(df.columns[:7]) == [
        "question_id", "image", "question", "answers", "answer_confidences", "answerable", "answer_type"
    ]
    assert df["question_id"].tolist()[0] == "VizWiz_val_00000000"
    assert df["answerable"].dtype == bool
    assert df["answerable"].tolist() == [True, False, True, False]
    assert all(len(a) == 10 for a in df["answers"])
    assert all(len(c) == 10 for c in df["answer_confidences"])
    assert df.loc[0, "answers"][0] == "blue"


def test_load_vqa_test_has_no_labels(fake_root):
    df = load_vqa("test")
    assert df["answerable"].isna().all()
    assert df.loc[0, "answers"] == []
    with pytest.raises(ValueError):
        load_vqa("validation")


def test_load_quality_columns_and_test_na(fake_root):
    q = load_quality(("val", "test"))
    expected = ["image", "split", "unrecognizable_votes"] + [f"{c}_votes" for c in QUALITY_CODES] + ["n_raters"]
    assert list(q.columns) == expected
    val = q[q["split"] == "val"]
    assert (val["n_raters"] == 5).all()
    assert str(val["BLR_votes"].dtype) == "Int64"
    test = q[q["split"] == "test"]
    assert test["unrecognizable_votes"].isna().all()
    assert test["n_raters"].isna().all()
    # a single split may be passed as a string
    assert len(load_quality("val")) == 4


def test_load_quality_rejects_bad_votes(fake_root):
    path = fake_root / "annotations" / "quality" / "train.json"
    path.write_text(json.dumps([{"image": "VizWiz_train_00000000.jpg", "unrecognizable": 6,
                                 "flaws": _flaws()}]), encoding="utf-8")
    with pytest.raises(ValueError):
        load_quality("train")


def test_present_threshold_is_two_of_five(fake_root):
    assert PRESENT_THRESHOLD == 2
    q = add_present_labels(load_quality(("val", "test"))).set_index("image")
    a = q.loc["VizWiz_val_00000000.jpg"]
    assert not a["BLR_present"] and not a["unrecognizable"] and a["NON_present"]
    assert not a["has_flaw"]
    b = q.loc["VizWiz_val_00000001.jpg"]
    assert b["BLR_present"] and b["DRK_present"] and not b["FRM_present"] and b["unrecognizable"]
    assert b["flaws_present"] == ["BLR", "DRK"]  # FLAW_CODES order
    c = q.loc["VizWiz_val_00000002.jpg"]
    assert c["NON_present"] and not c["has_flaw"] and c["flaws_present"] == []
    t = q.loc["VizWiz_test_00000000.jpg"]
    assert pd.isna(t["has_flaw"]) and pd.isna(t["unrecognizable"]) and t["flaws_present"] is None


def test_custom_threshold(fake_root):
    q = add_present_labels(load_quality("val"), threshold=3).set_index("image")
    assert not q.loc["VizWiz_val_00000001.jpg", "BLR_present"]
    assert q.loc["VizWiz_val_00000001.jpg", "DRK_present"]


def test_load_joined_inner_and_left(fake_root):
    inner = load_joined("val")
    assert inner["question_id"].tolist() == ["VizWiz_val_00000000", "VizWiz_val_00000001", "VizWiz_val_00000002"]
    assert inner["has_quality"].all()
    assert "VizWiz_val_00000999.jpg" not in set(inner["image"])  # caption-only image dropped
    left = load_joined("val", how="left")
    assert len(left) == 4
    missing = left.set_index("question_id").loc["VizWiz_val_00000003"]
    assert not missing["has_quality"] and pd.isna(missing["has_flaw"])


# --------------------------------------------------------------------------------------
# question_type: the synthetic examples documented in docs/dataset_card.md
# --------------------------------------------------------------------------------------
CARD_EXAMPLES = [
    ("What color is this sweater?", "color"),
    ("What colour is the text on the screen?", "color"),  # color has priority over reading
    ("What does the label on this jar say?", "reading_text"),
    ("Can you read the expiration date on this carton?", "reading_text"),
    ("What is written on this envelope?", "reading_text"),
    ("What's the price on this tag?", "reading_text"),
    ("What time does the microwave show?", "reading_text"),
    ("What is this?", "identify_object"),
    ("What kind of soup is in this can?", "identify_object"),
    ("Is this a box of tea or coffee?", "identify_object"),
    ("Can you tell me what this is, please", "identify_object"),
    ("How many buttons are on this remote?", "other"),
    ("Is the oven light on?", "other"),
    ("Which way is up?", "other"),
]


@pytest.mark.parametrize("question,expected", CARD_EXAMPLES)
def test_question_type_examples(question, expected):
    assert question_type(question) == expected


def test_question_type_robust_to_case_and_quotes():
    assert question_type("WHAT’S THIS") == "identify_object"
    assert question_type("whats this") == "identify_object"
    assert question_type("") == "other"


# --------------------------------------------------------------------------------------
# Identifiers and paths
# --------------------------------------------------------------------------------------
def test_image_path_and_split_of(fake_root):
    assert split_of("VizWiz_val_00000123") == "val"
    assert split_of("VizWiz_train_00000001.jpg") == "train"
    p = image_path("VizWiz_val_00000123")
    assert p == fake_root / "images" / "val" / "VizWiz_val_00000123.jpg"
    assert image_path("VizWiz_train_00000001.jpg") == fake_root / "images" / "train" / "VizWiz_train_00000001.jpg"
    assert image_path("VizWiz_test_00000001") == fake_root / "images" / "test" / "VizWiz_test_00000001.jpg"
    with pytest.raises(ValueError):
        split_of("not_a_vizwiz_id")


# --------------------------------------------------------------------------------------
# Sampling and splits
# --------------------------------------------------------------------------------------
def test_largest_remainder_allocation():
    counts = {"a": 2194, "b": 740, "c": 1267, "d": 118}
    alloc = largest_remainder_allocation(counts, 1500)
    assert sum(alloc.values()) == 1500
    total = sum(counts.values())
    for k, c in counts.items():
        assert abs(alloc[k] - 1500 * c / total) < 1
    assert largest_remainder_allocation(counts, 0) == {k: 0 for k in counts}
    assert largest_remainder_allocation({"a": 1, "b": 1}, 1) == {"a": 1, "b": 0}  # tie -> name order
    with pytest.raises(ValueError):
        largest_remainder_allocation(counts, total + 1)


def _synthetic_pool(n: int = 4000) -> pd.DataFrame:
    strata = ["ans_flaw"] * 50 + ["ans_noflaw"] * 17 + ["unans_flaw"] * 30 + ["unans_noflaw"] * 3
    return pd.DataFrame({
        "question_id": [f"VizWiz_val_{i:08d}" for i in range(n)],
        "stratum": [strata[i % len(strata)] for i in range(n)],
    })


def test_stratified_sample_is_deterministic_and_proportional():
    pool = _synthetic_pool()
    ids, strata = pool["question_id"].tolist(), pool["stratum"].tolist()
    s1 = stratified_sample(ids, strata, 400, seed=42, salt="x")
    s2 = stratified_sample(list(reversed(ids)), list(reversed(strata)), 400, seed=42, salt="x")
    assert s1 == s2  # input order does not matter
    assert s1 != stratified_sample(ids, strata, 400, seed=43, salt="x")
    by = dict(zip(ids, strata))
    c = Counter(by[i] for i in s1)
    assert c == {"ans_flaw": 200, "ans_noflaw": 68, "unans_flaw": 120, "unans_noflaw": 12}


def test_build_splits_sizes_disjoint_nested():
    pool = _synthetic_pool()
    sp = build_splits(pool, seed=42)
    sizes = {k: len(v) for k, v in sp.items()}
    assert sizes == {"eval": 1500, "dev": 300, "pilot": 50, "eval_500": 500,
                     "ablation_200": 200, "ablation_100": 100}
    s = {k: set(v) for k, v in sp.items()}
    assert not s["eval"] & s["dev"]
    assert s["pilot"] <= s["dev"]
    assert s["ablation_100"] <= s["ablation_200"] <= s["eval_500"] <= s["eval"]
    assert all(v == sorted(v) for v in sp.values())
    assert build_splits(pool, seed=42) == sp  # deterministic
    by = dict(zip(pool["question_id"], pool["stratum"]))
    eval_c = Counter(by[i] for i in sp["eval"])
    assert eval_c == {"ans_flaw": 750, "ans_noflaw": 255, "unans_flaw": 450, "unans_noflaw": 45}


def test_build_splits_small_pool_keeps_dev():
    pool = _synthetic_pool(1000)
    sp = build_splits(pool, seed=42)
    assert len(sp["dev"]) == 300 and len(sp["eval"]) == 700
    assert not set(sp["eval"]) & set(sp["dev"])


def test_excluded_images_and_probe_pool(fake_root, tmp_path):
    sdir = tmp_path / "splits"
    sdir.mkdir()
    with pytest.raises(FileNotFoundError):
        excluded_images(directory=sdir)
    (sdir / "eval.json").write_text(json.dumps(["VizWiz_val_00000000"]), encoding="utf-8")
    (sdir / "dev.json").write_text(json.dumps(["VizWiz_val_00000001"]), encoding="utf-8")
    assert load_split("eval", sdir) == ["VizWiz_val_00000000"]
    assert excluded_images(directory=sdir) == {"VizWiz_val_00000000.jpg", "VizWiz_val_00000001.jpg"}
    pool = probe_training_pool(splits=("val",), directory=sdir)
    assert set(pool["image"]) == {"VizWiz_val_00000002.jpg", "VizWiz_val_00000999.jpg"}


# --------------------------------------------------------------------------------------
# Integration test on the real annotations (skipped when they are not downloaded)
# --------------------------------------------------------------------------------------
def _real_annotations_available() -> bool:
    try:
        root = data.data_root()
    except Exception:
        return False
    return (root / "annotations" / "vqa" / "val.json").exists() and (
        root / "annotations" / "quality" / "val.json"
    ).exists()


@pytest.mark.skipif(not _real_annotations_available(), reason="VizWiz annotations not downloaded")
def test_integration_real_annotations():
    vqa = load_vqa("val")
    assert len(vqa) == 4319
    assert set(vqa["answer_type"]) == {"other", "unanswerable", "yes/no", "number"}
    assert (vqa["answer_type"] == "unanswerable").equals(~vqa["answerable"])
    joined = load_joined("val")
    assert len(joined) == 4319  # every VQA-val image has QualityIssues labels
    assert joined["has_flaw"].notna().all()
    q = load_quality(("train", "val"))
    assert len(q) == 23431 + 7750
    assert set(FLAW_CODES) <= {c.removesuffix("_votes") for c in q.columns if c.endswith("_votes")}

    sdir = data.splits_dir()
    if not all((sdir / f"{n}.json").exists() for n in SPLIT_NAMES):
        pytest.skip("split files not built yet")
    committed = {n: load_split(n) for n in SPLIT_NAMES}
    assert {k: len(v) for k, v in committed.items()} == {
        "eval": 1500, "dev": 300, "pilot": 50, "eval_500": 500, "ablation_200": 200, "ablation_100": 100
    }
    rebuilt = build_splits(data.add_strata(joined)[["question_id", "stratum"]], seed=42)
    assert rebuilt == committed  # committed files are reproducible from the annotations
    assert set(committed["eval"]) <= set(joined["question_id"])
    assert len(excluded_images()) == 1800
    if image_path("VizWiz_val_00000000").parent.is_dir():  # images extracted
        missing = [q for q in committed["eval"] + committed["dev"] if not image_path(q).exists()]
        assert missing == []
