"""Tests for src/embeddings.py (store, image loading, subsampling) and src/probe.py (Track F).

Synthetic data only: no model weights, no torch, no VizWiz images.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src import embeddings as E
from src.probe import (
    ProbeSettings,
    QualityProbe,
    assert_no_leak,
    best_f1_threshold,
    cv_select_C,
    holdout_split,
    label_matrix,
    label_metrics,
    train_and_evaluate,
)

FAST = ProbeSettings(C_grid=(0.01, 1.0), cv_folds=3, max_iter=500, holdout_fraction=0.25, seed=42)
LABELS = list(FAST.all_labels)  # unrecognizable, BLR, FRM, OBS, DRK, BRT, ROT, OTH
FP = {"encoder": "fake", "dim": 4, "features": ["pooled", "mean_tokens"]}


# ---------------------------------------------------------------------------------------------
# Synthetic pool: labels with planted linear signal in the embeddings
# ---------------------------------------------------------------------------------------------
def synthetic_pool(n: int = 480, dim: int = 24, seed: int = 0) -> tuple[list[str], np.ndarray, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    prev = {"unrecognizable": 0.2, "BLR": 0.4, "FRM": 0.5, "OBS": 0.1, "DRK": 0.1, "BRT": 0.1, "ROT": 0.2, "OTH": 0.06}
    Y = np.column_stack([rng.random(n) < prev[lab] for lab in LABELS]).astype(int)
    W = rng.normal(0, 1, (len(LABELS), dim))
    X = (Y @ W) * 1.5 + rng.normal(0, 1, (n, dim))
    names = [f"VizWiz_train_{i:08d}.jpg" for i in range(n)]
    df = pd.DataFrame({"image": names, "unrecognizable": Y[:, 0].astype(bool)})
    for j, lab in enumerate(LABELS[1:], start=1):
        df[f"{lab}_present"] = Y[:, j].astype(bool)
    df["flaws_present"] = [[lab for j, lab in enumerate(LABELS[1:], start=1) if Y[i, j]] for i in range(n)]
    return names, X.astype(np.float32), df


# ---------------------------------------------------------------------------------------------
# Embedding store
# ---------------------------------------------------------------------------------------------
def _feats(n: int, offset: float = 0.0) -> dict[str, np.ndarray]:
    a = np.arange(n * 4, dtype=np.float32).reshape(n, 4) + offset
    return {"pooled": a, "mean_tokens": -a}


def test_store_write_resume_load(tmp_path):
    st = E.EmbeddingStore(tmp_path / "s", FP, E.SET_TRAIN, forbidden=frozenset({"bad.jpg"}))
    st.check_manifest()
    st.write_shard(["a.jpg", "b.jpg"], _feats(2))
    st.write_shard(["c.jpg"], _feats(1, 100.0))
    assert sorted(p.name for p in st.shard_paths()) == ["shard_00000.npz", "shard_00001.npz"]
    fresh = E.EmbeddingStore(tmp_path / "s", FP, E.SET_TRAIN)
    assert fresh.done_names() == {"a.jpg", "b.jpg", "c.jpg"}
    names, X = fresh.load(["pooled", "mean_tokens"])
    assert names == ["a.jpg", "b.jpg", "c.jpg"]
    assert X.shape == (3, 8) and X.dtype == np.float32
    assert X[2, 0] == 100.0 and X[2, 4] == -100.0
    assert not list((tmp_path / "s").glob("*.tmp"))  # atomic writes leave no temp files


def test_store_leakage_guards(tmp_path):
    train = E.EmbeddingStore(tmp_path / "t", FP, E.SET_TRAIN, forbidden=frozenset({"VizWiz_val_00000001.jpg"}))
    with pytest.raises(E.LeakageError):
        train.write_shard(["ok.jpg", "VizWiz_val_00000001.jpg"], _feats(2))
    ev = E.EmbeddingStore(tmp_path / "e", FP, E.SET_EVALDEV, allowed=frozenset({"VizWiz_val_00000001.jpg"}))
    with pytest.raises(E.LeakageError):
        ev.write_shard(["VizWiz_train_00000005.jpg"], _feats(1))
    ev.write_shard(["VizWiz_val_00000001.jpg"], _feats(1))


def test_store_manifest_mismatch_refuses(tmp_path):
    E.EmbeddingStore(tmp_path / "s", FP).check_manifest()
    other = E.EmbeddingStore(tmp_path / "s", {**FP, "encoder": "another"})
    with pytest.raises(RuntimeError, match="different settings"):
        other.check_manifest()
    m = json.loads((tmp_path / "s" / E.MANIFEST).read_text(encoding="utf-8"))
    assert m["encoder"] == "fake" and m["set"] == E.SET_TRAIN


def test_open_store_wires_guards(tmp_path):
    ex = {"VizWiz_val_00000007.jpg"}
    tr = E.open_store(E.SET_TRAIN, root=tmp_path / "tr", excluded=ex)
    ev = E.open_store(E.SET_EVALDEV, root=tmp_path / "ev", excluded=ex)
    assert tr.forbidden == frozenset(ex) and tr.allowed is None
    assert ev.allowed == frozenset(ex)
    with pytest.raises(ValueError):
        E.open_store("eval", root=tmp_path / "x", excluded=ex)


# ---------------------------------------------------------------------------------------------
# Images + preprocessing
# ---------------------------------------------------------------------------------------------
def test_load_image_ignores_exif_orientation(tmp_path):
    p = tmp_path / "rot.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6  # "rotate 90 CW to display"
    Image.new("RGB", (40, 20), (200, 10, 10)).save(p, exif=exif)
    img = E.load_image(p)
    assert img.size == (40, 20)  # stored grid kept: NOT transposed to 20x40
    assert img.mode == "RGB"


def test_load_image_draft_and_rgba(tmp_path):
    big = tmp_path / "big.jpg"
    Image.new("RGB", (1600, 1200), (50, 60, 70)).save(big, quality=90)
    assert E.load_image(big, draft_size=448).size == (800, 600)  # 1/2 scale keeps both sides >= 448
    assert E.load_image(big, draft_size=None).size == (1600, 1200)
    png = tmp_path / "a.png"
    Image.new("RGBA", (10, 10), (0, 0, 0, 0)).save(png)
    assert E.load_image(png, draft_size=448).getpixel((0, 0)) == (255, 255, 255)  # alpha on white, like src.images


def test_preprocess_matches_siglip_contract():
    spec = E.encoder_spec()
    assert spec.image_size == 224 and spec.resample == "BICUBIC"
    assert spec.image_mean == (0.5, 0.5, 0.5) and spec.image_std == (0.5, 0.5, 0.5)
    white = E.preprocess(Image.new("RGB", (640, 480), (255, 255, 255)), spec)
    black = E.preprocess(Image.new("RGB", (100, 300), (0, 0, 0)), spec)
    assert white.shape == (3, 224, 224) and white.dtype == np.float32
    assert np.allclose(white, 1.0) and np.allclose(black, -1.0)
    rng = np.random.default_rng(1)
    noise = Image.fromarray(rng.integers(0, 256, (90, 120, 3), dtype=np.uint8))
    a, b = E.preprocess(noise, spec), E.preprocess(noise, spec)
    assert np.array_equal(a, b) and a.min() >= -1.0 - 1e-6 and a.max() <= 1.0 + 1e-6


def test_encoder_spec_fingerprint_pins_revision():
    spec = E.encoder_spec()
    fp = spec.fingerprint()
    assert fp["hf_repo"] == "google/siglip-base-patch16-224"
    assert len(fp["revision"]) == 40 and spec.license == "apache-2.0"
    assert set(fp["features"]) == {"pooled", "mean_tokens"}


def test_free_ram_gb_is_number_or_none():
    v = E.free_ram_gb()
    assert v is None or v > 0


# ---------------------------------------------------------------------------------------------
# Resumable embedding loop with a fake encoder
# ---------------------------------------------------------------------------------------------
class FakeEncoder:
    def __init__(self):
        self.calls = 0

    def embed(self, batch):
        self.calls += 1
        m = batch.mean(axis=(2, 3))  # (B, 3)
        pooled = np.concatenate([m, m[:, :1]], axis=1)
        return {"pooled": pooled, "mean_tokens": pooled * 2}


def _images(tmp_path, n):
    items = []
    for i in range(n):
        p = tmp_path / f"VizWiz_train_{i:08d}.jpg"
        Image.new("RGB", (64, 48), (i * 20 % 256, 100, 150)).save(p)
        items.append((p.name, p))
    return items


def test_embed_images_resumes_and_logs_failures(tmp_path):
    spec = E.encoder_spec()
    items = _images(tmp_path, 7)
    bad = tmp_path / "VizWiz_train_00000099.jpg"
    bad.write_bytes(b"not a jpeg")
    items.append((bad.name, bad))
    store = E.EmbeddingStore(tmp_path / "store", FP, E.SET_TRAIN)
    s1 = E.embed_images(items, store, FakeEncoder(), spec, batch_size=2, shard_size=2, limit=3, progress=False,
                        min_free_ram_gb=None)
    assert s1.n_embedded == 3 and s1.n_skipped_done == 0
    s2 = E.embed_images(items, store, FakeEncoder(), spec, batch_size=2, shard_size=2, progress=False,
                        min_free_ram_gb=None)
    assert s2.n_skipped_done == 3 and s2.n_embedded == 4 and s2.n_failed == 1
    names, X = store.load(["pooled"])
    assert len(names) == 7 and len(set(names)) == 7 and X.shape == (7, 4)
    assert bad.name in store.failed_names()
    s3 = E.embed_images(items, store, FakeEncoder(), spec, progress=False, min_free_ram_gb=None)  # retry corrupt
    assert s3.n_embedded == 0 and s3.n_failed == 1


def test_embed_images_stops_on_low_ram(tmp_path):
    spec = E.encoder_spec()
    items = _images(tmp_path, 4)
    store = E.EmbeddingStore(tmp_path / "store", FP, E.SET_TRAIN)
    enc = FakeEncoder()
    s = E.embed_images(items, store, enc, spec, min_free_ram_gb=1.0, ram_fn=lambda: 0.5, progress=False)
    assert s.stopped_reason and s.n_embedded == 0 and enc.calls == 0


def test_embed_images_refuses_forbidden_before_compute(tmp_path):
    spec = E.encoder_spec()
    items = _images(tmp_path, 2)
    store = E.EmbeddingStore(tmp_path / "store", FP, E.SET_TRAIN, forbidden=frozenset({items[1][0]}))
    enc = FakeEncoder()
    with pytest.raises(E.LeakageError):
        E.embed_images(items, store, enc, spec, progress=False, min_free_ram_gb=None)
    assert enc.calls == 0


# ---------------------------------------------------------------------------------------------
# Strata + subsampling
# ---------------------------------------------------------------------------------------------
def test_stratum_key_uses_rarest_flaw():
    assert E.stratum_key(True, ["FRM", "OBS", "BLR"]) == "U1|OBS"
    assert E.stratum_key(False, []) == "U0|NONE"
    assert E.stratum_key(False, None) == "U0|NONE"
    assert E.stratum_key(False, ["FRM", "BLR"]) == "U0|BLR"


def test_training_images_subsample_is_stratified_and_deterministic():
    _, _, df = synthetic_pool(n=480)
    a = E.training_images(120, 42, pool=df)
    b = E.training_images(120, 42, pool=df)
    assert len(a) == 120 and a["image"].tolist() == b["image"].tolist()
    full = E.add_strata(df)["stratum"].value_counts(normalize=True)
    sub = a["stratum"].value_counts(normalize=True)
    for s, share in full.items():
        assert abs(sub.get(s, 0.0) - share) <= 1 / 120 + 1e-9  # largest-remainder: off by < 1 item per stratum
    everything = E.training_images(0, 42, pool=df)
    assert len(everything) == 480 and everything["image"].tolist() != sorted(everything["image"])  # hashed order


# ---------------------------------------------------------------------------------------------
# Probe
# ---------------------------------------------------------------------------------------------
def test_label_matrix_and_na():
    _, _, df = synthetic_pool(n=20)
    Y = label_matrix(df, LABELS)
    assert Y.shape == (20, 8) and Y.dtype == np.int8
    df["OBS_present"] = df["OBS_present"].astype("boolean")
    df.loc[0, "OBS_present"] = pd.NA
    with pytest.raises(ValueError):
        label_matrix(df, LABELS)


def test_best_f1_threshold_hand_example():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.35, 0.8])
    thr, f1 = best_f1_threshold(y, p)
    # thr 0.35 -> predicted {0.4, 0.35, 0.8}: P = 2/3, R = 1, F1 = 0.8 (best)
    assert thr == pytest.approx(0.35) and f1 == pytest.approx(0.8)
    m = label_metrics(y, p, thr)
    assert m["f1@thr"] == pytest.approx(0.8) and m["auroc"] == pytest.approx(0.75)


def test_cv_select_C_prefers_smaller_C_on_ties():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(120, 5))
    y = (X[:, 0] > 0).astype(int)  # trivially separable: every C reaches AUROC ~1
    sel = cv_select_C(X, y, FAST)
    assert sel["best_C"] in FAST.C_grid and len(sel["oof"]) == 120
    assert set(sel["cv_scores"]) == {str(c) for c in sorted(FAST.C_grid)}


def test_holdout_split_is_deterministic_and_stratified():
    names, _, df = synthetic_pool(n=200)
    strata = E.add_strata(df)["stratum"].tolist()
    h1 = holdout_split(names, strata, 0.25, 42)
    h2 = holdout_split(names, strata, 0.25, 42)
    assert np.array_equal(h1, h2) and h1.sum() == 50


def test_train_and_evaluate_learns_planted_signal(tmp_path):
    names, X, df = synthetic_pool()
    probe, report, oof = train_and_evaluate(names, X, df, FAST, excluded={"VizWiz_val_00000001.jpg"})
    assert report["n_train"] + report["n_holdout"] == len(names)
    for lab in FAST.labels:
        assert report["per_label"][lab]["auroc"] > 0.8, lab
        assert 0.0 < report["per_label"][lab]["threshold"] < 1.0
    assert report["per_label"]["OTH"]["role"].startswith("aux")
    assert set(probe.thresholds) == set(LABELS)
    assert oof is not None and len(oof) == len(names) and "p_unrecognizable" in oof
    P = probe.predict_proba(X[:5])
    path = probe.save(tmp_path / "p.joblib")
    again = QualityProbe.load(path)
    assert np.allclose(again.predict_proba(X[:5]), P)
    fr = again.proba_frame(names[:3], X[:3])
    assert list(fr.columns[:2]) == ["image", "question_id"] and fr["question_id"][0] == "VizWiz_train_00000000"
    json.dumps(report, default=float)  # aggregate report is JSON-serialisable


def test_training_refuses_eval_dev_images():
    names, X, df = synthetic_pool(n=60)
    with pytest.raises(E.LeakageError):
        train_and_evaluate(names, X, df, FAST, excluded={names[3]})
    with pytest.raises(E.LeakageError):
        assert_no_leak(["x.jpg"], {"x.jpg"})


def test_probe_settings_from_repo_config():
    s = ProbeSettings.from_config()
    assert s.labels == ("unrecognizable", "BLR", "FRM", "OBS", "DRK", "BRT", "ROT")
    assert s.aux_labels == ("OTH",) and s.class_weight == "balanced" and s.seed == 42


@pytest.mark.parametrize("module", ["src.probe", "src.router"])
def test_module_entry_point_delegates_to_importable_module(module, monkeypatch):
    """`python -m src.probe|src.router` must run the *imported* module's main().

    Otherwise objects saved from the CLI (QualityProbe, LearnedGate) are pickled as `__main__.<Class>`
    and cannot be loaded from any other entry point (regression: `src.router tune` failed to load the
    probe trained by `python -m src.probe train`).
    """
    import importlib
    import runpy
    import warnings

    mod = importlib.import_module(module)
    called = []
    monkeypatch.setattr(mod, "main", lambda argv=None: called.append(True) or 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # runpy: module already in sys.modules
        with pytest.raises(SystemExit) as exc:
            runpy.run_module(module, run_name="__main__")
    assert called == [True] and exc.value.code == 0
