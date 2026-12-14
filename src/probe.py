"""Multi-label linear probe on frozen image embeddings (Track F, Sprint 3).

Labels (``configs/router.yaml`` -> ``probe.labels``): ``unrecognizable`` + the 6 actionable flaws
``BLR, FRM, OBS, DRK, BRT, ROT`` (the plan's "unrecognizable + 6 flaws"). ``OTH`` is trained as an auxiliary,
report-only head (0.8% prevalence, heterogeneous free-text reasons, no concrete retake action) and is never
used for routing or guidance.

Targets: the dataset's own rule, present = at least 2 of 5 crowd votes (``src.data.add_present_labels``).

Design (one independent binary logistic regression per label = "binary relevance"):
* ``StandardScaler`` -> ``LogisticRegression(lbfgs, L2, class_weight="balanced")``; fixed seed.
* ``C`` chosen per label by stratified K-fold CV (``cv_metric``, default ROC AUC) on the probe's TRAINING part
  only; ties -> the smaller C (stronger regularisation).
* Decision threshold per label = the one maximising F1 on the out-of-fold (OOF) CV predictions at the chosen C.
* Reported metrics (AUROC, average precision, F1 at the OOF threshold, F1 at 0.5) come from a stratified
  HELD-OUT part of the training pool (``holdout_fraction``). Eval/dev images are never touched: they are not in
  the pool (``src.data.probe_training_pool``), and ``assert_no_leak`` re-checks the image names.
* The saved probe is refit on the whole stored pool with the chosen C; its thresholds come from a fresh OOF pass.

Outputs: ``results/probe/probe_<encoder>_<features>.joblib`` and ``metrics_<encoder>_<features>.json``
(aggregate numbers only). Per-image probabilities (OOF on the pool; eval/dev predictions) go OUTSIDE the repo
to ``VIZWIZ_ROOT/embeddings/<encoder>/predictions/``.

CLI::

    uv run python -m src.probe train                 # train + held-out report on the stored train_pool embeddings
    uv run python -m src.probe predict               # P(label) for the eval/dev images -> predictions/eval_dev_probs.csv
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.spend import repo_root

log = logging.getLogger("probe")

UNREC = "unrecognizable"
PROB_PREFIX = "p_"


# =============================================================================================
# Settings and labels
# =============================================================================================
@dataclass(frozen=True)
class ProbeSettings:
    labels: tuple[str, ...] = (UNREC, "BLR", "FRM", "OBS", "DRK", "BRT", "ROT")
    aux_labels: tuple[str, ...] = ("OTH",)
    features: tuple[str, ...] = ("pooled",)
    C_grid: tuple[float, ...] = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
    cv_folds: int = 5
    cv_metric: str = "roc_auc"
    class_weight: str | None = "balanced"
    max_iter: int = 3000
    holdout_fraction: float = 0.2
    seed: int = 42

    @property
    def all_labels(self) -> tuple[str, ...]:
        return tuple(self.labels) + tuple(self.aux_labels)

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any] | None = None) -> "ProbeSettings":
        if cfg is None:
            from src.embeddings import load_router_config

            cfg = load_router_config()
        p = dict(cfg["probe"])
        return cls(
            labels=tuple(p["labels"]),
            aux_labels=tuple(p.get("aux_labels") or ()),
            features=tuple(p.get("features") or ("pooled",)),
            C_grid=tuple(float(c) for c in p["C_grid"]),
            cv_folds=int(p.get("cv_folds", 5)),
            cv_metric=str(p.get("cv_metric", "roc_auc")),
            class_weight=p.get("class_weight", "balanced"),
            max_iter=int(p.get("max_iter", 3000)),
            holdout_fraction=float(p.get("holdout_fraction", 0.2)),
            seed=int(p.get("seed", 42)),
        )


def label_column(label: str) -> str:
    """Column of ``src.data.add_present_labels`` holding the binary target of ``label``."""
    return UNREC if label == UNREC else f"{label}_present"


def label_matrix(df: pd.DataFrame, labels: Sequence[str]) -> np.ndarray:
    """(n, L) int8 targets from a frame with ``add_present_labels`` columns (NA -> error)."""
    cols = [label_column(lab) for lab in labels]
    sub = df[cols]
    if sub.isna().any().any():
        raise ValueError("labels contain NA (unlabelled images must be removed first)")
    return sub.astype(bool).to_numpy(dtype=np.int8)


def assert_no_leak(names: Iterable[str], excluded: Iterable[str]) -> None:
    """Raise if any training image is an eval/dev image."""
    bad = sorted(set(names) & set(excluded))
    if bad:
        from src.embeddings import LeakageError

        raise LeakageError(f"{len(bad)} eval/dev images in the probe training data, e.g. {bad[:3]}")


# =============================================================================================
# Fitting helpers
# =============================================================================================
def make_lr(C: float, settings: ProbeSettings):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    return Pipeline([
        ("scale", StandardScaler()),
        ("lr", LogisticRegression(C=float(C), class_weight=settings.class_weight, max_iter=settings.max_iter,
                                  solver="lbfgs", random_state=settings.seed)),
    ])


def _score(metric: str, y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score, roc_auc_score

    if len(np.unique(y)) < 2:
        return float("nan")
    if metric == "roc_auc":
        return float(roc_auc_score(y, p))
    if metric == "average_precision":
        return float(average_precision_score(y, p))
    raise ValueError(f"unknown cv_metric {metric!r}")


def _n_folds(y: np.ndarray, wanted: int) -> int:
    n_min = int(min(np.sum(y == 1), np.sum(y == 0)))
    if n_min < 2:
        raise ValueError(f"need >= 2 positives and negatives for CV, got min class count {n_min}")
    return max(2, min(int(wanted), n_min))


def cv_select_C(X: np.ndarray, y: np.ndarray, settings: ProbeSettings,
                C_grid: Sequence[float] | None = None) -> dict[str, Any]:
    """Stratified K-fold over ``C_grid``: best C (ties -> smaller C), per-C mean score, OOF probabilities."""
    from sklearn.model_selection import StratifiedKFold

    grid = sorted(float(c) for c in (C_grid or settings.C_grid))
    skf = StratifiedKFold(n_splits=_n_folds(y, settings.cv_folds), shuffle=True, random_state=settings.seed)
    folds = list(skf.split(X, y))
    scores: dict[float, float] = {}
    oofs: dict[float, np.ndarray] = {}
    for C in grid:
        oof = np.zeros(len(y), dtype=np.float64)
        fold_scores = []
        for tr, te in folds:
            m = make_lr(C, settings).fit(X[tr], y[tr])
            p = m.predict_proba(X[te])[:, 1]
            oof[te] = p
            fold_scores.append(_score(settings.cv_metric, y[te], p))
        scores[C] = float(np.nanmean(fold_scores))
        oofs[C] = oof
    best = max(grid, key=lambda c: (round(scores[c], 4), -c))  # 4-decimal tie -> smaller C
    return {"best_C": best, "cv_scores": {str(c): scores[c] for c in grid}, "oof": oofs[best],
            "n_folds": len(folds)}


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Threshold maximising F1 of ``p >= thr`` (ties -> higher threshold). Returns (thr, f1)."""
    from sklearn.metrics import precision_recall_curve

    if y.sum() == 0:
        return 1.0, float("nan")
    prec, rec, thr = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
    best = np.flatnonzero(f1 >= f1.max() - 1e-12)[-1]
    return float(thr[best]), float(f1[best])


def label_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float]:
    """AUROC, AP, and F1/precision/recall at ``threshold`` and at 0.5 for one label."""
    from sklearn.metrics import f1_score, precision_score, recall_score

    out: dict[str, float] = {
        "n": float(len(y)),
        "n_pos": float(y.sum()),
        "prevalence": float(y.mean()) if len(y) else float("nan"),
        "auroc": _score("roc_auc", y, p),
        "average_precision": _score("average_precision", y, p),
        "threshold": float(threshold),
    }
    for tag, t in (("thr", threshold), ("0.5", 0.5)):
        pred = (p >= t).astype(int)
        out[f"f1@{tag}"] = float(f1_score(y, pred, zero_division=0))
        out[f"precision@{tag}"] = float(precision_score(y, pred, zero_division=0))
        out[f"recall@{tag}"] = float(recall_score(y, pred, zero_division=0))
    return out


# =============================================================================================
# The probe
# =============================================================================================
@dataclass
class QualityProbe:
    labels: list[str]
    features: list[str]
    models: dict[str, Any]
    thresholds: dict[str, float]
    C: dict[str, float]
    meta: dict[str, Any] = field(default_factory=dict)

    def predict_proba(self, X: np.ndarray, labels: Sequence[str] | None = None) -> np.ndarray:
        labs = list(labels or self.labels)
        return np.column_stack([self.models[lab].predict_proba(X)[:, 1] for lab in labs])

    def predict(self, X: np.ndarray, labels: Sequence[str] | None = None) -> np.ndarray:
        labs = list(labels or self.labels)
        P = self.predict_proba(X, labs)
        return P >= np.array([self.thresholds[lab] for lab in labs])

    def proba_frame(self, names: Sequence[str], X: np.ndarray) -> pd.DataFrame:
        P = self.predict_proba(X)
        df = pd.DataFrame(P, columns=[PROB_PREFIX + lab for lab in self.labels])
        df.insert(0, "question_id", [Path(n).stem for n in names])
        df.insert(0, "image", list(names))
        return df

    def save(self, path: str | Path) -> Path:
        import joblib

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path: str | Path) -> "QualityProbe":
        import joblib

        obj = joblib.load(path)
        if not isinstance(obj, QualityProbe):
            raise TypeError(f"{path} does not contain a QualityProbe")
        return obj


def fit_probe(X: np.ndarray, Y: np.ndarray, labels: Sequence[str], settings: ProbeSettings,
              *, fixed_C: Mapping[str, float] | None = None) -> tuple[QualityProbe, dict[str, Any]]:
    """Fit one LR per label (C by CV unless ``fixed_C``), thresholds from OOF F1. Returns (probe, cv report)."""
    models, thresholds, Cs, report = {}, {}, {}, {}
    for j, lab in enumerate(labels):
        y = Y[:, j].astype(int)
        t0 = time.perf_counter()
        grid = [fixed_C[lab]] if fixed_C and lab in fixed_C else None
        sel = cv_select_C(X, y, settings, grid)
        thr, oof_f1 = best_f1_threshold(y, sel["oof"])
        models[lab] = make_lr(sel["best_C"], settings).fit(X, y)
        thresholds[lab], Cs[lab] = thr, sel["best_C"]
        report[lab] = {
            "C": sel["best_C"], "cv_scores": sel["cv_scores"], "cv_metric": settings.cv_metric,
            "n_folds": sel["n_folds"], "oof_auroc": _score("roc_auc", y, sel["oof"]),
            "oof_f1_at_threshold": oof_f1, "threshold": thr, "seconds": round(time.perf_counter() - t0, 2),
        }
        report[lab]["_oof"] = sel["oof"]
        log.info("probe %s: C=%s cv=%s thr=%.3f (%.1fs)", lab, sel["best_C"], sel["cv_scores"], thr,
                 report[lab]["seconds"])
    return QualityProbe(list(labels), list(settings.features), models, thresholds, Cs), report


def holdout_split(names: Sequence[str], strata: Sequence[str], fraction: float, seed: int) -> np.ndarray:
    """Boolean mask of the held-out rows: stratified, deterministic (sha256 order, as the experiment splits)."""
    from src import data

    n_hold = int(round(fraction * len(names)))
    hold = set(data.stratified_sample(list(names), list(strata), n_hold, seed, "probe_holdout"))
    return np.array([n in hold for n in names])


def train_and_evaluate(
    names: Sequence[str],
    X: np.ndarray,
    labels_df: pd.DataFrame,
    settings: ProbeSettings,
    *,
    excluded: Iterable[str],
    refit: bool = True,
) -> tuple[QualityProbe, dict[str, Any], pd.DataFrame | None]:
    """Train on the pool's training part, report on its held-out part, optionally refit on everything.

    ``labels_df``: ``probe_training_pool()`` rows (must contain every name). Returns
    (final probe, report, OOF probability frame of the refit on the whole pool or None).
    """
    from src.embeddings import stratum_key

    names = list(names)
    assert_no_leak(names, excluded)
    lab = labels_df.set_index("image").loc[names]
    labels = list(settings.all_labels)
    Y = label_matrix(lab, labels)
    strata = [stratum_key(bool(u), f) for u, f in zip(lab["unrecognizable"], lab["flaws_present"])]
    hold = holdout_split(names, strata, settings.holdout_fraction, settings.seed)
    tr = ~hold
    # A label needs >= 2 positives and negatives in BOTH parts (CV + held-out AUROC). Never binding on the real
    # pool (rarest main label OBS: 1,068 positives); only tiny smoke-test subsets hit it.
    skipped = {}
    for j, name in enumerate(list(labels)):
        counts = [int(Y[tr, j].sum()), int((1 - Y[tr, j]).sum()), int(Y[hold, j].sum()), int((1 - Y[hold, j]).sum())]
        if min(counts) < 2:
            skipped[name] = f"too few positives/negatives (train pos/neg, holdout pos/neg = {counts})"
    if skipped:
        log.warning("skipping labels %s", skipped)
        keep = [j for j, name in enumerate(labels) if name not in skipped]
        labels, Y = [labels[j] for j in keep], Y[:, keep]

    t0 = time.perf_counter()
    probe_tr, cv_rep = fit_probe(X[tr], Y[tr], labels, settings)
    P_hold = probe_tr.predict_proba(X[hold], labels)
    per_label = {}
    for j, name in enumerate(labels):
        m = label_metrics(Y[hold, j], P_hold[:, j], probe_tr.thresholds[name])
        cv = {k: v for k, v in cv_rep[name].items() if not k.startswith("_")}
        per_label[name] = {**m, "C": cv["C"], "cv_scores": cv["cv_scores"], "oof_auroc_train": cv["oof_auroc"],
                           "role": "main" if name in settings.labels else "aux (report only)"}
    main = [lab_ for lab_ in settings.labels if lab_ not in skipped]
    report: dict[str, Any] = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "settings": {k: (list(v) if isinstance(v, tuple) else v) for k, v in settings.__dict__.items()},
        "n_stored": len(names),
        "n_train": int(tr.sum()),
        "n_holdout": int(hold.sum()),
        "holdout": "stratified (U x rarest flaw) split of the TRAINING POOL; eval/dev never used",
        "per_label": per_label,
        "skipped_labels": skipped,
        "complete": not any(x in skipped for x in settings.labels),
        "macro_auroc_main": float(np.nanmean([per_label[x]["auroc"] for x in main])),
        "macro_f1_main_at_threshold": float(np.nanmean([per_label[x]["f1@thr"] for x in main])),
        "seconds_train_eval": round(time.perf_counter() - t0, 1),
    }
    final, oof_df = probe_tr, None
    if refit:
        t1 = time.perf_counter()
        final, rep_all = fit_probe(X, Y, labels, settings, fixed_C=probe_tr.C)
        oof_df = pd.DataFrame({PROB_PREFIX + name: rep_all[name]["_oof"] for name in labels})
        oof_df.insert(0, "question_id", [Path(n).stem for n in names])
        oof_df.insert(0, "image", names)
        report["final_model"] = {
            "fit_on": "all stored training-pool embeddings (train + held-out parts)",
            "n": len(names), "C": final.C, "thresholds": final.thresholds,
            "oof_auroc": {name: rep_all[name]["oof_auroc"] for name in labels},
            "seconds": round(time.perf_counter() - t1, 1),
        }
    else:
        report["final_model"] = {"fit_on": "training part only (--no-refit)", "n": int(tr.sum()),
                                 "C": final.C, "thresholds": final.thresholds}
    return final, report, oof_df


# =============================================================================================
# Files
# =============================================================================================
def feature_tag(features: Sequence[str]) -> str:
    return "+".join(features)


def probe_paths(cfg: Mapping[str, Any] | None = None, features: Sequence[str] | None = None) -> dict[str, Path]:
    from src.embeddings import load_router_config, predictions_dir

    cfg = cfg or load_router_config()
    enc = cfg["encoder"]["name"]
    tag = feature_tag(features or cfg["probe"]["features"])
    out = repo_root() / cfg["probe"]["out_dir"]
    pred = predictions_dir(cfg)
    return {
        "probe": out / f"probe_{enc}_{tag}.joblib",
        "metrics": out / f"metrics_{enc}_{tag}.json",
        "oof": pred / f"train_pool_oof_{tag}.csv",
        "eval_dev": pred / f"eval_dev_probs_{tag}.csv",
    }


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def clean(x: Any) -> Any:  # NaN -> null (valid JSON)
        if isinstance(x, float) and math.isnan(x):
            return None
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, list):
            return [clean(v) for v in x]
        return x

    path.write_text(json.dumps(clean(obj), indent=2, default=_json_default), encoding="utf-8")


# =============================================================================================
# CLI
# =============================================================================================
def _setup_logging() -> None:
    from src.runner import setup_logging

    setup_logging("probe")


def cmd_train(args: argparse.Namespace) -> int:
    from src import data
    from src.embeddings import SET_TRAIN, load_router_config, load_set

    cfg = load_router_config()
    settings = ProbeSettings.from_config(cfg)
    if args.features:
        settings = ProbeSettings(**{**settings.__dict__, "features": tuple(args.features)})
    excluded = data.excluded_images()
    pool = data.probe_training_pool()
    names, X = load_set(SET_TRAIN, settings.features, cfg, excluded=excluded)
    pool_names = set(pool["image"])
    keep = [i for i, n in enumerate(names) if n in pool_names]
    names, X = [names[i] for i in keep], X[keep]
    if args.max_n and len(names) > args.max_n:
        names, X = names[: args.max_n], X[: args.max_n]
    if len(names) < 20:
        print(f"Only {len(names)} training embeddings stored; run scripts/embed.py first.", file=sys.stderr)
        return 2
    print(f"training on {len(names)} stored train_pool embeddings (pool has {len(pool)} images); "
          f"features={settings.features}")
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=args.threads):  # shared machine: cap BLAS/OpenMP threads
        probe, report, oof = train_and_evaluate(names, X, pool, settings, excluded=excluded,
                                                refit=not args.no_refit)
    spec_cfg = cfg["encoder"]
    report["encoder"] = {k: spec_cfg[k] for k in ("name", "hf_repo", "revision", "license")}
    report["n_pool_total"] = len(pool)
    report["subset_note"] = (
        "full training pool" if len(names) == len(pool)
        else f"subset: the {len(names)} of {len(pool)} training-pool images whose embeddings are stored"
    )
    import sklearn

    report["versions"] = {"sklearn": sklearn.__version__, "numpy": np.__version__}
    probe.meta = {"encoder": report["encoder"], "features": list(settings.features), "n_train": len(names),
                  "created": report["created"], "sklearn": sklearn.__version__}
    paths = probe_paths(cfg, settings.features)
    if args.out_dir:  # smoke tests: write everything to a scratch directory instead
        out = Path(args.out_dir)
        paths = {k: out / v.name for k, v in paths.items()}
        report["smoke_test"] = True
    probe.save(paths["probe"])
    write_json(paths["metrics"], report)
    if oof is not None:
        paths["oof"].parent.mkdir(parents=True, exist_ok=True)
        oof.to_csv(paths["oof"], index=False)
    print_report(report)
    print(f"saved {paths['probe']}\n      {paths['metrics']}" + (f"\n      {paths['oof']}" if oof is not None else ""))
    return 0


def print_report(report: Mapping[str, Any]) -> None:
    print(f"\nHeld-out split of the training pool: n_train={report['n_train']} n_holdout={report['n_holdout']}")
    print(f"{'label':<16}{'role':<8}{'n_pos':>7}{'prev':>7}{'AUROC':>8}{'AP':>7}{'thr':>7}{'F1@thr':>8}{'F1@.5':>7}{'C':>8}")
    for lab, m in report["per_label"].items():
        role = "main" if m["role"] == "main" else "aux"
        print(f"{lab:<16}{role:<8}{m['n_pos']:>7.0f}{m['prevalence']:>7.3f}{m['auroc']:>8.3f}"
              f"{m['average_precision']:>7.3f}{m['threshold']:>7.3f}{m['f1@thr']:>8.3f}{m['f1@0.5']:>7.3f}{m['C']:>8g}")
    print(f"macro AUROC (main labels) = {report['macro_auroc_main']:.3f}; "
          f"macro F1@thr = {report['macro_f1_main_at_threshold']:.3f}")


def cmd_predict(args: argparse.Namespace) -> int:
    from src.embeddings import SET_EVALDEV, load_router_config, load_set

    cfg = load_router_config()
    feats = args.features or cfg["probe"]["features"]
    paths = probe_paths(cfg, feats)
    probe = QualityProbe.load(paths["probe"])
    names, X = load_set(SET_EVALDEV, probe.features, cfg)
    if not names:
        print("no eval_dev embeddings stored; run scripts/embed.py --set eval_dev", file=sys.stderr)
        return 2
    df = probe.proba_frame(names, X)
    paths["eval_dev"].parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(paths["eval_dev"], index=False)
    print(f"wrote probabilities for {len(df)} eval/dev images -> {paths['eval_dev']}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Quality-flaw linear probe (Track F)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train on stored train_pool embeddings; held-out report")
    t.add_argument("--features", nargs="+", help="override probe.features, e.g. pooled mean_tokens")
    t.add_argument("--no-refit", action="store_true", help="keep the training-part model (skip the full refit)")
    t.add_argument("--max-n", type=int, help="use only the first N stored embeddings (debug)")
    t.add_argument("--threads", type=int, default=2, help="BLAS/OpenMP thread cap (default 2)")
    t.add_argument("--out-dir", help="write probe/metrics/OOF here instead (smoke tests; not results)")
    p = sub.add_parser("predict", help="probabilities for the stored eval_dev embeddings")
    p.add_argument("--features", nargs="+")
    args = ap.parse_args(argv)
    _setup_logging()
    return {"train": cmd_train, "predict": cmd_predict}[args.cmd](args)


if __name__ == "__main__":
    # Delegate to the importable module: run as `python -m src.probe`, this file is `__main__`, and a
    # QualityProbe saved from here would be pickled as `__main__.QualityProbe`, which no other entry
    # point (e.g. `python -m src.router`) can unpickle.
    from src.probe import main as _main  # noqa: PLW0406 (intentional, see comment above)

    raise SystemExit(_main())
