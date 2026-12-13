"""VizWiz-VQA + VizWiz-QualityIssues data access (Track A).

Everything here works from the annotation JSON files alone; images are only
referenced by path (``image_path``) and never opened.

Sources (see ``scripts/download.md`` for URLs, sizes and checksums):

* VizWiz-VQA (Gurari et al., CVPR 2018), 2023-01-10 annotation release
  ``Annotations.zip`` -> ``<root>/annotations/vqa/{train,val,test}.json``.
  Each entry: ``image``, ``question``, ``answers`` (10 x ``{answer, answer_confidence}``),
  ``answer_type``, ``answerable`` (0/1). The test split only has ``image`` and ``question``.
* VizWiz-QualityIssues (Chiu, Zhao & Gurari, CVPR 2020) challenge annotations
  ``image_quality/annotations.zip`` -> ``<root>/annotations/quality/{train,val,test}.json``.
  Each entry: ``image``, ``unrecognizable`` (votes 0-5), ``flaws`` = votes 0-5 for
  ``NON, BLR, BRT, DRK, OBS, FRM, ROT, OTH``. The test split only has ``image``.

"Present" rule (the dataset's own definition, threshold = 2 of 5 crowd votes):

* Paper, Sec. 3.1 "Crowdsourcing Labels": "we recruited five crowdworkers to label each
  image. We deemed a label as valid only if at least two crowdworkers chose that label."
* Official API (github.com/chiutaiyin/VizWiz-QualityIssues, ``api/load_annotations.ipynb``):
  ``THRESHOLD = 2``; ``flaws >= THRESHOLD``; ``recognizable = 1 - (unrecognizable >= THRESHOLD)``.

Run ``uv run python -m src.data --stats`` to print join coverage and the dataset-card tables.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
PATHS_YAML = REPO_ROOT / "configs" / "paths.yaml"

SPLITS: tuple[str, ...] = ("train", "val", "test")
# The 7 scored flaw categories (docs/CONTRACTS.md) + NON ("no flaw") as an 8th crowd option.
FLAW_CODES: tuple[str, ...] = ("BLR", "FRM", "OBS", "DRK", "BRT", "ROT", "OTH")
QUALITY_CODES: tuple[str, ...] = FLAW_CODES + ("NON",)
FLAW_NAMES: dict[str, str] = {
    "BLR": "blur",
    "FRM": "framing (parts of necessary items missing)",
    "OBS": "obstruction (finger / unintended object)",
    "DRK": "too dark",
    "BRT": "too bright",
    "ROT": "needs rotation",
    "OTH": "other",
    "NON": "no quality issue",
}
#: A label is "present" when at least this many of the 5 crowd workers chose it
#: (Chiu et al. 2020, Sec. 3.1; official API ``THRESHOLD = 2``).
PRESENT_THRESHOLD = 2
#: Five crowd workers per image (QualityIssues web page: "number of votes, out of five crowd
#: workers"; paper Sec. 3.1). The per-worker CSV also has exactly 5 rows per image.
N_RATERS = 5
N_VQA_ANSWERS = 10

QUESTION_TYPES: tuple[str, ...] = ("reading_text", "identify_object", "color", "other")
SPLIT_NAMES: tuple[str, ...] = ("eval", "dev", "pilot", "eval_500", "ablation_200", "ablation_100")
STRATA: tuple[str, ...] = ("ans_flaw", "ans_noflaw", "unans_flaw", "unans_noflaw")

_QID_RE = re.compile(r"^VizWiz_(train|val|test)_(\d+)$")


# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------
def load_paths_config(path: str | Path = PATHS_YAML) -> dict[str, Any]:
    """Parse configs/paths.yaml (fresh dict on every call; safe to mutate)."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=4)
def _cached_config(path: str) -> dict[str, Any]:
    # Internal read-only cache: image_path() is called once per item, so avoid re-parsing YAML.
    return load_paths_config(path)


def _layout() -> dict[str, str]:
    return _cached_config(str(PATHS_YAML))["layout"]


def data_root(root: str | Path | None = None) -> Path:
    """Data root: explicit ``root`` > env ``VIZWIZ_ROOT`` > ``data_root`` in configs/paths.yaml."""
    if root is not None:
        return Path(root)
    env = os.environ.get("VIZWIZ_ROOT")
    if env:
        return Path(env)
    return Path(_cached_config(str(PATHS_YAML))["data_root"])


def layout_path(key: str, root: str | Path | None = None) -> Path:
    """``data_root / layout[key]`` (keys from configs/paths.yaml, e.g. ``annotations_vqa``)."""
    layout = _layout()
    if key not in layout:
        raise KeyError(f"unknown layout key {key!r}; known: {sorted(layout)}")
    return data_root(root) / layout[key]


def splits_dir() -> Path:
    """Directory with the committed split files (``data/splits`` in the repo)."""
    return REPO_ROOT / load_paths_config()["splits_dir"]


# --------------------------------------------------------------------------------------
# Identifiers
# --------------------------------------------------------------------------------------
def question_id_from_image(image: str) -> str:
    """``VizWiz_val_00000123.jpg`` -> ``VizWiz_val_00000123`` (one question per image)."""
    return Path(image).stem


def split_of(question_id: str) -> str:
    """Split encoded in a VizWiz id or file name (``train`` / ``val`` / ``test``)."""
    m = _QID_RE.match(question_id_from_image(question_id))
    if not m:
        raise ValueError(f"not a VizWiz id: {question_id!r}")
    return m.group(1)


def image_path(question_id: str, root: str | Path | None = None) -> Path:
    """Path of the ORIGINAL image under the data root, e.g. ``<root>/images/val/VizWiz_val_00000123.jpg``.

    Does not check that the file exists (images are extracted separately).
    """
    qid = question_id_from_image(question_id)
    split = split_of(qid)
    rel = _layout().get(f"images_{split}", f"images/{split}")
    return data_root(root) / rel / f"{qid}.jpg"


def _check_split(split: str) -> None:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")


def _read_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download/extract the annotations first: see scripts/download.md "
            f"(or set VIZWIZ_ROOT)."
        )
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------------------
# VizWiz-VQA
# --------------------------------------------------------------------------------------
VQA_COLUMNS = [
    "question_id",
    "image",
    "question",
    "answers",
    "answer_confidences",
    "answerable",
    "answer_type",
    "split",
]


def load_vqa(split: str, root: str | Path | None = None) -> pd.DataFrame:
    """One row per visual question.

    Columns: ``question_id, image, question, answers (list[str], 10), answer_confidences
    (list[str] of yes/maybe/no), answerable (bool), answer_type, split``.
    For ``test`` (labels hidden) ``answers``/``answer_confidences`` are empty lists,
    ``answerable`` is NA (nullable boolean) and ``answer_type`` is None.
    """
    _check_split(split)
    raw = _read_json(layout_path("annotations_vqa", root) / f"{split}.json")
    rows = []
    for e in raw:
        answers = e.get("answers") or []
        if answers and len(answers) != N_VQA_ANSWERS:
            raise ValueError(f"{e['image']}: expected {N_VQA_ANSWERS} answers, got {len(answers)}")
        answerable = e.get("answerable")
        rows.append(
            {
                "question_id": question_id_from_image(e["image"]),
                "image": e["image"],
                "question": e["question"],
                "answers": [a["answer"] for a in answers],
                "answer_confidences": [a["answer_confidence"] for a in answers],
                "answerable": pd.NA if answerable is None else bool(answerable),
                "answer_type": e.get("answer_type"),
                "split": split,
            }
        )
    df = pd.DataFrame(rows, columns=VQA_COLUMNS)
    if split == "test":
        df["answerable"] = df["answerable"].astype("boolean")
    else:
        df["answerable"] = df["answerable"].astype(bool)
    if df["question_id"].duplicated().any():
        raise ValueError(f"duplicate images in VQA {split}")
    return df


# --------------------------------------------------------------------------------------
# VizWiz-QualityIssues
# --------------------------------------------------------------------------------------
def vote_column(code: str) -> str:
    return f"{code}_votes"


QUALITY_COLUMNS = (
    ["image", "split", "unrecognizable_votes"] + [vote_column(c) for c in QUALITY_CODES] + ["n_raters"]
)


def load_quality(
    splits: str | Sequence[str] = SPLITS, root: str | Path | None = None
) -> pd.DataFrame:
    """One row per image of VizWiz-QualityIssues (vote counts, out of ``N_RATERS`` = 5).

    Columns: ``image, split, unrecognizable_votes, BLR_votes, FRM_votes, OBS_votes, DRK_votes,
    BRT_votes, ROT_votes, OTH_votes, NON_votes, n_raters`` (nullable Int64; NA for the
    ``test`` split, whose labels are hidden in the challenge JSON).
    Use :func:`add_present_labels` for binary labels.
    """
    if isinstance(splits, str):
        splits = (splits,)
    rows = []
    for split in splits:
        _check_split(split)
        for e in _read_json(layout_path("annotations_quality", root) / f"{split}.json"):
            flaws = e.get("flaws")
            row: dict[str, Any] = {"image": e["image"], "split": split}
            if flaws is None:
                row["unrecognizable_votes"] = pd.NA
                row.update({vote_column(c): pd.NA for c in QUALITY_CODES})
                row["n_raters"] = pd.NA
            else:
                unknown = set(flaws) - set(QUALITY_CODES)
                missing = set(QUALITY_CODES) - set(flaws)
                if unknown or missing:
                    raise ValueError(f"{e['image']}: unexpected flaw keys (+{unknown} -{missing})")
                row["unrecognizable_votes"] = e["unrecognizable"]
                row.update({vote_column(c): flaws[c] for c in QUALITY_CODES})
                row["n_raters"] = N_RATERS
            rows.append(row)
    df = pd.DataFrame(rows, columns=QUALITY_COLUMNS)
    int_cols = ["unrecognizable_votes"] + [vote_column(c) for c in QUALITY_CODES] + ["n_raters"]
    for c in int_cols:
        df[c] = df[c].astype("Int64")
    votes = df[int_cols[:-1]]
    if ((votes < 0) | (votes > N_RATERS)).any().any():
        raise ValueError(f"vote counts outside [0, {N_RATERS}]")
    if df["image"].duplicated().any():
        raise ValueError("duplicate images in QualityIssues annotations")
    return df


def add_present_labels(df: pd.DataFrame, threshold: int = PRESENT_THRESHOLD) -> pd.DataFrame:
    """Return a copy with binary labels derived from the vote counts.

    Adds ``<CODE>_present`` (nullable boolean, for the 7 flaws and NON), ``unrecognizable``
    (``unrecognizable_votes >= threshold``), ``has_flaw`` (any of the 7 flaw codes present;
    NON is not a flaw) and ``flaws_present`` (list of present flaw codes, in ``FLAW_CODES``
    order). Rows without labels (QualityIssues test) get NA / None.
    """
    out = df.copy()
    labelled = out["unrecognizable_votes"].notna().to_numpy()
    for code in QUALITY_CODES:
        out[f"{code}_present"] = (out[vote_column(code)] >= threshold).astype("boolean")
    out["unrecognizable"] = (out["unrecognizable_votes"] >= threshold).astype("boolean")
    flaw_matrix = out[[f"{c}_present" for c in FLAW_CODES]].fillna(False).to_numpy(dtype=bool)
    has_flaw = pd.array(flaw_matrix.any(axis=1), dtype="boolean")
    has_flaw[~labelled] = pd.NA
    out["has_flaw"] = has_flaw
    out["flaws_present"] = [
        [c for c, p in zip(FLAW_CODES, row) if p] if ok else None
        for row, ok in zip(flaw_matrix, labelled)
    ]
    return out


def load_joined(
    split: str = "val",
    how: str = "inner",
    threshold: int = PRESENT_THRESHOLD,
    root: str | Path | None = None,
) -> pd.DataFrame:
    """VQA rows joined with QualityIssues labels (same split) on ``image``.

    ``how="inner"`` (default) keeps only questions whose image has quality labels;
    ``how="left"`` keeps every VQA row (quality columns NA when missing).
    Always adds ``has_quality`` and the binary labels of :func:`add_present_labels`.
    Note: VQA-train images ``VizWiz_train_00023431..00023953`` (privacy-obfuscated) have no
    quality labels; every VQA-val and VQA-test image is in QualityIssues val / test.
    """
    if how not in ("inner", "left"):
        raise ValueError("how must be 'inner' or 'left'")
    vqa = load_vqa(split, root)
    q = load_quality((split,), root).drop(columns=["split"])
    q["has_quality"] = q["unrecognizable_votes"].notna()
    joined = vqa.merge(q, on="image", how=how, validate="one_to_one")
    joined["has_quality"] = joined["has_quality"].fillna(False).astype(bool)
    return add_present_labels(joined, threshold).reset_index(drop=True)


def stratum_of(answerable: bool, has_flaw: bool) -> str:
    """Stratum used for the splits: answerable x has_flaw (>=2 votes on any of the 7 flaws)."""
    return f"{'ans' if answerable else 'unans'}_{'flaw' if has_flaw else 'noflaw'}"


def add_strata(joined: pd.DataFrame) -> pd.DataFrame:
    out = joined.copy()
    out["stratum"] = [stratum_of(bool(a), bool(f)) for a, f in zip(out["answerable"], out["has_flaw"])]
    return out


# --------------------------------------------------------------------------------------
# Question-type heuristic (descriptive statistics only; documented in docs/dataset_card.md)
# --------------------------------------------------------------------------------------
_COLOR_RE = re.compile(r"\bcolou?r(s|ed|ing)?\b")
_READING_RE = re.compile(
    r"\b("
    r"read|reads|reading|say|says|said|saying|spell\w*|written|write|writing|"
    r"text|texts|label|labels|labeled|labelled|word|words|letter|letters|title|titles|"
    r"name|names|named|brand|brands|expir\w*|date|dates|price|prices|barcode|"
    r"number|numbers|digit|digits|instruction|instructions|direction|directions|"
    r"ingredient|ingredients|recipe|screen|display|receipt|menu|page|captcha"
    r")\b"
    r"|\bwhat time\b"
)
_IDENTIFY_RE = re.compile(
    r"\bwhat\s*(?:'s|s|is|are)?\s+(?:this|that|these|those|it)\b"
    r"|\bwhat\s+(?:kind|type|sort|flavou?r|variety)s?\b"
    r"|\bwhat\s+(?:is|are)\s+(?:in|inside|on)\s+(?:this|that|the|my|these|those)\b"
    r"|\bidentify\b"
    r"|\btell me what\b"
    r"|\bdenomination\b"
    r"|\b(?:what|which)\s+(?:item|product|object|thing|food|drink|can|box|bottle|package|"
    r"jar|bag|medicine|pill|plant|animal|movie|dvd|cd|game|bill|coin)s?\b"
    r"|^(?:is|are)\s+(?:this|that|these|those|it)\s+(?:a|an|some)\b"
)


def _normalize_question(question: str) -> str:
    q = (question or "").lower().replace("’", "'").replace("‘", "'")
    return re.sub(r"\s+", " ", q).strip()


def question_type(question: str) -> str:
    """Rule-based question type: ``color`` > ``reading_text`` > ``identify_object`` > ``other``.

    Rules are applied in that priority order to the lower-cased question:

    1. ``color``: mentions colour/color (any inflection).
    2. ``reading_text``: a reading cue (read/say/written/spell, text/label/words/letters/title/
       name/brand, expiration/date/price/number/digits/barcode, instructions/directions/
       ingredients/recipe, screen/display/receipt/menu/page/captcha, or "what time").
    3. ``identify_object``: "what is this/that/it", "what's this", "what are these",
       "what kind/type/sort/flavor/variety", "what is in/on the ...", "identify", "tell me what",
       "denomination", "what/which <product|item|object|food|can|box|bottle|bill|coin|...>",
       "is this a/an ...".
    4. ``other``: everything else (yes/no checks, counting, descriptions, location, ...).
    """
    q = _normalize_question(question)
    if _COLOR_RE.search(q):
        return "color"
    if _READING_RE.search(q):
        return "reading_text"
    if _IDENTIFY_RE.search(q):
        return "identify_object"
    return "other"


# --------------------------------------------------------------------------------------
# Deterministic stratified sampling and the experiment splits
# --------------------------------------------------------------------------------------
def _rank_key(item_id: str, seed: int, salt: str) -> str:
    """Platform/version-independent pseudo-random order: sha256 of seed|salt|id."""
    return hashlib.sha256(f"{seed}|{salt}|{item_id}".encode("utf-8")).hexdigest()


def largest_remainder_allocation(counts: Mapping[str, int], n: int) -> dict[str, int]:
    """Split ``n`` across strata proportionally to ``counts`` (Hamilton / largest remainder).

    Ties in the fractional part are broken by stratum name, so the result is deterministic.
    Each stratum receives at most its count.
    """
    total = sum(counts.values())
    if n < 0 or n > total:
        raise ValueError(f"cannot allocate n={n} from {total} items")
    if total == 0:
        return {k: 0 for k in counts}
    quotas = {k: n * c / total for k, c in counts.items()}
    alloc = {k: int(q) for k, q in quotas.items()}
    remaining = n - sum(alloc.values())
    order = sorted(counts, key=lambda k: (-(quotas[k] - alloc[k]), k))
    for k in order:
        if remaining == 0:
            break
        if alloc[k] < counts[k]:
            alloc[k] += 1
            remaining -= 1
    assert sum(alloc.values()) == n
    return alloc


def stratified_sample(
    ids: Sequence[str], strata: Sequence[str], n: int, seed: int, salt: str
) -> list[str]:
    """Deterministic proportional stratified sample of ``n`` ids (returned sorted)."""
    if len(ids) != len(strata):
        raise ValueError("ids and strata must have the same length")
    groups: dict[str, list[str]] = {}
    for i, s in zip(ids, strata):
        groups.setdefault(s, []).append(i)
    alloc = largest_remainder_allocation({s: len(g) for s, g in groups.items()}, n)
    chosen: list[str] = []
    for s, g in groups.items():
        g_sorted = sorted(g, key=lambda i: _rank_key(i, seed, f"{salt}|{s}"))
        chosen.extend(g_sorted[: alloc[s]])
    return sorted(chosen)


def build_splits(
    pool: pd.DataFrame,
    seed: int = 42,
    n_eval: int = 1500,
    n_dev: int = 300,
    n_pilot: int = 50,
    n_eval_500: int = 500,
    n_ablation_200: int = 200,
    n_ablation_100: int = 100,
) -> dict[str, list[str]]:
    """Build all experiment splits from a pool with columns ``question_id`` and ``stratum``.

    * ``eval``: ``n_eval`` items (or all that remain after reserving ``dev``), stratified.
    * ``dev``: ``n_dev`` items, disjoint from ``eval`` (threshold tuning), stratified.
    * ``pilot`` subset of ``dev`` (prompt sanity check).
    * ``ablation_100`` subset of ``ablation_200`` subset of ``eval_500`` subset of ``eval``
      (nested, so cached results of the larger runs cover the smaller ones).
    """
    if pool["question_id"].duplicated().any():
        raise ValueError("duplicate question_id in pool")
    ids = pool["question_id"].tolist()
    strata = pool["stratum"].tolist()
    stratum_of_id = dict(zip(ids, strata))

    n_dev = min(n_dev, len(ids))
    n_eval = min(n_eval, len(ids) - n_dev)
    eval_ids = stratified_sample(ids, strata, n_eval, seed, "eval")
    eval_set = set(eval_ids)
    rest = [i for i in ids if i not in eval_set]
    dev_ids = stratified_sample(rest, [stratum_of_id[i] for i in rest], n_dev, seed, "dev")

    def sub(parent: list[str], n: int, salt: str) -> list[str]:
        return stratified_sample(parent, [stratum_of_id[i] for i in parent], min(n, len(parent)), seed, salt)

    pilot = sub(dev_ids, n_pilot, "pilot")
    eval_500 = sub(eval_ids, n_eval_500, "eval_500")
    ablation_200 = sub(eval_500, n_ablation_200, "ablation_200")
    ablation_100 = sub(ablation_200, n_ablation_100, "ablation_100")
    return {
        "eval": eval_ids,
        "dev": dev_ids,
        "pilot": pilot,
        "eval_500": eval_500,
        "ablation_200": ablation_200,
        "ablation_100": ablation_100,
    }


def load_split(name: str, directory: str | Path | None = None) -> list[str]:
    """``question_id`` list of a committed split (``data/splits/<name>.json``)."""
    path = Path(directory or splits_dir()) / f"{name}.json"
    with open(path, encoding="utf-8") as f:
        ids = json.load(f)
    if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
        raise ValueError(f"{path} must be a JSON list of question_id strings")
    return ids


def load_splits(
    names: Iterable[str] = SPLIT_NAMES, directory: str | Path | None = None
) -> dict[str, list[str]]:
    return {n: load_split(n, directory) for n in names}


def excluded_images(
    names: Iterable[str] = SPLIT_NAMES, directory: str | Path | None = None
) -> set[str]:
    """Image file names that must NOT be used to train the quality probe (Sprint 3).

    Union of every listed split that exists (by construction all are subsets of
    ``eval`` or ``dev``). Raises if ``eval`` or ``dev`` is missing, so a probe can never be
    trained silently without the exclusion.
    """
    directory = Path(directory or splits_dir())
    names = list(names)
    for required in ("eval", "dev"):
        if required in names and not (directory / f"{required}.json").exists():
            raise FileNotFoundError(f"{directory / (required + '.json')} missing: run scripts/make_splits.py")
    out: set[str] = set()
    for n in names:
        if (directory / f"{n}.json").exists():
            out.update(f"{qid}.jpg" for qid in load_split(n, directory))
    return out


def probe_training_pool(
    splits: Sequence[str] = ("train", "val"),
    threshold: int = PRESENT_THRESHOLD,
    root: str | Path | None = None,
    directory: str | Path | None = None,
) -> pd.DataFrame:
    """QualityIssues images (with labels) usable for probe training: all ``eval``/``dev`` images removed."""
    q = add_present_labels(load_quality(splits, root), threshold)
    q = q[q["unrecognizable_votes"].notna()]
    excl = excluded_images(directory=directory)
    return q[~q["image"].isin(excl)].reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Statistics (join coverage + dataset-card tables)
# --------------------------------------------------------------------------------------
def join_coverage(root: str | Path | None = None) -> pd.DataFrame:
    """How many VQA images of each split appear in each QualityIssues split."""
    q = load_quality(SPLITS, root)
    q_sets = {s: set(q.loc[q["split"] == s, "image"]) for s in SPLITS}
    labelled = set(q.loc[q["unrecognizable_votes"].notna(), "image"])
    rows = []
    for s in SPLITS:
        imgs = set(load_vqa(s, root)["image"])
        row: dict[str, Any] = {"vqa_split": s, "vqa_items": len(imgs)}
        row.update({f"in_quality_{t}": len(imgs & q_sets[t]) for t in SPLITS})
        row["with_quality_labels"] = len(imgs & labelled)
        rows.append(row)
    return pd.DataFrame(rows)


def _md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def stats_markdown(joined: pd.DataFrame, title: str = "VQA val") -> str:
    """Markdown tables for docs/dataset_card.md (aggregate counts only, no question text)."""
    n = len(joined)
    out = [f"### {title} (n = {n})", ""]

    ans = joined["answerable"].value_counts()
    out += ["**Answerability**", "", _md_table(pd.DataFrame({
        "answerable": ["yes", "no"],
        "n": [int(ans.get(True, 0)), int(ans.get(False, 0))],
        "share": [_pct(ans.get(True, 0) / n), _pct(ans.get(False, 0) / n)],
    })), ""]

    at = joined["answer_type"].value_counts()
    out += ["**answer_type**", "", _md_table(pd.DataFrame({
        "answer_type": at.index.tolist(), "n": at.tolist(), "share": [_pct(v / n) for v in at],
    })), ""]

    lab = joined[joined["unrecognizable_votes"].notna()]
    m = len(lab)
    vote_rows = []
    for name, col in [("unrecognizable", "unrecognizable_votes")] + [
        (c, vote_column(c)) for c in QUALITY_CODES
    ]:
        vc = lab[col].astype(int).value_counts()
        present = int((lab[col] >= PRESENT_THRESHOLD).sum())
        vote_rows.append(
            [name] + [int(vc.get(k, 0)) for k in range(N_RATERS + 1)] + [present, _pct(present / m)]
        )
    out += [
        f"**Crowd votes per label (out of {N_RATERS}) and binary present (>= {PRESENT_THRESHOLD} votes)**",
        "",
        _md_table(pd.DataFrame(
            vote_rows,
            columns=["label"] + [f"{k} votes" for k in range(N_RATERS + 1)] + ["present (n)", "present (%)"],
        )),
        "",
    ]

    hf = lab["has_flaw"].astype(bool)
    nflaws = lab["flaws_present"].map(len).value_counts().sort_index()
    out += [
        f"has_flaw (any of {', '.join(FLAW_CODES)} present): {int(hf.sum())} / {m} ({_pct(hf.mean())}). "
        f"Unrecognizable: {int(lab['unrecognizable'].astype(bool).sum())} / {m} "
        f"({_pct(lab['unrecognizable'].astype(bool).mean())}).",
        "",
        "Number of present flaws per image: "
        + ", ".join(f"{k}: {v}" for k, v in nflaws.items()),
        "",
    ]

    ct = pd.crosstab(
        lab["answerable"].map({True: "answerable", False: "unanswerable"}),
        lab["has_flaw"].astype(bool).map({True: "has_flaw", False: "no_flaw"}),
        margins=True,
        margins_name="total",
    )
    ct = ct.reset_index().rename(columns={"answerable": ""})
    ct.columns.name = None
    out += ["**Cross-tab answerable x has_flaw**", "", _md_table(ct), ""]

    ct2 = pd.crosstab(
        lab["answerable"].map({True: "answerable", False: "unanswerable"}),
        lab["unrecognizable"].astype(bool).map({True: "unrecognizable", False: "recognizable"}),
        margins=True,
        margins_name="total",
    ).reset_index().rename(columns={"answerable": ""})
    ct2.columns.name = None
    out += ["**Cross-tab answerable x unrecognizable**", "", _md_table(ct2), ""]

    pa = []
    for c in FLAW_CODES + ("NON",):
        sel = lab[f"{c}_present"].astype(bool)
        k = int(sel.sum())
        un = int((~lab.loc[sel, "answerable"].astype(bool)).sum())
        pa.append([c, k, un, _pct(un / k) if k else "n/a"])
    un_all = int((~lab["answerable"].astype(bool)).sum())
    pa.append(["(all)", m, un_all, _pct(un_all / m)])
    out += [
        "**P(unanswerable | label present)**",
        "",
        _md_table(pd.DataFrame(pa, columns=["label present", "n", "unanswerable", "P(unanswerable)"])),
        "",
    ]

    qt = joined["question"].map(question_type)
    qtc = qt.value_counts().reindex(QUESTION_TYPES, fill_value=0)
    qt_ans = pd.crosstab(qt, joined["answerable"]).reindex(QUESTION_TYPES, fill_value=0)
    out += ["**Question type (rule-based `question_type()`)**", "", _md_table(pd.DataFrame({
        "question_type": QUESTION_TYPES,
        "n": qtc.tolist(),
        "share": [_pct(v / n) for v in qtc],
        "answerable": [int(qt_ans.loc[t].get(True, 0)) for t in QUESTION_TYPES],
        "unanswerable": [int(qt_ans.loc[t].get(False, 0)) for t in QUESTION_TYPES],
    })), ""]
    return "\n".join(out)


def split_stats_markdown(
    joined: pd.DataFrame, splits: Mapping[str, Sequence[str]]
) -> str:
    """Stratum counts per split + label rates per split (markdown)."""
    j = add_strata(joined).set_index("question_id")
    pool_name = "pool (VQA val with quality labels)"
    groups = {pool_name: j}
    groups.update({name: j.loc[list(ids)] for name, ids in splits.items()})

    rows = []
    for name, g in groups.items():
        c = g["stratum"].value_counts()
        rows.append([name, len(g)] + [int(c.get(s, 0)) for s in STRATA])
    strata_table = _md_table(pd.DataFrame(rows, columns=["split", "n"] + list(STRATA)))

    rate_cols = ["unanswerable", "has_flaw", "unrecognizable"] + [f"{c}" for c in FLAW_CODES]
    rows = []
    for name, g in groups.items():
        vals = [
            (~g["answerable"].astype(bool)).mean(),
            g["has_flaw"].astype(bool).mean(),
            g["unrecognizable"].astype(bool).mean(),
        ] + [g[f"{c}_present"].astype(bool).mean() for c in FLAW_CODES]
        qt = g["question"].map(question_type).value_counts(normalize=True)
        rows.append([name, len(g)] + [_pct(v) for v in vals] + [_pct(qt.get("reading_text", 0.0))])
    rate_table = _md_table(pd.DataFrame(rows, columns=["split", "n"] + rate_cols + ["reading_text q."]))
    return strata_table + "\n\nLabel rates per split (present = >= 2 of 5 votes):\n\n" + rate_table


def _main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="VizWiz data statistics (Track A).")
    p.add_argument("--stats", action="store_true", help="print join coverage + dataset-card tables")
    p.add_argument("--split", default="val", help="VQA split for the card tables (default: val)")
    args = p.parse_args(argv)
    if not args.stats:
        p.print_help()
        return
    print(f"data root: {data_root()}")
    print("\n## Join coverage (VQA images x QualityIssues splits)\n")
    print(_md_table(join_coverage()))
    q = load_quality(("train", "val", "test"))
    print("\n## QualityIssues images per split\n")
    print(_md_table(q.groupby("split", sort=False).agg(
        images=("image", "size"), labelled=("unrecognizable_votes", "count")).reset_index()))
    print()
    print(stats_markdown(load_joined(args.split), title=f"VQA {args.split} joined with QualityIssues"))
    ql = add_present_labels(load_quality(("train", "val")))
    print("## QualityIssues train+val (all images, incl. caption-only) - present rates\n")
    rows = [[c, int(ql[f"{c}_present"].sum()), _pct(ql[f"{c}_present"].mean())] for c in QUALITY_CODES]
    rows.append(["unrecognizable", int(ql["unrecognizable"].sum()), _pct(ql["unrecognizable"].mean())])
    print(_md_table(pd.DataFrame(rows, columns=["label", f"present (n of {len(ql)})", "present (%)"])))


if __name__ == "__main__":
    _main()
