"""Frozen image-encoder embeddings for the quality-flaw probe (Track F, Sprint 3).

Pipeline per image (all settings in ``configs/router.yaml``, section ``encoder`` / ``embeddings``):

1. ``load_image``: open the ORIGINAL file with Pillow, keep the STORED pixel grid (the EXIF orientation tag is
   ignored, exactly like ``src/images.py`` policy ``exif_orientation: ignore``: rotation is a studied flaw, ROT),
   optional JPEG draft decode (DCT scaling, >= ``jpeg_draft_size`` px per side), convert to RGB with the same
   alpha handling as the VLM inputs.
2. ``preprocess``: the SigLIP image processor re-implemented with PIL + NumPy (verified against
   ``preprocessor_config.json`` of the pinned checkpoint): squash-resize to 224x224 with BICUBIC (no centre crop:
   the whole frame is kept), x 1/255, (x - 0.5) / 0.5, HWC -> CHW float32.
3. ``FrozenEncoder``: ``transformers.SiglipVisionModel`` (vision tower only, weights frozen, ``eval()``,
   ``torch.inference_mode``), at most 2 torch threads. Two 768-d features per image:
   ``pooled`` (MAP attention-pooling head = SigLIP's image embedding) and ``mean_tokens`` (mean of the final
   patch tokens after the post-layernorm).
4. ``EmbeddingStore``: resumable, sharded ``.npz`` files + ``manifest.json`` under
   ``VIZWIZ_ROOT/embeddings/<encoder>/<set>/`` (outside the repo: embeddings are derived from private photos).

Two disjoint sets, never mixed:
* ``train_pool``: ``src.data.probe_training_pool()`` (QualityIssues train+val minus every eval/dev image),
  optionally a stratified subsample. The store refuses to write any eval/dev image.
* ``eval_dev``: the 1,800 eval + dev images (inputs of the router, never used for training).

Torch / transformers are imported lazily, so the store, the image code and the tests run without them.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import logging
import os
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image

from src.spend import repo_root, vizwiz_root

log = logging.getLogger("embed")

CONFIG_PATH = repo_root() / "configs" / "router.yaml"
SET_TRAIN = "train_pool"
SET_EVALDEV = "eval_dev"
EMBEDDING_SETS = (SET_TRAIN, SET_EVALDEV)
MANIFEST = "manifest.json"
FAILED = "failed.jsonl"
SHARD_GLOB = "shard_*.npz"

# Rarity order of the flaw labels in the probe pool (positives out of 29,381: OTH 236, OBS 1,068,
# BRT 1,627, DRK 1,744, ROT 4,985, BLR 12,041, FRM 16,211; computed 2026-12-13 with src.data). Used to build
# the stratum "rarest present flaw" for stratified subsampling and the probe's held-out split.
RARITY_ORDER = ("OTH", "OBS", "BRT", "DRK", "ROT", "BLR", "FRM")


# =============================================================================================
# Configuration
# =============================================================================================
def load_router_config(path: str | Path | None = None) -> dict[str, Any]:
    with open(path or CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


@dataclass(frozen=True)
class EncoderSpec:
    name: str
    hf_repo: str
    revision: str
    license: str
    model_dir: Path
    weight_files: tuple[str, ...]
    image_size: int
    resample: str
    rescale_factor: float
    image_mean: tuple[float, float, float]
    image_std: tuple[float, float, float]
    features: tuple[str, ...]
    dim: int

    def fingerprint(self) -> dict[str, Any]:
        """Everything that changes the numbers in the store (a mismatch refuses to append)."""
        return {
            "encoder": self.name,
            "hf_repo": self.hf_repo,
            "revision": self.revision,
            "image_size": self.image_size,
            "resample": self.resample,
            "rescale_factor": self.rescale_factor,
            "image_mean": list(self.image_mean),
            "image_std": list(self.image_std),
            "features": list(self.features),
            "dim": self.dim,
        }


def encoder_spec(cfg: Mapping[str, Any] | None = None) -> EncoderSpec:
    c = dict((cfg or load_router_config())["encoder"])
    model_dir = Path(os.environ.get("SIGLIP_MODEL_DIR") or c["model_dir"])
    return EncoderSpec(
        name=str(c["name"]),
        hf_repo=str(c["hf_repo"]),
        revision=str(c["revision"]),
        license=str(c["license"]),
        model_dir=model_dir,
        weight_files=tuple(c.get("weight_files") or ()),
        image_size=int(c["image_size"]),
        resample=str(c.get("resample", "BICUBIC")),
        rescale_factor=float(c["rescale_factor"]),
        image_mean=tuple(float(x) for x in c["image_mean"]),  # type: ignore[arg-type]
        image_std=tuple(float(x) for x in c["image_std"]),  # type: ignore[arg-type]
        features=tuple(c.get("features") or ("pooled",)),
        dim=int(c["dim"]),
    )


def embeddings_root(cfg: Mapping[str, Any] | None = None) -> Path:
    cfg = cfg or load_router_config()
    return vizwiz_root() / cfg["embeddings"]["root"] / cfg["encoder"]["name"]


def store_dir(set_name: str, cfg: Mapping[str, Any] | None = None) -> Path:
    if set_name not in EMBEDDING_SETS:
        raise ValueError(f"set must be one of {EMBEDDING_SETS}, got {set_name!r}")
    return embeddings_root(cfg) / set_name


def predictions_dir(cfg: Mapping[str, Any] | None = None) -> Path:
    """Per-image probe probabilities (derived from private photos -> outside the repo)."""
    return embeddings_root(cfg) / "predictions"


# =============================================================================================
# System helpers
# =============================================================================================
def free_ram_gb() -> float | None:
    """Free physical RAM in GB (Windows: GlobalMemoryStatusEx; POSIX: sysconf). None if unknown."""
    try:
        if sys.platform == "win32":

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            st = MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):  # type: ignore[attr-defined]
                return None
            return st.ullAvailPhys / 1024**3
        pages = os.sysconf("SC_AVPHYS_PAGES")
        page = os.sysconf("SC_PAGE_SIZE")
        return pages * page / 1024**3
    except (AttributeError, OSError, ValueError):
        return None


def rank_key(item: str, seed: int, salt: str) -> str:
    """Platform-independent pseudo-random order (same scheme as src.data._rank_key)."""
    return hashlib.sha256(f"{seed}|{salt}|{item}".encode("utf-8")).hexdigest()


# =============================================================================================
# Image loading + preprocessing (no torch)
# =============================================================================================
def _to_rgb(img: Image.Image) -> Image.Image:
    # Same conversion as src.images (alpha composited on white) so the encoder and the VLMs see the same colours.
    from src.images import _to_rgb as images_to_rgb

    return images_to_rgb(img)


def load_image(path: str | Path, *, draft_size: int | None = None) -> Image.Image:
    """Decode an image as RGB, keeping the STORED pixel grid (EXIF orientation deliberately NOT applied).

    ``draft_size``: for JPEGs, let libjpeg decode at a reduced scale (1/2, 1/4, 1/8) while both sides stay
    >= draft_size. Deterministic; the encoder resizes to 224 px afterwards anyway.
    """
    with Image.open(path) as img:
        if draft_size and img.format == "JPEG":
            img.draft("RGB", (int(draft_size), int(draft_size)))
        img.load()
        return _to_rgb(img).copy()


def preprocess(img: Image.Image, spec: EncoderSpec) -> np.ndarray:
    """SigLIP preprocessing: squash-resize to (S, S), rescale, normalise -> float32 array (3, S, S)."""
    s = spec.image_size
    resample = getattr(Image.Resampling, spec.resample)
    if img.mode != "RGB":
        img = _to_rgb(img)
    resized = img.resize((s, s), resample=resample)
    arr = np.asarray(resized, dtype=np.float32) * np.float32(spec.rescale_factor)
    mean = np.asarray(spec.image_mean, dtype=np.float32)
    std = np.asarray(spec.image_std, dtype=np.float32)
    arr = (arr - mean) / std
    return np.ascontiguousarray(arr.transpose(2, 0, 1))


# =============================================================================================
# Resumable sharded store
# =============================================================================================
class LeakageError(RuntimeError):
    """An eval/dev image was about to enter the training store (or vice versa)."""


@dataclass
class EmbeddingStore:
    """Sharded ``.npz`` store: ``shard_00000.npz`` = {names (str), <feature> (n, dim) float32, ...}.

    * ``manifest.json`` fixes the encoder fingerprint; appending with another fingerprint raises.
    * ``forbidden``: image names that must never be written (eval/dev for the training store).
    * ``allowed``: if set, only these names may be written (eval/dev store).
    * Writes are atomic (temp file + fsync + ``os.replace``); ``done_names`` is the resume index.
    """

    root: Path
    fingerprint: Mapping[str, Any]
    set_name: str = SET_TRAIN
    forbidden: frozenset[str] = field(default_factory=frozenset)
    allowed: frozenset[str] | None = None

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        self._done: set[str] | None = None

    # -- manifest --------------------------------------------------------------------------
    def check_manifest(self, extra: Mapping[str, Any] | None = None) -> None:
        path = self.root / MANIFEST
        fp = {"set": self.set_name, **dict(self.fingerprint)}
        if path.exists():
            on_disk = json.loads(path.read_text(encoding="utf-8"))
            mismatch = {k: (on_disk.get(k), v) for k, v in fp.items() if on_disk.get(k) != v}
            if mismatch:
                raise RuntimeError(
                    f"Embedding store {self.root} was built with different settings: {mismatch}. "
                    "Refusing to mix. Use a new directory or delete the old store."
                )
            return
        self.root.mkdir(parents=True, exist_ok=True)
        body = {**fp, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), **dict(extra or {})}
        _atomic_write_bytes(path, json.dumps(body, indent=2, sort_keys=True).encode("utf-8"))

    def manifest(self) -> dict[str, Any]:
        path = self.root / MANIFEST
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    # -- reading ---------------------------------------------------------------------------
    def shard_paths(self) -> list[Path]:
        return sorted(self.root.glob(SHARD_GLOB))

    def done_names(self) -> set[str]:
        if self._done is None:
            done: set[str] = set()
            for p in self.shard_paths():
                with np.load(p, allow_pickle=False) as z:
                    done.update(str(n) for n in z["names"])
            self._done = done
        return set(self._done)

    def failed_names(self) -> dict[str, str]:
        path = self.root / FAILED
        out: dict[str, str] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    out[rec["name"]] = rec["error"]
        return out

    def load(self, features: Sequence[str] = ("pooled",)) -> tuple[list[str], np.ndarray]:
        """All embeddings: (names, X) with X = concatenation of ``features`` (float32). First copy wins."""
        names: list[str] = []
        blocks: list[np.ndarray] = []
        seen: set[str] = set()
        for p in self.shard_paths():
            with np.load(p, allow_pickle=False) as z:
                shard_names = [str(n) for n in z["names"]]
                feats = np.concatenate([np.asarray(z[f], dtype=np.float32) for f in features], axis=1)
            keep = [i for i, n in enumerate(shard_names) if n not in seen]
            seen.update(shard_names[i] for i in keep)
            names.extend(shard_names[i] for i in keep)
            blocks.append(feats[keep])
        dim = sum(int(self.fingerprint.get("dim", 0)) for _ in features) or 0
        X = np.concatenate(blocks, axis=0) if blocks else np.zeros((0, dim), dtype=np.float32)
        return names, X

    # -- writing ---------------------------------------------------------------------------
    def _guard(self, names: Iterable[str]) -> None:
        names = list(names)
        bad = sorted(set(names) & set(self.forbidden))
        if bad:
            raise LeakageError(f"{len(bad)} forbidden (eval/dev) images in a {self.set_name} write, e.g. {bad[:3]}")
        if self.allowed is not None:
            outside = sorted(set(names) - set(self.allowed))
            if outside:
                raise LeakageError(f"{len(outside)} images outside the {self.set_name} set, e.g. {outside[:3]}")

    def write_shard(self, names: Sequence[str], feats: Mapping[str, np.ndarray]) -> Path:
        if not names:
            raise ValueError("empty shard")
        self._guard(names)
        for f in self.fingerprint.get("features", feats.keys()):
            if f not in feats:
                raise ValueError(f"missing feature {f!r} in shard")
            if len(feats[f]) != len(names):
                raise ValueError(f"feature {f!r} has {len(feats[f])} rows for {len(names)} names")
        self.root.mkdir(parents=True, exist_ok=True)
        existing = self.shard_paths()
        idx = 1 + max((int(p.stem.split("_")[1]) for p in existing), default=-1)
        path = self.root / f"shard_{idx:05d}.npz"
        tmp = path.with_name(path.name + ".tmp")
        arrays = {"names": np.asarray(list(names), dtype=str)}
        arrays.update({k: np.asarray(v, dtype=np.float32) for k, v in feats.items()})
        with open(tmp, "wb") as fh:
            np.savez(fh, **arrays)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        if self._done is not None:
            self._done.update(names)
        return path

    def record_failure(self, name: str, error: str) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        line = json.dumps({"name": name, "error": error,
                           "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds")})
        with open(self.root / FAILED, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def open_store(set_name: str, cfg: Mapping[str, Any] | None = None, *, root: str | Path | None = None,
               excluded: Iterable[str] | None = None) -> EmbeddingStore:
    """Store for ``set_name`` with the leakage guards wired in.

    ``excluded`` defaults to ``src.data.excluded_images()`` (eval U dev U their subsets).
    train_pool: those images are FORBIDDEN. eval_dev: ONLY those images are allowed.
    """
    cfg = cfg or load_router_config()
    spec = encoder_spec(cfg)
    if excluded is None:
        from src import data

        excluded = data.excluded_images()
    ex = frozenset(excluded)
    path = Path(root) if root is not None else store_dir(set_name, cfg)
    if set_name == SET_TRAIN:
        return EmbeddingStore(path, spec.fingerprint(), SET_TRAIN, forbidden=ex)
    if set_name == SET_EVALDEV:
        return EmbeddingStore(path, spec.fingerprint(), SET_EVALDEV, allowed=ex)
    raise ValueError(f"set must be one of {EMBEDDING_SETS}")


# =============================================================================================
# Which images go into each set
# =============================================================================================
def stratum_key(unrecognizable: bool, flaws_present: Iterable[str] | None) -> str:
    """'U<0|1>|<rarest present flaw or NONE>' (multi-label -> one stratum for proportional sampling)."""
    present = set(flaws_present or ())
    rarest = next((c for c in RARITY_ORDER if c in present), "NONE")
    return f"U{int(bool(unrecognizable))}|{rarest}"


def add_strata(pool: Any) -> Any:
    """Copy of a ``probe_training_pool()`` frame with a ``stratum`` column."""
    out = pool.copy()
    out["stratum"] = [stratum_key(bool(u), f) for u, f in zip(out["unrecognizable"], out["flaws_present"])]
    return out


def training_images(subsample: int = 0, seed: int = 42, pool: Any = None) -> Any:
    """Training-pool rows (image, split, labels, stratum), optionally a stratified subsample of ``subsample``.

    Proportional allocation over the strata of :func:`stratum_key` (largest remainder, sha256 order; the same
    machinery as the experiment splits). Rows are returned in a seeded pseudo-random order, so any prefix
    (e.g. an interrupted run) is itself close to a random sample.
    """
    from src import data

    pool = data.probe_training_pool() if pool is None else pool
    pool = add_strata(pool)
    if subsample and subsample < len(pool):
        keep = set(data.stratified_sample(pool["image"].tolist(), pool["stratum"].tolist(), int(subsample),
                                          seed, "probe_subsample"))
        pool = pool[pool["image"].isin(keep)]
    order = sorted(range(len(pool)), key=lambda i: rank_key(pool["image"].iloc[i], seed, "embed_order"))
    return pool.iloc[order].reset_index(drop=True)


def eval_dev_images() -> list[str]:
    """The 1,800 eval + dev image names (router inputs; never used for training)."""
    from src import data

    return sorted(data.excluded_images(names=("eval", "dev")))


# =============================================================================================
# Encoder (torch, lazy)
# =============================================================================================
def ensure_weights(spec: EncoderSpec, *, download: bool = True) -> Path:
    """Weights of the pinned revision in ``spec.model_dir`` (downloaded once with huggingface_hub)."""
    need = [f for f in spec.weight_files if f.endswith((".json", ".safetensors"))]
    if all((spec.model_dir / f).exists() for f in need):
        return spec.model_dir
    if not download:
        raise FileNotFoundError(f"encoder weights missing in {spec.model_dir}; run scripts/embed.py --download-only")
    from huggingface_hub import snapshot_download

    log.info("downloading %s@%s -> %s", spec.hf_repo, spec.revision, spec.model_dir)
    snapshot_download(spec.hf_repo, revision=spec.revision, local_dir=str(spec.model_dir),
                      allow_patterns=list(spec.weight_files))
    return spec.model_dir


class FrozenEncoder:
    """SigLIP vision tower, frozen, CPU, inference only. ``embed(batch)`` -> {feature: (B, dim) float32}."""

    def __init__(self, spec: EncoderSpec, *, threads: int = 2, device: str = "cpu") -> None:
        import torch
        from transformers import SiglipVisionModel

        self.torch = torch
        torch.set_num_threads(max(1, int(threads)))
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:  # already set in this process
            pass
        path = ensure_weights(spec, download=False)
        self.model = SiglipVisionModel.from_pretrained(str(path), dtype=torch.float32)
        self.device = torch.device(device)  # "cpu" (default) or "cuda" for the optional Kaggle/Colab GPU route
        self.model.to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.spec = spec
        self.features = spec.features

    def embed(self, batch: np.ndarray) -> dict[str, np.ndarray]:
        torch = self.torch
        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(batch, dtype=np.float32)).to(self.device)
            out = self.model(pixel_values=x)
            res = {}
            if "pooled" in self.features:
                res["pooled"] = out.pooler_output.float().cpu().numpy()
            if "mean_tokens" in self.features:
                res["mean_tokens"] = out.last_hidden_state.mean(dim=1).float().cpu().numpy()
        return res


# =============================================================================================
# The embedding loop (resumable)
# =============================================================================================
@dataclass
class EmbedStats:
    n_requested: int = 0
    n_skipped_done: int = 0
    n_embedded: int = 0
    n_failed: int = 0
    seconds_decode: float = 0.0
    seconds_forward: float = 0.0
    seconds_total: float = 0.0
    stopped_reason: str | None = None

    @property
    def seconds_per_image(self) -> float:
        return self.seconds_total / self.n_embedded if self.n_embedded else float("nan")

    def as_dict(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        d["seconds_per_image"] = self.seconds_per_image
        return d


def embed_images(
    items: Sequence[tuple[str, Path]],
    store: EmbeddingStore,
    encoder: Any,
    spec: EncoderSpec,
    *,
    batch_size: int = 8,
    shard_size: int = 256,
    draft_size: int | None = 448,
    limit: int | None = None,
    min_free_ram_gb: float | None = 1.0,
    ram_fn: Callable[[], float | None] = free_ram_gb,
    image_loader: Callable[[Path], Image.Image] | None = None,
    progress: bool = True,
) -> EmbedStats:
    """Embed ``items`` = [(image_name, path)] into ``store``, skipping names already stored.

    Buffers ``shard_size`` embeddings, then writes one shard atomically. Stops gracefully (after flushing)
    on KeyboardInterrupt or when free RAM drops below ``min_free_ram_gb``. Unreadable images are logged to
    ``failed.jsonl`` and skipped (they are retried on the next run).
    """
    stats = EmbedStats(n_requested=len(items))
    done = store.done_names()
    todo = [(n, p) for n, p in items if n not in done]
    stats.n_skipped_done = len(items) - len(todo)
    if limit is not None:
        todo = todo[: max(0, int(limit))]
    store._guard(n for n, _ in todo)  # fail fast, before any compute
    store.check_manifest()
    loader = image_loader or (lambda p: load_image(p, draft_size=draft_size))

    buf_names: list[str] = []
    buf_feats: dict[str, list[np.ndarray]] = {}

    def flush() -> None:
        if buf_names:
            store.write_shard(buf_names, {k: np.concatenate(v, axis=0) for k, v in buf_feats.items()})
            log.info("wrote shard with %d embeddings (%s total in store)", len(buf_names), len(store.done_names()))
            buf_names.clear()
            buf_feats.clear()

    bar = None
    if progress:
        from tqdm import tqdm

        bar = tqdm(total=len(todo), desc=f"embed {store.set_name}", unit="img", smoothing=0.05)
    t_start = time.perf_counter()
    try:
        for start in range(0, len(todo), batch_size):
            if min_free_ram_gb is not None:
                free = ram_fn()
                if free is not None and free < min_free_ram_gb:
                    stats.stopped_reason = f"free RAM {free:.2f} GB < {min_free_ram_gb} GB"
                    log.warning("stopping: %s (resume later with the same command)", stats.stopped_reason)
                    break
            chunk = todo[start: start + batch_size]
            t0 = time.perf_counter()
            arrays, names = [], []
            for name, path in chunk:
                try:
                    arrays.append(preprocess(loader(path), spec))
                    names.append(name)
                except Exception as e:  # noqa: BLE001 - a corrupt file must not stop a long run
                    stats.n_failed += 1
                    store.record_failure(name, f"{type(e).__name__}: {e}")
                    log.warning("failed to load %s: %s", name, e)
            t1 = time.perf_counter()
            stats.seconds_decode += t1 - t0
            if names:
                feats = encoder.embed(np.stack(arrays))
                stats.seconds_forward += time.perf_counter() - t1
                buf_names.extend(names)
                for k, v in feats.items():
                    buf_feats.setdefault(k, []).append(np.asarray(v, dtype=np.float32))
                stats.n_embedded += len(names)
            if bar is not None:
                bar.update(len(chunk))
            if len(buf_names) >= shard_size:
                flush()
    except KeyboardInterrupt:
        stats.stopped_reason = "KeyboardInterrupt"
        log.warning("interrupted: flushing %d buffered embeddings", len(buf_names))
    finally:
        flush()
        stats.seconds_total = time.perf_counter() - t_start
        if bar is not None:
            bar.close()
    log.info("embed %s: %s", store.set_name, stats.as_dict())
    return stats


def load_set(set_name: str, features: Sequence[str] = ("pooled",), cfg: Mapping[str, Any] | None = None,
             *, root: str | Path | None = None, excluded: Iterable[str] | None = None) -> tuple[list[str], np.ndarray]:
    """(image names, X) of a stored set, re-checking the leakage guard on read."""
    store = open_store(set_name, cfg, root=root, excluded=excluded)
    names, X = store.load(features)
    store._guard(names)
    return names, X
