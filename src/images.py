"""Image preprocessing shared by every model (Track B).

`prepare(image_path) -> Path` writes a downscaled copy (long edge <= 1024 px) under
`VIZWIZ_ROOT/preprocessed/1024/<stem>.jpg` and returns its path. Every model (Claude via the API and the
local LFM2.5-VL via llama.cpp) receives this *same file*, so differences between models are not caused by
different resizing.

Determinism: fixed resampling filter (LANCZOS), fixed JPEG settings (quality 90, 4:2:0, baseline, no
optimize pass), all metadata dropped, atomic write. The settings (and the Pillow version, which can change
encoder output) are recorded in `<cache dir>/_settings.json`; if the settings change, `prepare` refuses to
mix old and new files in the same directory.

EXIF orientation (documented decision — rotation is a studied flaw, ROT):
  Phone JPEGs often store pixels in sensor order plus an EXIF "Orientation" tag that tells viewers how to
  rotate them for display. Default policy `exif_orientation: ignore`:
    * we keep the STORED pixel grid and do NOT apply the tag, i.e. we never "fix" a rotated photo;
    * we drop ALL metadata (EXIF incl. orientation and GPS, ICC), so every decoder — the Anthropic API,
      llama.cpp, a browser — sees exactly the same upright-or-not pixels. Without stripping, one consumer
      might honour the tag and another not, giving models different inputs.
  Evidence (eval split, 1,500 images, checked 2026-12-13): 131 images carry tag 6 ("rotate 90"), all stored
  landscape. The crowd marked ROT present on 64.9% of them vs 13.5% of untagged images (mean ROT votes 2.0 vs
  0.5), i.e. annotators mostly saw the STORED (sideways) grid. "ignore" therefore matches what the labels
  describe; "transpose" would make ~85 ROT-labelled eval images look upright to the models.
  Reproduce with `python -m src.images audit --split eval.json`. The alternative policy `transpose` remains
  available for a sensitivity analysis and uses a separate cache dir.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import PIL
from PIL import Image, ImageOps

from src.spend import load_models_config, load_paths_config, vizwiz_root

EXIF_ORIENTATION_TAG = 0x0112
_SUBSAMPLING = {"4:4:4": 0, "4:2:2": 1, "4:2:0": 2}


def visual_tokens(width: int, height: int, patch_px: int = 28) -> int:
    """Claude visual-token count: ceil(w/28) * ceil(h/28) (Vision docs, 'Resolution and token cost')."""
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    return math.ceil(width / patch_px) * math.ceil(height / patch_px)


def image_settings(config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    cfg = config or load_models_config()
    return dict(cfg["images"])


def target_size(width: int, height: int, max_long_edge: int) -> tuple[int, int]:
    """Size after downscaling so that the long edge is <= max_long_edge (never upscales)."""
    long_edge = max(width, height)
    if long_edge <= max_long_edge:
        return width, height
    scale = max_long_edge / long_edge
    if width >= height:
        return max_long_edge, max(1, round(height * scale))
    return max(1, round(width * scale)), max_long_edge


def default_out_dir(settings: Mapping[str, Any] | None = None) -> Path:
    s = settings or image_settings()
    rel = load_paths_config()["layout"]["preprocessed"]
    base = vizwiz_root() / rel
    if s.get("exif_orientation", "ignore") == "transpose":
        base = base.with_name(base.name + "_exif_transposed")
    return base


def _settings_fingerprint(s: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "max_long_edge": int(s["max_long_edge"]),
        "resample": str(s.get("resample", "LANCZOS")),
        "format": str(s.get("format", "JPEG")),
        "jpeg_quality": int(s.get("jpeg_quality", 90)),
        "jpeg_subsampling": str(s.get("jpeg_subsampling", "4:2:0")),
        "exif_orientation": str(s.get("exif_orientation", "ignore")),
        "pillow_version": PIL.__version__,
    }


def _check_settings_file(out_dir: Path, fp: Mapping[str, Any]) -> None:
    path = out_dir / "_settings.json"
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != fp:
            raise RuntimeError(
                f"Preprocessing settings changed for {out_dir}.\n  on disk: {existing}\n  now:     {dict(fp)}\n"
                "Refusing to mix images made with different settings. Use a new directory or delete the old one."
            )
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".json.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(dict(fp), indent=2, sort_keys=True), encoding="utf-8")
    _replace_or_accept_existing(tmp, path)


def _to_rgb(img: Image.Image) -> Image.Image:
    if img.mode == "RGB":
        return img
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.getchannel("A"))
        return bg
    return img.convert("RGB")


def exif_orientation(image_path: str | Path) -> int | None:
    """EXIF orientation tag of the ORIGINAL file (1 = normal, 3/6/8 = rotated, others = mirrored); None if absent."""
    with Image.open(image_path) as img:
        try:
            value = img.getexif().get(EXIF_ORIENTATION_TAG)
        except Exception:  # corrupt EXIF block
            return None
    return int(value) if value is not None else None


def prepare(
    image_path: str | Path,
    out_dir: str | Path | None = None,
    *,
    settings: Mapping[str, Any] | None = None,
) -> Path:
    """Return the path of the preprocessed copy (creating it once; cached afterwards)."""
    s = dict(settings) if settings is not None else image_settings()
    src = Path(image_path)
    out = Path(out_dir) if out_dir is not None else default_out_dir(s)
    fp = _settings_fingerprint(s)
    _check_settings_file(out, fp)
    dst = out / f"{src.stem}.jpg"
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    if not src.exists():
        raise FileNotFoundError(f"Original image not found: {src}")

    with Image.open(src) as img:
        img.load()
        if fp["exif_orientation"] == "transpose":
            img = ImageOps.exif_transpose(img)
        elif fp["exif_orientation"] != "ignore":
            raise ValueError(f"Unknown exif_orientation policy {fp['exif_orientation']!r}")
        img = _to_rgb(img)
        w, h = img.size
        tw, th = target_size(w, h, fp["max_long_edge"])
        if (tw, th) != (w, h):
            resample = getattr(Image.Resampling, fp["resample"])
            img = img.resize((tw, th), resample=resample)
        # Per-process temp name: several runner processes (one per model) may prepare the same image.
        tmp = dst.with_name(f"{dst.name}.{os.getpid()}.tmp")
        # No exif=/icc_profile= arguments -> Pillow writes no metadata. Baseline JPEG, fixed settings.
        img.save(
            tmp,
            format="JPEG",
            quality=fp["jpeg_quality"],
            subsampling=_SUBSAMPLING[fp["jpeg_subsampling"]],
            optimize=False,
            progressive=False,
        )
    _replace_or_accept_existing(tmp, dst)
    return dst


def _replace_or_accept_existing(tmp: Path, dst: Path) -> None:
    """Atomic rename; if another process holds/just wrote ``dst`` (Windows WinError 32), keep theirs.

    Preprocessing is deterministic, so a concurrently written ``dst`` has identical bytes.
    """
    try:
        os.replace(tmp, dst)
    except PermissionError:
        if not dst.exists():
            raise
        tmp.unlink(missing_ok=True)


@dataclass(frozen=True)
class ImageInfo:
    path: Path
    width: int
    height: int
    visual_tokens: int
    bytes: int


def image_info(path: str | Path, patch_px: int = 28) -> ImageInfo:
    p = Path(path)
    with Image.open(p) as img:
        w, h = img.size
    return ImageInfo(p, w, h, visual_tokens(w, h, patch_px), p.stat().st_size)


def predicted_visual_tokens(original_path: str | Path, settings: Mapping[str, Any] | None = None) -> int:
    """Visual tokens of the image *after* `prepare`, computed from the original header (no file written)."""
    s = settings or image_settings()
    with Image.open(original_path) as img:
        w, h = img.size
        if s.get("exif_orientation") == "transpose":
            if (img.getexif().get(EXIF_ORIENTATION_TAG) or 1) in (5, 6, 7, 8):
                w, h = h, w
    tw, th = target_size(w, h, int(s["max_long_edge"]))
    return visual_tokens(tw, th, int(s.get("patch_px", 28)))


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_orientation(paths: Iterable[str | Path]) -> Counter:
    """Count EXIF orientation tags over original images ("missing" when no tag)."""
    counts: Counter = Counter()
    for p in paths:
        try:
            tag = exif_orientation(p)
        except FileNotFoundError:
            counts["file_missing"] += 1
            continue
        counts["missing" if tag is None else str(tag)] += 1
    return counts


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Image preprocessing utilities")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("audit", help="count EXIF orientation tags of the original images of a split")
    a.add_argument("--split", required=True, help="file in data/splits/, e.g. eval.json")
    p = sub.add_parser("prepare", help="preprocess all images of a split")
    p.add_argument("--split", required=True)
    args = ap.parse_args(argv)

    from src.spend import repo_root

    split_path = repo_root() / "data" / "splits" / args.split
    qids = json.loads(split_path.read_text(encoding="utf-8"))
    from src import data  # Track A

    paths = [data.image_path(q) for q in qids]
    if args.cmd == "audit":
        counts = audit_orientation(paths)
        print(f"EXIF orientation tags over {len(paths)} images (1 = normal; 3/6/8 = rotated; 2/4/5/7 = mirrored):")
        for k, v in sorted(counts.items()):
            print(f"  {k:>12}: {v}")
        return 0
    from tqdm import tqdm

    for path in tqdm(paths, desc="prepare"):
        prepare(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
