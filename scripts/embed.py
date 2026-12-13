"""Compute frozen SigLIP embeddings for the quality probe (Track F). Resumable; re-run the same command to continue.

Examples (run from the repo root)::

    uv run python scripts/embed.py --status                       # what is stored, free RAM, nothing computed
    uv run python scripts/embed.py --download-only                # pinned weights -> C:/data/models/ (no model run)
    uv run python scripts/embed.py --verify-preprocessing         # our PIL/NumPy pipeline vs transformers' processor
    uv run python scripts/embed.py --time 100                     # embed 100 train-pool images, print projections
    uv run python scripts/embed.py --set eval_dev                 # the 1,800 eval+dev images (router inputs)
    uv run python scripts/embed.py --set train_pool --subsample 10000   # stratified training subsample
    uv run python scripts/embed.py --set train_pool               # the full training pool (29,381 images)
    uv run python scripts/embed.py --set all --subsample 10000    # ONE resumable command: eval_dev, then train_pool

Stores go to ``VIZWIZ_ROOT/embeddings/<encoder>/<set>/`` (outside the repo). Log: ``logs/embed.log``.
The model is only loaded when free RAM >= ``embeddings.min_free_ram_gb_start`` (configs/router.yaml); the loop
stops gracefully (flushing what it has) if free RAM drops below ``min_free_ram_gb_run``. Ctrl+C is safe.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from src import embeddings as E  # noqa: E402

log = logging.getLogger("embed")


def _setup_logging() -> Path:
    from src.runner import setup_logging

    return setup_logging("embed")


def _items(set_name: str, subsample: int, seed: int, source: str) -> list[tuple[str, Path]]:
    from src import data

    if set_name == E.SET_TRAIN:
        rows = E.training_images(subsample, seed)
        names = rows["image"].tolist()
    else:
        names = E.eval_dev_images()
    if source == "preprocessed":
        if set_name == E.SET_TRAIN:
            raise SystemExit("--source preprocessed is only meant for eval_dev (it writes <=1024 px copies to disk)")
        from src.images import prepare

        return [(n, prepare(data.image_path(Path(n).stem))) for n in names]
    return [(n, data.image_path(Path(n).stem)) for n in names]


def cmd_status(cfg: dict) -> int:
    free = E.free_ram_gb()
    print(f"free RAM: {free:.2f} GB" if free is not None else "free RAM: unknown")
    spec = E.encoder_spec(cfg)
    have = all((spec.model_dir / f).exists() for f in spec.weight_files if f.endswith((".json", ".safetensors")))
    print(f"encoder {spec.name} @ {spec.revision[:10]} weights in {spec.model_dir}: {'present' if have else 'MISSING'}")
    pool = E.training_images(0, int(cfg["embeddings"]["seed"]))
    sub = E.training_images(int(cfg["embeddings"]["subsample_default"]), int(cfg["embeddings"]["seed"]))
    for set_name in E.EMBEDDING_SETS:
        store = E.open_store(set_name, cfg)
        done = store.done_names()
        if set_name == E.SET_TRAIN:
            print(f"{set_name}: {len(done)} stored | full pool {len(pool)} (missing {len(set(pool['image']) - done)}) | "
                  f"subsample {len(sub)} (missing {len(set(sub['image']) - done)}) | failed {len(store.failed_names())}"
                  f" | {store.root}")
        else:
            ev = set(E.eval_dev_images())
            print(f"{set_name}: {len(done)} stored of {len(ev)} (missing {len(ev - done)}) | "
                  f"failed {len(store.failed_names())} | {store.root}")
    return 0


def cmd_verify_preprocessing(cfg: dict) -> int:
    """Compare our preprocessing with transformers' SiglipImageProcessor on SYNTHETIC images (no private data)."""
    spec = E.encoder_spec(cfg)
    try:
        from transformers import SiglipImageProcessor
    except ImportError as e:
        print(f"transformers SiglipImageProcessor not importable: {e}")
        return 2
    from PIL import Image

    proc = SiglipImageProcessor.from_pretrained(str(spec.model_dir))
    rng = np.random.default_rng(0)
    worst = 0.0
    for (w, h) in [(640, 480), (480, 640), (1296, 968), (300, 200)]:
        img = Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8), "RGB")
        ours = E.preprocess(img, spec)
        theirs = proc(images=img, return_tensors="np")["pixel_values"][0]
        diff = float(np.abs(ours - theirs).max())
        worst = max(worst, diff)
        print(f"  {w}x{h}: shape ours {ours.shape} theirs {theirs.shape}; max |diff| = {diff:.2e}")
    print(f"processor class: {type(proc).__name__}; worst max |diff| = {worst:.2e} "
          f"({'OK' if worst < 1e-2 else 'MISMATCH'}; 1/127.5 = 7.8e-3 is one 8-bit grey level)")
    return 0 if worst < 1e-2 else 1


def project(stats: E.EmbedStats, cfg: dict) -> None:
    spi = stats.seconds_per_image
    if not np.isfinite(spi):
        return
    seed = int(cfg["embeddings"]["seed"])
    pool = E.training_images(0, seed)
    sub = E.training_images(int(cfg["embeddings"]["subsample_default"]), seed)
    done_tr = E.open_store(E.SET_TRAIN, cfg).done_names()
    done_ev = E.open_store(E.SET_EVALDEV, cfg).done_names()
    ev = set(E.eval_dev_images())
    rows = [
        ("eval_dev (1,800 eval+dev)", len(ev - done_ev)),
        (f"train_pool subsample {len(sub)}", len(set(sub["image"]) - done_tr)),
        (f"train_pool full {len(pool)}", len(set(pool["image"]) - done_tr)),
    ]
    print(f"\nmeasured: {stats.n_embedded} images in {stats.seconds_total:.1f} s = {spi:.3f} s/image "
          f"(decode {stats.seconds_decode / max(1, stats.n_embedded):.3f} s, "
          f"forward {stats.seconds_forward / max(1, stats.n_embedded):.3f} s per image)")
    print("projection at this rate (remaining images):")
    for name, n in rows:
        print(f"  {name:<34} {n:>6} images -> {n * spi / 3600:.2f} h")
    print(f"  eval_dev + full pool               -> {(rows[0][1] + rows[2][1]) * spi / 3600:.2f} h")
    print(f"  eval_dev + subsample               -> {(rows[0][1] + rows[1][1]) * spi / 3600:.2f} h")


def main(argv: list[str] | None = None) -> int:
    cfg = E.load_router_config()
    ec = cfg["embeddings"]
    ap = argparse.ArgumentParser(description="Frozen SigLIP embeddings for the quality probe (resumable)")
    ap.add_argument("--set", choices=list(E.EMBEDDING_SETS) + ["all"], default=E.SET_TRAIN,
                    help="'all' = eval_dev first (needed by the router), then train_pool; one model load")
    ap.add_argument("--subsample", type=int, default=0, help="train_pool: stratified subsample size (0 = full pool)")
    ap.add_argument("--limit", type=int, help="embed at most N not-yet-stored images this run")
    ap.add_argument("--time", type=int, metavar="N", help="embed N images of --set, then print projections")
    ap.add_argument("--batch-size", type=int, default=int(ec["batch_size"]))
    ap.add_argument("--threads", type=int, default=int(ec["torch_threads"]))
    ap.add_argument("--device", default="cpu", help="cpu (default) or cuda (Kaggle/Colab GPU route)")
    ap.add_argument("--source", choices=["original", "preprocessed"], default=ec["source"])
    ap.add_argument("--min-free-ram-gb", type=float, default=float(ec["min_free_ram_gb_start"]),
                    help="refuse to start below this free RAM")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--download-only", action="store_true")
    ap.add_argument("--verify-preprocessing", action="store_true")
    args = ap.parse_args(argv)
    log_path = _setup_logging()
    spec = E.encoder_spec(cfg)

    if args.status:
        return cmd_status(cfg)
    if args.download_only:
        print(f"weights: {E.ensure_weights(spec, download=True)}")
        return 0
    if args.verify_preprocessing:
        return cmd_verify_preprocessing(cfg)
    if args.threads > 2:
        print(f"WARNING: --threads {args.threads} > 2 on a shared machine", file=sys.stderr)

    free = E.free_ram_gb()
    if free is not None and free < args.min_free_ram_gb:
        print(f"NOT STARTING: free RAM {free:.2f} GB < {args.min_free_ram_gb} GB (shared machine). "
              "Nothing was loaded. Try again later.", file=sys.stderr)
        log.warning("not started: free RAM %.2f GB < %.2f GB", free, args.min_free_ram_gb)
        return 3

    seed = int(ec["seed"])
    sets = [E.SET_EVALDEV, E.SET_TRAIN] if args.set == "all" else [args.set]
    limit = args.time if args.time else args.limit
    plan = []
    for set_name in sets:
        items = _items(set_name, args.subsample if set_name == E.SET_TRAIN else 0, seed, args.source)
        store = E.open_store(set_name, cfg)
        store.fingerprint = {**store.fingerprint, "source": args.source,
                             "jpeg_draft_size": ec.get("jpeg_draft_size")}
        todo = len([1 for n, _ in items if n not in store.done_names()])
        print(f"{set_name}: {len(items)} images selected, {len(items) - todo} already stored, {todo} to do. "
              f"Store: {store.root}")
        plan.append((set_name, items, store, todo))
    print(f"Log: {log_path}")
    if sum(t for *_, t in plan) == 0:
        print("Nothing to do.")
        return 0
    t0 = time.perf_counter()
    encoder = E.FrozenEncoder(spec, threads=args.threads, device=args.device)
    load_s = time.perf_counter() - t0
    print(f"model loaded in {load_s:.1f} s (threads={args.threads}, device={args.device}); free RAM now "
          f"{(E.free_ram_gb() or float('nan')):.2f} GB")
    log.info("model loaded in %.1f s; sets=%s subsample=%s limit=%s batch=%d threads=%d device=%s source=%s",
             load_s, sets, args.subsample, limit, args.batch_size, args.threads, args.device, args.source)
    rc = 0
    for set_name, items, store, todo in plan:
        if todo == 0:
            continue
        stats = E.embed_images(
            items, store, encoder, spec, batch_size=args.batch_size, shard_size=int(ec["shard_size"]),
            draft_size=ec.get("jpeg_draft_size"), limit=limit,
            min_free_ram_gb=float(ec["min_free_ram_gb_run"]) if args.device == "cpu" else None,
        )
        summary = {"set": set_name, "model_load_s": round(load_s, 1), **stats.as_dict()}
        print(json.dumps(summary, indent=2))
        log.info("summary %s", summary)
        if args.time:
            project(stats, cfg)
            break
        if stats.stopped_reason:
            print(f"STOPPED EARLY: {stats.stopped_reason}. Re-run the same command to resume.", file=sys.stderr)
            rc = 4
            break
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
