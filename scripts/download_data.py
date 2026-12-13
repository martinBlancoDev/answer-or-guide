"""Resumable, idempotent download + extraction of the VizWiz files used in this project.

See scripts/download.md for the human-readable version (URLs, sizes, checksums, layout).

Safety rules (so it never corrupts someone else's download):
  * A file whose size already equals the expected size is "complete" and is never re-downloaded
    (small files are also checked against a known sha256).
  * Our own downloads are written to ``<name>.part`` (guarded by ``<name>.lock``) and renamed
    only when complete; an interrupted ``.part`` is resumed with an HTTP Range request.
  * An INCOMPLETE file under the final name (e.g. written by another tool such as curl) is never
    touched by default. If it was modified in the last ``--busy-seconds`` (default 300 s) it is
    reported as "in progress elsewhere" and skipped even with ``--resume-partial``.
  * Archives are extracted only when complete, with path-traversal checks; files that already
    exist with the right size are skipped (re-running is cheap). Extraction is skipped if the
    target folder received files in the last ``--busy-seconds`` (another extraction running).

Usage (from the repo root):
  uv run python scripts/download_data.py --status                 # show what is present
  uv run python scripts/download_data.py                          # annotations: download + extract
  uv run python scripts/download_data.py --what images-val        # val images (3.49 GB) + extract
  uv run python scripts/download_data.py --what images-train      # train images (11.3 GB) + extract
  uv run python scripts/download_data.py --what all --no-extract  # everything we use, no extraction
  uv run python scripts/download_data.py --verify                 # sha256 of every present file
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import logging
import os
import shutil
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import requests
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data import data_root, load_paths_config  # noqa: E402

BASE = "https://vizwiz.cs.colorado.edu"
USER_AGENT = "answer-or-guide-dataset-downloader/0.1 (research reproducibility)"
CHUNK = 1 << 20
SMALL_FILE_LIMIT = 100 << 20  # always sha256-verify files below 100 MB


@dataclass(frozen=True)
class RemoteFile:
    key: str
    url: str
    filename: str  # name under <root>/raw/
    size: int  # bytes (Content-Length observed 2026-12-13)
    sha256: str | None  # None for the big image archives (not computed)
    extract_to: str | None  # layout key in configs/paths.yaml, or None
    kind: str  # "zip" | "file"


FILES: dict[str, RemoteFile] = {
    f.key: f
    for f in [
        RemoteFile(
            "vqa_annotations",
            f"{BASE}/VizWiz_final/vqa_data/Annotations.zip",
            "Annotations.zip",
            1_711_273,
            "dbc32fc1e3f1b1039aea906030d569d6c238b4ddb2eea5e3453a6a565c829ec9",
            "annotations_vqa",
            "zip",
        ),
        # Saved under a different local name: the server name "annotations.zip" would collide
        # with "Annotations.zip" on case-insensitive file systems (Windows, macOS).
        RemoteFile(
            "quality_annotations",
            f"{BASE}/VizWiz_final/image_quality/annotations.zip",
            "quality_annotations.zip",
            303_584,
            "98565ce98b24da332d054eafbf877ac6aae50a8e486d033a0ea6f81b315a4875",
            "annotations_quality",
            "zip",
        ),
        RemoteFile(
            "quality_csv",
            f"{BASE}/VizWiz_all_answers/VizWiz_quality_issues_train_val_test.csv",
            "VizWiz_quality_issues_train_val_test.csv",
            14_484_874,
            "523e4caa80aabd15889a340b7faca965d568ec0388b61bae7983bb5710436d44",
            "annotations_quality",
            "file",
        ),
        RemoteFile(
            "images_val",
            f"{BASE}/VizWiz_final/images/val.zip",
            "val.zip",
            3_488_913_457,
            None,
            "images_val",
            "zip",
        ),
        RemoteFile(
            "images_train",
            f"{BASE}/VizWiz_final/images/train.zip",
            "train.zip",
            11_298_421_598,
            None,
            "images_train",
            "zip",
        ),
        RemoteFile(
            "images_test",
            f"{BASE}/VizWiz_final/images/test.zip",
            "test.zip",
            3_975_272_799,
            None,
            "images_test",
            "zip",
        ),
    ]
}

GROUPS: dict[str, list[str]] = {
    "annotations": ["vqa_annotations", "quality_annotations", "quality_csv"],
    "images-val": ["images_val"],
    "images-train": ["images_train"],
    "images-test": ["images_test"],  # not used by the study; listed for completeness
    "all": ["vqa_annotations", "quality_annotations", "quality_csv", "images_val", "images_train"],
}

log = logging.getLogger("download_data")


def setup_logging() -> None:
    (REPO_ROOT / "logs").mkdir(exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    fh = logging.FileHandler(REPO_ROOT / "logs" / "download_data.log", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(fh)
    log.addHandler(sh)
    log.setLevel(logging.INFO)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def remote_size(url: str) -> int | None:
    try:
        r = requests.head(url, allow_redirects=True, timeout=30, headers={"User-Agent": USER_AGENT})
        r.raise_for_status()
        return int(r.headers["Content-Length"])
    except (requests.RequestException, KeyError, ValueError) as e:
        log.warning("HEAD %s failed (%s); using the size recorded in the manifest", url, e)
        return None


def seconds_since_modified(path: Path) -> float:
    return time.time() - path.stat().st_mtime


def status_of(f: RemoteFile, raw: Path, busy_seconds: float) -> str:
    """complete | missing | in_progress_elsewhere | partial | locked | oversize | part_resumable."""
    dest = raw / f.filename
    lock = raw / (f.filename + ".lock")
    part = raw / (f.filename + ".part")
    if lock.exists():
        return "locked"
    if dest.exists():
        size = dest.stat().st_size
        if size == f.size:
            return "complete"
        if size > f.size:
            return "oversize"
        if seconds_since_modified(dest) < busy_seconds:
            return "in_progress_elsewhere"
        return "partial"
    if part.exists():
        if seconds_since_modified(part) < busy_seconds:
            return "in_progress_elsewhere"
        return "part_resumable"
    return "missing"


def _stream_to(url: str, target: Path, expected: int) -> None:
    """Append-download ``url`` into ``target`` from its current size (HTTP Range), with retries."""
    for attempt in range(1, 6):
        offset = target.stat().st_size if target.exists() else 0
        if offset == expected:
            return
        headers = {"User-Agent": USER_AGENT}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            with requests.get(url, stream=True, timeout=60, headers=headers) as r:
                if offset and r.status_code == 200:  # server ignored Range: start over
                    log.warning("server ignored Range for %s; restarting from 0", url)
                    offset = 0
                    mode = "wb"
                elif offset and r.status_code == 206:
                    mode = "ab"
                else:
                    r.raise_for_status()
                    mode = "wb"
                with open(target, mode) as out, tqdm(
                    total=expected, initial=offset, unit="B", unit_scale=True, desc=target.name
                ) as bar:
                    for chunk in r.iter_content(CHUNK):
                        out.write(chunk)
                        bar.update(len(chunk))
            if target.stat().st_size == expected:
                return
            log.warning("short read for %s (%d / %d bytes); retrying", url, target.stat().st_size, expected)
        except requests.RequestException as e:
            log.warning("attempt %d for %s failed: %s", attempt, url, e)
        time.sleep(min(60, 5 * attempt))
    raise RuntimeError(f"could not download {url} after 5 attempts")


def download(f: RemoteFile, raw: Path, busy_seconds: float, resume_partial: bool) -> bool:
    """Ensure ``raw/f.filename`` is complete. Returns True if the file is complete afterwards."""
    st = status_of(f, raw, busy_seconds)
    dest = raw / f.filename
    if st == "complete":
        log.info("[skip] %s complete (%d bytes)", f.filename, f.size)
        return verify_small(f, dest)
    if st == "in_progress_elsewhere":
        log.info("[skip] %s is being written by another process (modified < %ds ago); not touching it",
                 f.filename, busy_seconds)
        return False
    if st == "locked":
        log.info("[skip] %s.lock exists: another download_data.py run owns it (delete the lock if stale)",
                 f.filename)
        return False
    if st == "oversize":
        log.error("[error] %s is larger than expected (%d > %d); inspect it manually", f.filename,
                  dest.stat().st_size, f.size)
        return False
    if st == "partial" and not resume_partial:
        log.info("[skip] %s is incomplete (%d / %d bytes) and was not written by this script; "
                 "re-run with --resume-partial to continue it in place", f.filename, dest.stat().st_size, f.size)
        return False

    size = remote_size(f.url)
    if size is not None and size != f.size:
        log.warning("server size for %s is %d (manifest: %d): the file changed upstream; "
                    "checksums in scripts/download.md may be stale", f.filename, size, f.size)
        f = dataclasses.replace(f, size=size, sha256=None)

    raw.mkdir(parents=True, exist_ok=True)
    lock = raw / (f.filename + ".lock")
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        log.info("[skip] %s.lock appeared; another run is downloading it", f.filename)
        return False
    try:
        os.write(fd, f"pid={os.getpid()} started={time.strftime('%Y-%m-%dT%H:%M:%S')}\n".encode())
        os.close(fd)
        target = dest if st == "partial" else raw / (f.filename + ".part")
        log.info("[get] %s -> %s", f.url, target)
        _stream_to(f.url, target, f.size)
        if target != dest:
            if f.sha256 and f.size <= SMALL_FILE_LIMIT and sha256_of(target) != f.sha256:
                log.error("[error] sha256 mismatch for %s; kept as %s", f.filename, target)
                return False
            target.replace(dest)
        log.info("[done] %s (%d bytes)", f.filename, f.size)
        return verify_small(f, dest)
    finally:
        lock.unlink(missing_ok=True)


def verify_small(f: RemoteFile, dest: Path) -> bool:
    if f.sha256 and f.size <= SMALL_FILE_LIMIT:
        got = sha256_of(dest)
        if got != f.sha256:
            log.error("[error] sha256 mismatch for %s: %s (expected %s)", f.filename, got, f.sha256)
            return False
    return True


def _safe_members(zf: zipfile.ZipFile, target: Path) -> list[tuple[zipfile.ZipInfo, Path]]:
    target_resolved = target.resolve()
    out = []
    for info in zf.infolist():
        if info.is_dir():
            continue
        name = info.filename.replace("\\", "/")
        if name.startswith("/") or ".." in name.split("/") or ":" in name:
            raise ValueError(f"unsafe path in archive: {info.filename!r}")
        if name.startswith("__MACOSX/"):
            continue
        dest = (target / name).resolve()
        if target_resolved not in dest.parents:
            raise ValueError(f"unsafe path in archive: {info.filename!r}")
        out.append((info, dest))
    return out


def extract_zip(zip_path: Path, target: Path, top_dir: str | None = None) -> None:
    """Extract ``zip_path`` into ``target``. If every member lives under ``top_dir/``
    (e.g. ``val/``), extract into ``target.parent`` instead so files land in ``target``."""
    with zipfile.ZipFile(zip_path) as zf:
        names = [i.filename.replace("\\", "/") for i in zf.infolist() if not i.is_dir()]
        names = [n for n in names if not n.startswith("__MACOSX/")]
        base = target
        if top_dir and names and all(n.startswith(f"{top_dir}/") for n in names):
            base = target.parent
        base.mkdir(parents=True, exist_ok=True)
        members = _safe_members(zf, base)
        todo = [(i, d) for i, d in members if not (d.exists() and d.stat().st_size == i.file_size)]
        log.info("[extract] %s -> %s (%d files, %d already present)", zip_path.name, base,
                 len(members), len(members) - len(todo))
        for info, dest in tqdm(todo, desc=f"extract {zip_path.name}", unit="file", disable=len(todo) < 50):
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(dest, "wb") as out:
                shutil.copyfileobj(src, out, CHUNK)


def recently_written(directory: Path, busy_seconds: float) -> bool:
    """True if ``directory`` (or a file directly in it) was modified in the last ``busy_seconds``.

    The folder's own mtime changes whenever an entry is added, which also catches extractors
    (e.g. ``unzip``) that restore the archived file timestamps.
    """
    if not directory.is_dir():
        return False
    cutoff = time.time() - busy_seconds
    if directory.stat().st_mtime > cutoff:
        return True
    with os.scandir(directory) as it:
        return any(e.is_file() and e.stat().st_mtime > cutoff for e in it)


def extract(f: RemoteFile, root: Path, raw: Path, busy_seconds: float = 300.0) -> bool:
    layout = load_paths_config()["layout"]
    rel = layout.get(f.extract_to) if f.extract_to else None
    if rel is None and f.extract_to and f.extract_to.startswith("images_"):
        rel = f"images/{f.extract_to.split('_', 1)[1]}"
    if rel is None:
        return True
    target = root / rel
    src = raw / f.filename
    if f.kind == "zip" and f.extract_to.startswith("images_") and recently_written(target, busy_seconds):
        log.info("[skip] %s: files were written < %ds ago (another extraction in progress?); "
                 "not extracting %s now", target, busy_seconds, f.filename)
        return False
    if f.kind == "zip":
        top = f.extract_to.split("_", 1)[1] if f.extract_to.startswith("images_") else None
        extract_zip(src, target, top_dir=top)
    else:
        target.mkdir(parents=True, exist_ok=True)
        dest = target / f.filename
        if dest.exists() and dest.stat().st_size == src.stat().st_size:
            log.info("[skip] %s already copied", dest)
        else:
            shutil.copy2(src, dest)
            log.info("[copy] %s -> %s", src.name, dest)
    return True


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--what", choices=sorted(GROUPS), default="annotations")
    p.add_argument("--root", type=Path, default=None, help="data root (default: VIZWIZ_ROOT or configs/paths.yaml)")
    p.add_argument("--status", action="store_true", help="only report the status of every known file")
    p.add_argument("--verify", action="store_true", help="print sha256 of every present file (slow for images)")
    p.add_argument("--no-extract", action="store_true")
    p.add_argument("--resume-partial", action="store_true",
                   help="continue an incomplete final-name file that is NOT being written right now")
    p.add_argument("--busy-seconds", type=float, default=300.0,
                   help="a file modified more recently than this is treated as in progress elsewhere")
    args = p.parse_args(argv)
    setup_logging()

    root = data_root(args.root)
    raw = root / load_paths_config()["layout"]["raw"]
    log.info("data root: %s", root)

    if args.status or args.verify:
        for f in FILES.values():
            st = status_of(f, raw, args.busy_seconds)
            dest = raw / f.filename
            size = dest.stat().st_size if dest.exists() else 0
            line = f"{f.filename:45s} {st:22s} {size:>14,d} / {f.size:>14,d} bytes"
            if args.verify and st == "complete":
                got = sha256_of(dest)
                ok = "" if f.sha256 is None else (" OK" if got == f.sha256 else " MISMATCH")
                line += f"  sha256={got}{ok}"
            log.info(line)
        return 0

    ok_all = True
    for key in GROUPS[args.what]:
        f = FILES[key]
        ok = download(f, raw, args.busy_seconds, args.resume_partial)
        ok_all &= ok
        if ok and not args.no_extract:
            ok_all &= extract(f, root, raw, args.busy_seconds)
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
