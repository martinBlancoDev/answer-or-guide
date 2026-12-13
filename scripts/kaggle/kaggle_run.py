"""Run the LFM2.5-VL-1.6B study arm on a Kaggle GPU (Track D fallback route).

Run from the root of a clone of the project repo inside a Kaggle notebook (GPU, Internet ON):

    python scripts/kaggle/kaggle_run.py setup                       # llama.cpp CUDA + GGUF + VizWiz val
    python scripts/kaggle/kaggle_run.py time --n 20                 # timing check first (no cache writes)
    python scripts/kaggle/kaggle_run.py run --split eval.json --max-hours 10.5
    python scripts/kaggle/kaggle_run.py package                     # -> /kaggle/working/lfm_cache_<stamp>.zip

What is reused unchanged from the repo (so Kaggle outputs are identical in format to local ones):
* data download + verified extraction: scripts/download_data.py (official vizwiz.cs.colorado.edu URLs);
* image preprocessing: src/images.prepare (settings from configs/models.yaml: long edge 1024, EXIF "ignore",
  JPEG q90 4:2:0) - called by the runner;
* prompts (src/prompts), client (src/models/llama_local, sampling from configs/local_model.yaml),
  cache records (src/cache) - all through `python -m src.runner`, exactly like the local run.
Only the server differs: llama.cpp built for CUDA, all layers + the vision projector on the GPU.

Privacy: images, preprocessed copies, weights and binaries live under /tmp/aog (NOT saved as notebook
output). Only results/cache (model outputs), logs and a manifest end up in /kaggle/working. Keep the
notebook and its output PRIVATE: outputs may transcribe private text from blind users' photos.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

TMP = Path(os.environ.get("AOG_TMP", "/tmp/aog"))
VIZWIZ_ROOT = TMP / "vizwiz"
LLAMA_DIR = TMP / "llama.cpp"
MODEL_DIR = TMP / "models" / "lfm2.5-vl-1.6b"
OUT_DIR = Path(os.environ.get("AOG_OUT", "/kaggle/working"))
SELECTED = LLAMA_DIR / "selected.json"

LLAMA_TAG = "b13171"  # same build as the local winget install (docs/local_model.md)
GH = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}"
PREBUILT = [  # (file, sha256 from the GitHub release API)
    (f"llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz",
     "cf3216ad10c759152cefae78fd99ed06c3463a0fbe0ca90d03acf237cf666742"),
    (f"cudart-llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz",
     "ae71fc04fd352174d58f64280ffec8fef0b082e78abab54cf32b711581878699"),
]


# ------------------------------------------------------------------------------------------ utils
def sh(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess:
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=True, **kw)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, sha256: str | None = None) -> Path:
    import requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        tmp = dest.with_suffix(dest.suffix + ".part")
        with requests.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(tmp, "wb") as fh:
                for chunk in r.iter_content(1 << 20):
                    fh.write(chunk)
        tmp.replace(dest)
    if sha256 and sha256_of(dest) != sha256:
        dest.unlink()
        raise RuntimeError(f"sha256 mismatch for {dest.name}")
    return dest


def local_cfg() -> dict[str, Any]:
    import yaml

    with open(REPO / "configs" / "local_model.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def gpu_info() -> dict[str, str]:
    q = "name,driver_version,compute_cap,memory.total"
    out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True).stdout.strip().splitlines()
    name, driver, cc, mem = [x.strip() for x in out[0].split(",")]
    return {"name": name, "driver": driver, "compute_cap": cc, "memory": mem, "count": str(len(out))}


def locked_version(package: str) -> str | None:
    """Exact version of `package` in uv.lock (the local environment)."""
    lines = (REPO / "uv.lock").read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        if line.strip() == f'name = "{package}"' and i + 1 < len(lines) and lines[i + 1].startswith("version"):
            return lines[i + 1].split('"')[1]
    return None


def ensure_pillow() -> str:
    """Install the Pillow version of uv.lock: JPEG bytes from src.images.prepare depend on it."""
    import importlib.metadata as md

    want = locked_version("pillow")
    have = md.version("pillow")
    if want and have != want:
        sh([sys.executable, "-m", "pip", "install", "-q", f"pillow=={want}"])
        have = want
    print(f"Pillow {have} (uv.lock: {want})")
    return have


def server_env(sel: dict[str, Any]) -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")  # one GPU: a 1.6B model gains nothing from a 2-GPU split
    if sel.get("ld_library_path"):
        env["LD_LIBRARY_PATH"] = sel["ld_library_path"] + ":" + env.get("LD_LIBRARY_PATH", "")
    return env


def has_cuda_device(exe: str, env: dict[str, str]) -> bool:
    r = subprocess.run([exe, "--list-devices"], capture_output=True, text=True, env=env, timeout=120)
    print(r.stdout + r.stderr)
    return r.returncode == 0 and "CUDA0" in (r.stdout + r.stderr)


# ------------------------------------------------------------------------------------------ setup
def setup_llama(force_build: bool = False) -> dict[str, Any]:
    if SELECTED.exists() and not force_build:
        sel = json.loads(SELECTED.read_text())
        if Path(sel["exe"]).exists():
            print(f"llama-server already set up: {sel}")
            return sel
    LLAMA_DIR.mkdir(parents=True, exist_ok=True)
    gpu = gpu_info()
    print(f"GPU: {gpu}")

    if not force_build:  # 1) official prebuilt CUDA 12.8 binaries (fast; may need a recent driver / glibc)
        try:
            pre = LLAMA_DIR / "prebuilt"
            for name, sha in PREBUILT:
                tgz = download(f"{GH}/{name}", LLAMA_DIR / "dl" / name, sha)
                with tarfile.open(tgz) as tf:  # official archive, sha256-verified above
                    try:
                        tf.extractall(pre, filter="data")
                    except TypeError:  # Python without extraction filters
                        tf.extractall(pre)
            exe = next(pre.rglob("llama-server"))
            libdirs = sorted({str(p.parent) for p in pre.rglob("*.so*")})
            sel = {"method": "prebuilt", "exe": str(exe), "ld_library_path": ":".join(libdirs)}
            env = server_env(sel)
            if has_cuda_device(str(exe), env):
                SELECTED.write_text(json.dumps(sel, indent=1))
                return sel
            print("Prebuilt binary does not see a CUDA device -> building from source.")
        except Exception as exc:  # noqa: BLE001 - fall back to a source build
            print(f"Prebuilt route failed ({type(exc).__name__}: {exc}) -> building from source.")

    # 2) source build for this GPU's architecture (e.g. T4 = 7.5 -> "75")
    arch = gpu["compute_cap"].replace(".", "")
    src = LLAMA_DIR / "src"
    if not src.exists():
        sh(["git", "clone", "--depth", "1", "--branch", LLAMA_TAG, "https://github.com/ggml-org/llama.cpp", str(src)])
    t0 = time.time()
    sh(["cmake", "-S", str(src), "-B", str(src / "build"), "-DCMAKE_BUILD_TYPE=Release",
        "-DGGML_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={arch}", "-DGGML_NATIVE=OFF",
        "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_OPENSSL=OFF"])
    sh(["cmake", "--build", str(src / "build"), "--config", "Release", "--target", "llama-server",
        "-j", str(os.cpu_count() or 4)])
    exe = src / "build" / "bin" / "llama-server"
    sel = {"method": f"source build (CUDA arch {arch})", "exe": str(exe), "ld_library_path": str(exe.parent),
           "build_minutes": round((time.time() - t0) / 60, 1)}
    if not has_cuda_device(str(exe), server_env(sel)):
        raise RuntimeError("Source-built llama-server sees no CUDA device. Is the notebook's accelerator a GPU?")
    SELECTED.write_text(json.dumps(sel, indent=1))
    print(f"Built in {sel['build_minutes']} min.")
    return sel


def setup_model() -> dict[str, str]:
    from huggingface_hub import hf_hub_download

    w = local_cfg()["weights"]
    out = {}
    for f, sha in ((w["model_file"], w["model_sha256"]), (w["mmproj_file"], w["mmproj_sha256"])):
        p = Path(hf_hub_download(w["hf_repo"], f, revision=w["hf_revision"], local_dir=MODEL_DIR))
        got = sha256_of(p)
        if got != sha:
            raise RuntimeError(f"sha256 mismatch for {f}: {got} != {sha}")
        out[f] = got
        print(f"OK {f} sha256={got}")
    return out


def setup_data(keep_zip: bool) -> None:
    VIZWIZ_ROOT.mkdir(parents=True, exist_ok=True)
    for what in ("annotations", "images-val"):  # Track A's verified downloader, official URLs
        sh([sys.executable, str(REPO / "scripts" / "download_data.py"), "--what", what, "--root", str(VIZWIZ_ROOT)],
           cwd=REPO)
    n = len(list((VIZWIZ_ROOT / "images" / "val").glob("*.jpg")))
    print(f"val images: {n}")
    if not keep_zip:
        for z in (VIZWIZ_ROOT / "raw").glob("val.zip"):
            z.unlink()
            print(f"deleted {z} to free disk")


# ------------------------------------------------------------------------------------------ server
def start_server() -> subprocess.Popen | None:
    from src.models.llama_local import LlamaLocalClient

    client = LlamaLocalClient()
    if client.is_healthy():
        print("llama-server already healthy")
        return None
    sel = json.loads(SELECTED.read_text())
    cfg = local_cfg()
    s, sp, w = cfg["server"], cfg["sampling"], cfg["weights"]
    logs = REPO / "logs"
    logs.mkdir(exist_ok=True)
    args = [sel["exe"], "-m", str(MODEL_DIR / w["model_file"]), "--mmproj", str(MODEL_DIR / w["mmproj_file"]),
            "--host", "127.0.0.1", "--port", str(s["port"]), "-c", str(s["ctx_size"]), "-t", str(s["threads"]),
            "-np", str(s["parallel"]), "-ngl", "99",  # GPU: all layers; mmproj offloaded by default
            "-to", str(s["server_timeout_s"]), "--no-webui",
            "--temp", str(sp["temperature"]), "--min-p", str(sp["min_p"]), "--repeat-penalty", str(sp["repeat_penalty"]),
            "--log-file", str(logs / "llama_server.log")]
    print("+", " ".join(args), flush=True)
    proc = subprocess.Popen(args, env=server_env(sel), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    client.wait_until_healthy(timeout_s=float(s["startup_timeout_s"]))
    sel["build_info"] = (client.server_props() or {}).get("build_info")
    SELECTED.write_text(json.dumps(sel, indent=1))
    print(f"llama-server healthy (PID {proc.pid}); build: {sel['build_info']}")
    return proc


def stop_server(proc: subprocess.Popen | None) -> None:
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()


# ------------------------------------------------------------------------------------------ run
def counts(model_id: str) -> dict[str, Counter]:
    from src.cache import ResponseCache

    cache = ResponseCache()
    out = {}
    for c in ("C1_plain", "C2_abstain", "C3_guide"):
        out[c] = Counter(ok=len(cache.successes(model_id, c)), failed=len(cache.failures(model_id, c)))
    return out


def run(args: argparse.Namespace) -> int:
    model_id = local_cfg()["model_id"]
    if args.resume_from:
        sys.path.insert(0, str(Path(__file__).parent))
        from merge_cache import merge

        print("Restoring earlier Kaggle output:", dict(merge(Path(args.resume_from), include_errors=False)))
    proc = start_server()
    env = dict(os.environ, VIZWIZ_ROOT=str(VIZWIZ_ROOT), PYTHONIOENCODING="utf-8")
    cmd = [sys.executable, "-m", "src.runner", "--split", args.split, "--models", model_id,
           "--conditions", *args.conditions, "--confirm"]
    if args.limit:
        cmd += ["--limit", str(args.limit)]
    print("+", " ".join(cmd), flush=True)
    deadline = args.max_hours * 3600
    t0 = time.time()
    runner = subprocess.Popen(cmd, cwd=REPO, env=env)
    try:
        rc = runner.wait(timeout=deadline)
    except subprocess.TimeoutExpired:
        print(f"Time budget of {args.max_hours} h reached: stopping the runner (every finished item is already cached).")
        runner.send_signal(signal.SIGINT)
        try:
            rc = runner.wait(60)
        except subprocess.TimeoutExpired:
            runner.kill()
            rc = -9
    finally:
        stop_server(proc)
    print(f"runner exit code {rc} after {(time.time() - t0) / 3600:.2f} h; cached: "
          + json.dumps({c: dict(v) for c, v in counts(model_id).items()}))
    return 0 if rc in (0, -9, -2) else rc


def time_items(args: argparse.Namespace) -> int:
    """Start the GPU server and run scripts/time_local.py (timings only for real images)."""
    proc = start_server()
    env = dict(os.environ, VIZWIZ_ROOT=str(VIZWIZ_ROOT), PYTHONIOENCODING="utf-8")
    try:
        cmd = [sys.executable, str(REPO / "scripts" / "time_local.py"), "--split", str(REPO / "data" / "splits" / args.split),
               "--n", str(args.n), "--out", str(REPO / "logs" / "time_local_kaggle.jsonl")]
        print("+", " ".join(cmd), flush=True)
        return subprocess.run(cmd, cwd=REPO, env=env).returncode
    finally:
        stop_server(proc)


def package(args: argparse.Namespace) -> Path:
    """Zip results/cache/<model_id>/*.jsonl + manifest.json into OUT_DIR (no images, no weights)."""
    from src.cache import ResponseCache

    cfg = local_cfg()
    model_id = cfg["model_id"]
    cache_dir = REPO / "results" / "cache" / model_id
    files = sorted(cache_dir.glob("*.jsonl"))
    if not files:
        raise SystemExit(f"No cache files in {cache_dir}")
    cache = ResponseCache()
    per_cond: dict[str, Any] = {}
    versions: set[str] = set()
    for f in files:
        succ = cache.successes(model_id, f.stem)
        lat = [r["latency_ms"] for r in succ.values() if r.get("latency_ms")]
        versions |= {r["prompt_version"] for r in succ.values()}
        per_cond[f.stem] = {"successes": len(succ), "failures": len(cache.failures(model_id, f.stem)),
                            "mean_latency_s": round(sum(lat) / len(lat) / 1000, 2) if lat else None}
    sel = json.loads(SELECTED.read_text()) if SELECTED.exists() else {}
    w = cfg["weights"]
    # sha256 of the first 20 preprocessed inputs: lets merge_cache.py check that Kaggle fed the model
    # byte-identical images (hashes reveal nothing about the image content).
    import PIL

    from src.images import default_out_dir

    os.environ["VIZWIZ_ROOT"] = str(VIZWIZ_ROOT)
    pre_dir = default_out_dir()
    qids = sorted({r["question_id"] for f in files for r in cache.successes(model_id, f.stem).values()})[:20]
    pre_hashes = {q: sha256_of(pre_dir / f"{q}.jpg") for q in qids if (pre_dir / f"{q}.jpg").exists()}
    settings_file = pre_dir / "_settings.json"
    preprocessing = json.loads(settings_file.read_text()) if settings_file.exists() else {"pillow_version": PIL.__version__}
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_id": model_id,
        "repo_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip(),
        "repo_dirty": bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO,
                                          capture_output=True, text=True).stdout.strip()),
        "llama_tag": LLAMA_TAG,
        "llama_server_build": sel.get("build_info") or sel.get("method"),
        "llama_install": sel,
        "gpu": gpu_info() if shutil.which("nvidia-smi") else None,
        "weights": {"hf_repo": w["hf_repo"], "hf_revision": w["hf_revision"],
                    "sha256": {f: sha256_of(MODEL_DIR / f) for f in (w["model_file"], w["mmproj_file"])
                               if (MODEL_DIR / f).exists()}},
        "sampling": cfg["sampling"],
        "preprocessing": preprocessing,
        "preprocessed_sha256": pre_hashes,
        "prompt_versions": sorted(versions),
        "per_condition": per_cond,
    }
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"lfm_cache_{stamp}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            zf.write(f, f"cache/{model_id}/{f.name}")
        zf.writestr("manifest.json", json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    print(f"\nWrote {out}. Download it from the notebook's Output tab; then locally:\n"
          f"  uv run python scripts/kaggle/merge_cache.py {out.name} --dry-run")
    return out


# ------------------------------------------------------------------------------------------ main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("setup", help="llama.cpp (CUDA) + verified GGUF + VizWiz val (official URLs)")
    s.add_argument("--force-build", action="store_true", help="skip the prebuilt binary, build from source")
    s.add_argument("--keep-zip", action="store_true", help="keep raw/val.zip after extraction (3.5 GB)")
    s.add_argument("--skip-data", action="store_true")
    r = sub.add_parser("run", help="start the GPU server and run src.runner for the local model")
    r.add_argument("--split", default="eval.json", help="file in data/splits/")
    r.add_argument("--limit", type=int, help="first N items (e.g. 20 for a timing check)")
    r.add_argument("--conditions", nargs="+", default=["C1_plain", "C2_abstain", "C3_guide"])
    r.add_argument("--max-hours", type=float, default=10.5, help="stop cleanly before Kaggle's session limit")
    r.add_argument("--resume-from", help="dir/zip of an earlier lfm_cache output (attached as Kaggle input)")
    t = sub.add_parser("time", help="timing check with scripts/time_local.py (no cache writes)")
    t.add_argument("--split", default="pilot.json")
    t.add_argument("--n", type=int, default=20)
    sub.add_parser("package", help="zip the cache + manifest into /kaggle/working")
    args = ap.parse_args(argv)

    if args.cmd == "setup":
        ensure_pillow()
        sel = setup_llama(args.force_build)
        setup_model()
        if not args.skip_data:
            setup_data(args.keep_zip)
        print(f"Setup done. llama-server: {sel}")
        return 0
    if args.cmd == "run":
        return run(args)
    if args.cmd == "time":
        return time_items(args)
    package(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
