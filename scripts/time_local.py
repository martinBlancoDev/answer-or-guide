"""Time the local LFM2.5-VL-1.6B server (llama.cpp) and project the full-run wall time.

Start the server first:  powershell -ExecutionPolicy Bypass -File scripts\\serve_llama.ps1

Real VizWiz items (default): times N items of a split file x conditions, with the project's real
prompts (src.prompts) and preprocessing (src.images.prepare, long edge <= 1024 px).
PRIVACY: for real images only timings / token counts are written; the model's text is NOT stored or
printed (it may transcribe private text from blind users' photos) unless --save-text is given.

    uv run python scripts/time_local.py --split data/splits/pilot.json --n 20
    uv run python scripts/time_local.py --synthetic          # 3 synthetic images, prints answers

Output: per-call JSONL (logs/time_local_<mode>.jsonl, resumable with --resume), a summary JSON
(logs/time_local_<mode>_summary.json) and a printed table + projection for 1500 and 500 items.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.llama_local import LlamaLocalClient  # noqa: E402

CONDITIONS = ("C1_plain", "C2_abstain", "C3_guide")
LOGS = REPO_ROOT / "logs"
log = logging.getLogger("time_local")


# ----------------------------------------------------------------------------- items
def synthetic_items(out_dir: Path) -> list[dict[str, Any]]:
    """Three synthetic 'photos' of a milk label: clear, blurred, dark (long edge 1024 px)."""
    from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = 1024, 768
    im = Image.new("RGB", (w, h), (236, 232, 220))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((212, 104, 812, 664), radius=40, fill=(250, 250, 250), outline=(30, 80, 160), width=10)
    font = None
    for name in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf"):
        try:
            font = ImageFont.truetype(name, 150)
            small = ImageFont.truetype(name, 56)
            break
        except OSError:
            continue
    if font is None:
        font = ImageFont.load_default(size=150)
        small = ImageFont.load_default(size=56)
    d.text((512, 330), "MILK", fill=(20, 60, 150), font=font, anchor="mm")
    d.text((512, 500), "2% REDUCED FAT", fill=(200, 30, 30), font=small, anchor="mm")
    variants = {
        "synthetic_clear": im,
        "synthetic_blurred": im.filter(ImageFilter.GaussianBlur(radius=14)),
        "synthetic_dark": ImageEnhance.Brightness(im).enhance(0.08),
    }
    items = []
    for qid, img in variants.items():
        p = out_dir / f"{qid}.jpg"
        img.save(p, format="JPEG", quality=90)
        items.append({"question_id": qid, "image": p, "question": "What does this label say?"})
    return items


def warmup_image(out_dir: Path) -> Path:
    """A synthetic 1024x768 image used only for the untimed warm-up request."""
    from PIL import Image, ImageDraw

    out_dir.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (1024, 768), (120, 140, 160))
    d = ImageDraw.Draw(im)
    for k in range(0, 1024, 64):
        d.line((k, 0, 1024 - k, 768), fill=(200, 180, 90), width=6)
    p = out_dir / "warmup.jpg"
    im.save(p, format="JPEG", quality=90)
    return p


def real_items(split: Path, n: int) -> list[dict[str, Any]]:
    from src import data
    from src.images import prepare

    if split.exists():
        qids = list(json.loads(split.read_text(encoding="utf-8")))[:n]
    else:  # fallback agreed with the orchestrator: first N val images by sorted filename
        val_dir = data.layout_path("images_val")
        qids = sorted(p.stem for p in val_dir.glob("VizWiz_val_*.jpg"))[:n]
        log.warning("%s not found; using the first %d val images by filename", split, len(qids))
    vqa = data.load_vqa("val").set_index("question_id")
    items = []
    for qid in qids:
        prepared = prepare(data.image_path(qid))  # identical preprocessed file for every model
        items.append({"question_id": qid, "image": prepared, "question": str(vqa.loc[qid, "question"])})
    return items


# ----------------------------------------------------------------------------- server memory
def server_memory() -> dict[str, Any]:
    """Best-effort RAM of the llama-server process/container (MB)."""
    state_file = LOGS / "llama_server.state.json"
    state = {}
    if state_file.exists():
        try:
            state = json.loads(state_file.read_text(encoding="utf-8-sig"))
        except ValueError:
            state = {}
    try:
        if sys.platform.startswith("linux"):  # e.g. Kaggle: peak RSS from /proc + GPU memory from nvidia-smi
            pid = subprocess.run(["pgrep", "-f", "llama-server"], capture_output=True, text=True).stdout.split()[0]
            status = Path(f"/proc/{pid}/status").read_text()
            kb = {ln.split(":")[0]: int(ln.split()[1]) for ln in status.splitlines() if ln.startswith(("VmHWM", "VmRSS"))}
            gpu = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                                 capture_output=True, text=True).stdout.strip()
            return {"backend": "linux", "pid": int(pid), "peak_mb": round(kb["VmHWM"] / 1024, 1),
                    "current_mb": round(kb["VmRSS"] / 1024, 1), "gpu_apps": gpu, "scope": "process RSS"}
        if state.get("backend") == "docker":
            name = state.get("container", "aog-llama-server")
            peak = subprocess.run(["docker", "exec", name, "cat", "/sys/fs/cgroup/memory.peak"],
                                  capture_output=True, text=True, timeout=20)
            cur = subprocess.run(["docker", "exec", name, "cat", "/sys/fs/cgroup/memory.current"],
                                 capture_output=True, text=True, timeout=20)
            return {"backend": "docker", "peak_mb": round(int(peak.stdout.strip()) / 2**20, 1),
                    "current_mb": round(int(cur.stdout.strip()) / 2**20, 1), "scope": "container cgroup"}
        # Working set (+ peak) of the process, and the GPU shared memory it holds (iGPU/Vulkan allocations
        # live in shared system RAM and are not part of the working set).
        ps = ("$p = Get-Process -Name llama-server -ErrorAction Stop | Select-Object -First 1; "
              "$g = (Get-Counter \"\\GPU Process Memory(pid_$($p.Id)_*)\\Shared Usage\" -ErrorAction SilentlyContinue)"
              ".CounterSamples | Measure-Object CookedValue -Sum; "
              "'{0} {1} {2} {3}' -f $p.Id, $p.WorkingSet64, $p.PeakWorkingSet64, [int64]$g.Sum")
        r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=60)
        pid, ws, peak, gpu_shared = r.stdout.split()[:4]
        return {"backend": "native", "pid": int(pid), "peak_mb": round(int(peak) / 2**20, 1),
                "current_mb": round(int(ws) / 2**20, 1), "gpu_shared_mb": round(int(gpu_shared) / 2**20, 1),
                "scope": "process working set (+ GPU shared memory, current)"}
    except Exception as exc:  # noqa: BLE001 - diagnostics only
        return {"error": f"{type(exc).__name__}: {exc}"}


# ----------------------------------------------------------------------------- stats
def _pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    k = max(0, min(len(xs) - 1, round(q * (len(xs) - 1))))
    return xs[k]


def summarize(records: list[dict[str, Any]], conditions: list[str], project_items: list[int],
              threshold_h: float) -> dict[str, Any]:
    per_cond: dict[str, Any] = {}
    for c in conditions:
        ok = [r for r in records if r["condition"] == c and not r.get("error")]
        if not ok:
            continue
        lat = [r["latency_ms"] / 1000 for r in ok]

        def mean_of(key: str, rows: list[dict[str, Any]] = ok) -> float | None:
            vals = [r[key] for r in rows if r.get(key) is not None]
            return round(statistics.fmean(vals), 1) if vals else None

        per_cond[c] = {
            "n": len(ok),
            "errors": sum(1 for r in records if r["condition"] == c and r.get("error")),
            "latency_s_mean": round(statistics.fmean(lat), 2),
            "latency_s_p50": round(statistics.median(lat), 2),
            "latency_s_p90": round(_pct(lat, 0.9), 2),
            "latency_s_max": round(max(lat), 2),
            "prompt_ms_mean": mean_of("prompt_ms"),        # prefill incl. image encoding
            "predicted_ms_mean": mean_of("predicted_ms"),  # token generation
            "input_tokens_mean": mean_of("input_tokens"),
            "output_tokens_mean": mean_of("output_tokens"),
            "cache_n_mean": mean_of("cache_n"),
            "gen_tok_per_s_mean": mean_of("gen_tok_per_s"),
        }
    sec_per_item_all_conds = sum(v["latency_s_mean"] for v in per_cond.values())
    projections = {}
    for n_items in project_items:
        hours = n_items * sec_per_item_all_conds / 3600
        projections[str(n_items)] = {
            "hours": round(hours, 2),
            "exceeds_threshold": hours > threshold_h,
        }
    calls_budget = threshold_h * 3600 / max(1, len(per_cond))
    return {
        "per_condition": per_cond,
        "seconds_per_item_all_conditions": round(sec_per_item_all_conds, 2),
        "projection": projections,
        "threshold_h": threshold_h,
        "max_mean_latency_s_per_call_for_threshold": {
            str(n): round(calls_budget / n, 2) for n in project_items
        },
    }


# ----------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", type=Path, default=REPO_ROOT / "data" / "splits" / "pilot.json")
    ap.add_argument("--n", type=int, default=20, help="number of items from the split")
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    ap.add_argument("--synthetic", action="store_true", help="3 synthetic images instead of VizWiz")
    ap.add_argument("--save-text", action="store_true", help="also store model text for REAL images (private!)")
    ap.add_argument("--max-tokens", type=int, default=None, help="default: sampling.max_tokens in the config")
    ap.add_argument("--warmup", type=int, default=1, help="untimed warm-up requests before timing")
    ap.add_argument("--resume", action="store_true", help="skip (item, condition) pairs already in the JSONL")
    ap.add_argument("--project-items", type=int, nargs="+", default=[1500, 500])
    ap.add_argument("--threshold-h", type=float, default=6.0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    mode = "synthetic" if args.synthetic else "real"
    LOGS.mkdir(exist_ok=True)
    out = args.out or LOGS / f"time_local_{mode}.jsonl"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(LOGS / "time_local.log", encoding="utf-8"),
                                  logging.StreamHandler()])
    save_text = args.synthetic or args.save_text

    from src.prompts import build

    client = LlamaLocalClient()
    client.wait_until_healthy(timeout_s=30)
    props = client.server_props() or {}
    build_info = props.get("build_info")

    items = synthetic_items(LOGS / "smoke") if args.synthetic else real_items(args.split, args.n)
    log.info("mode=%s items=%d conditions=%s server=%s build=%s", mode, len(items), args.conditions,
             client.base_url, build_info)

    done: set[tuple[str, str]] = set()
    if args.resume and out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if not r.get("error"):
                done.add((r["question_id"], r["condition"]))
    elif out.exists():
        out.unlink()

    # Warm-up: the first request pays one-off allocation costs. It uses a dedicated synthetic image
    # (never a timed item), otherwise the server's prompt cache would make the first timed call ~free.
    warm_img = warmup_image(LOGS / "smoke")
    for i in range(args.warmup):
        spec = build(args.conditions[0], "What is in this image?")
        t0 = time.perf_counter()
        client.generate(str(warm_img), spec.user, system=spec.system, max_tokens=16)
        log.info("warm-up %d done in %.1f s (not timed)", i + 1, time.perf_counter() - t0)

    from tqdm import tqdm

    total = len(items) * len(args.conditions)
    bar = tqdm(total=total, desc=f"time_local[{mode}]", unit="call")
    t_run = time.perf_counter()
    with open(out, "a", encoding="utf-8") as fh:
        for cond in args.conditions:  # same loop order as src.runner (condition outer)
            for it in items:
                bar.update(1)
                if (it["question_id"], cond) in done:
                    continue
                spec = build(cond, it["question"])
                rec: dict[str, Any] = {"question_id": it["question_id"], "condition": cond,
                                       "prompt_version": spec.version, "mode": mode,
                                       "timestamp": datetime.now(timezone.utc).isoformat()}
                try:
                    res = client.generate(str(it["image"]), spec.user, system=spec.system,
                                          max_tokens=args.max_tokens)
                    t = (res.raw or {}).get("timings") or {}
                    rec.update(
                        latency_ms=round(res.latency_ms, 1), input_tokens=res.input_tokens,
                        output_tokens=res.output_tokens, prompt_n=t.get("prompt_n"), cache_n=t.get("cache_n"),
                        prompt_ms=t.get("prompt_ms"), predicted_n=t.get("predicted_n"),
                        predicted_ms=t.get("predicted_ms"), gen_tok_per_s=t.get("predicted_per_second"),
                        stop_reason=(res.raw or {}).get("stop_reason"),
                        image_w=(res.raw or {}).get("image_w"), image_h=(res.raw or {}).get("image_h"),
                        text_chars=len(res.text), error=None,
                    )
                    if save_text:
                        rec["text"] = res.text
                except Exception as exc:  # noqa: BLE001 - recorded, run continues
                    rec.update(error=f"{type(exc).__name__}: {exc}"[:1000])
                    log.error("%s %s failed: %s", it["question_id"], cond, rec["error"])
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
    bar.close()
    wall = time.perf_counter() - t_run

    records = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    summary = summarize(records, args.conditions, args.project_items, args.threshold_h)
    summary.update(mode=mode, n_items=len(items), wall_s_this_run=round(wall, 1), server_build=build_info,
                   server_memory=server_memory(), hardware=_hardware(), config_max_tokens=client.config.max_tokens,
                   cpu_count=os.cpu_count())
    summary_path = out.with_name(out.stem + "_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n=== {mode}: {len(items)} items x {len(args.conditions)} conditions ===")
    print(f"{'condition':<12}{'n':>4}{'mean s':>9}{'p50':>8}{'p90':>8}{'prefill ms':>12}{'gen ms':>9}"
          f"{'in tok':>8}{'out tok':>9}{'gen tok/s':>10}")
    for c, v in summary["per_condition"].items():
        print(f"{c:<12}{v['n']:>4}{v['latency_s_mean']:>9}{v['latency_s_p50']:>8}{v['latency_s_p90']:>8}"
              f"{str(v['prompt_ms_mean']):>12}{str(v['predicted_ms_mean']):>9}{str(v['input_tokens_mean']):>8}"
              f"{str(v['output_tokens_mean']):>9}{str(v['gen_tok_per_s_mean']):>10}")
    print(f"seconds per item (all conditions): {summary['seconds_per_item_all_conditions']}")
    for n_items, p in summary["projection"].items():
        verdict = "EXCEEDS" if p["exceeds_threshold"] else "within"
        print(f"projection {n_items} items x {len(summary['per_condition'])} conditions: {p['hours']} h "
              f"({verdict} the {args.threshold_h} h threshold)")
    print(f"server memory: {summary['server_memory']}")
    if save_text and args.synthetic:
        print("\n--- synthetic outputs ---")
        for r in records:
            print(f"[{r['question_id']} | {r['condition']}] {r.get('text', r.get('error'))!r}")
    print(f"\nper-call records: {out}\nsummary: {summary_path}")
    return 0


def _hardware() -> dict[str, Any]:
    info: dict[str, Any] = {"platform": sys.platform}
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command",
                            "(Get-CimInstance Win32_Processor).Name; "
                            "[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1)"],
                           capture_output=True, text=True, timeout=30)
        lines = [x.strip() for x in r.stdout.splitlines() if x.strip()]
        info.update(cpu=lines[0], ram_gb=float(lines[1].replace(",", ".")))
    except Exception:  # noqa: BLE001
        pass
    return info


if __name__ == "__main__":
    raise SystemExit(main())
