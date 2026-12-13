#!/usr/bin/env bash
# Start / stop / check llama-server for LFM2.5-VL-1.6B from Git Bash, Linux, or a Kaggle/Colab notebook.
# Windows users: prefer scripts/serve_llama.ps1 (reads configs/local_model.yaml). Defaults below mirror
# that file; override with environment variables.
#
#   scripts/serve_llama.sh start|stop|status|print
#
#   LLAMA_SERVER   path to llama-server (default: `llama-server` on PATH)
#   MODEL_DIR      default C:/data/models/lfm2.5-vl-1.6b (Linux: set it, e.g. /kaggle/working/models)
#   PORT=8080 HOST=127.0.0.1 CTX=4096 THREADS=4
#   DEVICE=none    CPU only (default). On a GPU box (Kaggle/Colab) set DEVICE="" and NGL=all to offload.
#   EXTRA_ARGS     appended verbatim
set -euo pipefail

ACTION="${1:-start}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOGS="$REPO_ROOT/logs"
PID_FILE="$LOGS/llama_server.sh.pid"
LLAMA_SERVER="${LLAMA_SERVER:-llama-server}"
MODEL_DIR="${MODEL_DIR:-${LFM_MODEL_DIR:-C:/data/models/lfm2.5-vl-1.6b}}"
MODEL_FILE="${MODEL_FILE:-LFM2.5-VL-1.6B-Q4_K_M.gguf}"
MMPROJ_FILE="${MMPROJ_FILE:-mmproj-LFM2.5-VL-1.6b-Q8_0.gguf}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
CTX="${CTX:-4096}"
THREADS="${THREADS:-4}"
DEVICE="${DEVICE-none}"
NGL="${NGL:-}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-240}"
mkdir -p "$LOGS"

args=(-m "$MODEL_DIR/$MODEL_FILE" --mmproj "$MODEL_DIR/$MMPROJ_FILE"
      --host "$HOST" --port "$PORT" -c "$CTX" -t "$THREADS" -np 1 -to 600 --no-webui
      --temp 0.1 --min-p 0.15 --repeat-penalty 1.05 --log-file "$LOGS/llama_server.log")
if [[ "$DEVICE" == "none" ]]; then args+=(--device none --no-mmproj-offload); fi
if [[ -n "$NGL" ]]; then args+=(-ngl "$NGL"); fi
# shellcheck disable=SC2206
if [[ -n "${EXTRA_ARGS:-}" ]]; then args+=($EXTRA_ARGS); fi

healthy() { curl -sf "http://$HOST:$PORT/health" >/dev/null 2>&1; }

case "$ACTION" in
  print)  echo "$LLAMA_SERVER ${args[*]}" ;;
  status) if healthy; then echo "healthy at http://$HOST:$PORT"; else echo "not reachable / loading"; exit 1; fi ;;
  stop)
    if [[ -f "$PID_FILE" ]]; then kill "$(cat "$PID_FILE")" 2>/dev/null || true; rm -f "$PID_FILE"; echo "stopped"; else echo "no PID file"; fi ;;
  start)
    if healthy; then echo "already healthy at http://$HOST:$PORT"; exit 0; fi
    for f in "$MODEL_DIR/$MODEL_FILE" "$MODEL_DIR/$MMPROJ_FILE"; do [[ -f "$f" ]] || { echo "missing $f" >&2; exit 2; }; done
    echo "$LLAMA_SERVER ${args[*]}"
    nohup "$LLAMA_SERVER" "${args[@]}" >"$LOGS/llama_server.stdout.log" 2>"$LOGS/llama_server.stderr.log" &
    echo $! >"$PID_FILE"
    for ((i = 0; i < STARTUP_TIMEOUT; i += 2)); do
      if healthy; then echo "healthy at http://$HOST:$PORT after ${i}s"; exit 0; fi
      if ! kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then tail -30 "$LOGS/llama_server.stderr.log" >&2; exit 1; fi
      sleep 2
    done
    echo "not healthy after ${STARTUP_TIMEOUT}s; see $LOGS/llama_server.log" >&2; exit 1 ;;
  *) echo "usage: $0 start|stop|status|print" >&2; exit 2 ;;
esac
