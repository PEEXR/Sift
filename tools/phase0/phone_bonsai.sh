#!/usr/bin/env bash
# Run Ternary-Bonsai-2-2B (PrismML fork) llama-server on an adb-connected Android phone.
#
# The orchestrator runs this on the PC. While it is running, point the client at
# http://127.0.0.1:<port>, e.g.:
#   .venv/bin/python bonsai_run.py --url http://127.0.0.1:8089 --max-side 768 \
#       --mode image_only --file-list data/phone_bonsai_subset.txt \
#       --output data/bonsai2_ptq1_phone.jsonl
#
# Ctrl-C stops the phone server and removes the adb forward.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FORK_DIR="$SCRIPT_DIR/llamacpp-prism"
REMOTE_DIR="${REMOTE_DIR:-/data/local/tmp/bonsai}"

MODEL=""
MMPROJ=""
BACKEND="cpu"
THREADS="4"
PORT="8089"

usage() {
    cat <<EOF
usage: $(basename "$0") --model PATH --mmproj PATH [--backend cpu|vk] [--threads N] [--port P]

  --model PATH    language-model GGUF (PTQ1_0 or PQ2_0)
  --mmproj PATH   vision projector GGUF (Q8_0 recommended)
  --backend cpu   build-android/bin (default)
  --backend vk    build-android-vk/bin (Vulkan)
  --threads N     llama-server CPU threads (default 4)
  --port P        local + remote TCP port (default 8089)

Remote layout: $REMOTE_DIR/{binaries,models,lib,server_<port>.log}
RSS is sampled every 2 s to $SCRIPT_DIR/data/phone_bonsai_rss_<port>.log.
EOF
}

die() { echo "error: $*" >&2; exit 1; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)   MODEL="${2:?}"; shift 2 ;;
        --mmproj)  MMPROJ="${2:?}"; shift 2 ;;
        --backend) BACKEND="${2:?}"; shift 2 ;;
        --threads) THREADS="${2:?}"; shift 2 ;;
        --port)    PORT="${2:?}"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown argument: $1 (try --help)" ;;
    esac
done

[[ -n "$MODEL" ]] || die "--model is required"
[[ -n "$MMPROJ" ]] || die "--mmproj is required"
[[ "$THREADS" =~ ^[1-9][0-9]*$ ]] || die "--threads must be a positive integer"
[[ "$PORT" =~ ^[1-9][0-9]*$ ]] || die "--port must be a positive integer"
[[ "$PORT" -le 65535 ]] || die "--port must be <= 65535"

case "$BACKEND" in
    cpu) BIN_DIR="${BONSAI_BIN_DIR:-$FORK_DIR/build-android/bin}" ;;
    vk)  BIN_DIR="${BONSAI_BIN_DIR:-$FORK_DIR/build-android-vk/bin}" ;;
    *) die "--backend must be cpu or vk" ;;
esac
BUILD_DIR="$(dirname "$BIN_DIR")"
SERVER_BIN="$BIN_DIR/llama-server"

command -v adb >/dev/null 2>&1 || die "adb not found"
[[ -x "$SERVER_BIN" ]] || die "llama-server not found at $SERVER_BIN (build it first)"
[[ "$MODEL" == /data/* || -f "$MODEL" ]] || die "model not found: $MODEL"
[[ "$MMPROJ" == /data/* || -f "$MMPROJ" ]] || die "mmproj not found: $MMPROJ"

adb get-state >/dev/null 2>&1 || die "no adb device (adb get-state failed)"

MODEL_NAME="$(basename "$MODEL")"
MMPROJ_NAME="$(basename "$MMPROJ")"
REMOTE_MODEL="$REMOTE_DIR/$MODEL_NAME"
REMOTE_MMPROJ="$REMOTE_DIR/$MMPROJ_NAME"
REMOTE_LOG="$REMOTE_DIR/server_${PORT}.log"
RSS_LOG="${RSS_LOG:-$SCRIPT_DIR/data/phone_bonsai_rss_${PORT}.log}"
LOCAL_SERVER_LOG="${LOCAL_SERVER_LOG:-$SCRIPT_DIR/data/phone_bonsai_server_${PORT}.log}"
mkdir -p "$(dirname "$RSS_LOG")" "$(dirname "$LOCAL_SERVER_LOG")"

echo "== phone =="
SOC="$(adb shell getprop ro.soc.model 2>/dev/null | tr -d '\r' || true)"
[[ -n "$SOC" ]] || SOC="$(adb shell getprop ro.board.platform 2>/dev/null | tr -d '\r' || true)"
DEVICE="$(adb shell getprop ro.product.model 2>/dev/null | tr -d '\r' || true)"
ANDROID="$(adb shell getprop ro.build.version.release 2>/dev/null | tr -d '\r' || true)"
SDK="$(adb shell getprop ro.build.version.sdk 2>/dev/null | tr -d '\r' || true)"
ABI="$(adb shell getprop ro.product.cpu.abi 2>/dev/null | tr -d '\r' || true)"
echo "  device:  ${DEVICE:-unknown} (${ABI:-unknown})"
echo "  SoC:     ${SOC:-unknown}"
echo "  Android: ${ANDROID:-unknown} (sdk ${SDK:-unknown})"

CPUINFO="$(adb shell 'grep -m1 -E "^(Features|flags)" /proc/cpuinfo' 2>/dev/null | tr -d '\r' || true)"
if [[ -n "$CPUINFO" ]]; then
    echo "  cpu:     ${CPUINFO#*: }"
    for feat in asimddp i8mm sve dotprod; do
        if grep -qw "$feat" <<<"$CPUINFO"; then
            echo "  feature $feat: yes"
        else
            echo "  feature $feat: no"
        fi
    done
    if [[ "$BACKEND" == cpu ]] && ! grep -qw asimddp <<<"$CPUINFO"; then
        echo "  warning: this build targets armv8.2-a+dotprod but the CPU reports no asimddp;" >&2
        echo "           rebuild with -DGGML_CPU_ARM_ARCH=armv8.2-a if llama-server crashes with SIGILL" >&2
    fi
else
    echo "  cpu:     /proc/cpuinfo unreadable"
fi
adb shell "grep -E '^(MemTotal|MemAvailable)' /proc/meminfo" 2>/dev/null | tr -d '\r' | sed 's/^/  /' || true

echo
echo "== push ($BACKEND) =="
adb shell "mkdir -p '$REMOTE_DIR' '$REMOTE_DIR/lib'" >/dev/null

push_file() {
    local src="$1" dst="$2"
    [[ -e "$src" ]] || return 0
    local local_size remote_size
    local_size="$(stat -c %s "$src")"
    remote_size="$(adb shell "stat -c %s '$dst' 2>/dev/null" 2>/dev/null | tr -d '\r' || true)"
    if [[ "$local_size" == "$remote_size" ]]; then
        echo "  skip $dst (same size, $local_size bytes)"
    else
        echo "  push $src -> $dst"
        adb push "$src" "$dst" >/dev/null
    fi
}

push_file "$SERVER_BIN" "$REMOTE_DIR/$(basename "$SERVER_BIN")"
for name in llama-mtmd-cli llama-bench; do
    push_file "$BIN_DIR/$name" "$REMOTE_DIR/$name"
done
if [[ "$MODEL" == /data/* ]]; then
    REMOTE_MODEL="$MODEL"
    echo "  use model already on phone: $REMOTE_MODEL"
else
    push_file "$MODEL" "$REMOTE_MODEL"
fi
if [[ "$MMPROJ" == /data/* ]]; then
    REMOTE_MMPROJ="$MMPROJ"
    echo "  use mmproj already on phone: $REMOTE_MMPROJ"
else
    push_file "$MMPROJ" "$REMOTE_MMPROJ"
fi

# Static builds only need system libs; shared builds drop their .so files here.
shopt -s nullglob
for so in "$BIN_DIR"/*.so* "$BUILD_DIR"/lib/*.so*; do
    push_file "$so" "$REMOTE_DIR/lib/$(basename "$so")"
done
shopt -u nullglob

echo
echo "== start server (port $PORT, threads $THREADS) =="
adb forward --remove "tcp:$PORT" >/dev/null 2>&1 || true
adb forward "tcp:$PORT" "tcp:$PORT" >/dev/null

NOHUP=""
if adb shell 'command -v nohup >/dev/null 2>&1' >/dev/null 2>&1; then
    NOHUP="nohup"
fi
SERVER_NAME="$(basename "$SERVER_BIN")"
START_CMD="cd '$REMOTE_DIR' && LD_LIBRARY_PATH='$REMOTE_DIR/lib' $NOHUP ./$SERVER_NAME -m '$REMOTE_MODEL' --mmproj '$REMOTE_MMPROJ' --host 127.0.0.1 --port $PORT -c 4096 -np 1 -t $THREADS --jinja --reasoning off > '$REMOTE_LOG' 2>&1 & echo \$! > '$REMOTE_DIR/server_${PORT}.pid'"
adb shell "$START_CMD" >/dev/null

sleep 2
PID="$(adb shell "pidof $SERVER_NAME 2>/dev/null | tr ' ' '\n' | head -n1" 2>/dev/null | tr -d '\r' || true)"
if [[ -z "$PID" ]]; then
    PID="$(adb shell "cat '$REMOTE_DIR/server_${PORT}.pid' 2>/dev/null" 2>/dev/null | tr -d '\r' || true)"
fi

READY=""
for _ in $(seq 1 180); do
    if curl -fsS --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
        READY=1
        break
    fi
    if [[ -n "$PID" ]] && ! adb shell "kill -0 '$PID' 2>/dev/null" >/dev/null 2>&1; then
        break
    fi
    sleep 1
done
if [[ -z "$READY" ]]; then
    echo "error: llama-server did not become healthy; last log lines:" >&2
    adb shell "tail -n 40 '$REMOTE_LOG' 2>/dev/null" >&2 || true
    exit 1
fi

[[ -n "$PID" ]] || die "server is healthy but its pid could not be determined"

echo "  pid: $PID"
echo "  health: http://127.0.0.1:$PORT/health"
echo "  remote log: $REMOTE_LOG"
echo "  rss log: $RSS_LOG"
echo "  client:  .venv/bin/python bonsai_run.py --url http://127.0.0.1:$PORT --max-side 768 --mode image_only --file-list data/phone_bonsai_subset.txt --output data/bonsai2_ptq1_phone.jsonl"
echo
echo "sampling VmRSS/VmHWM every 2 s; press Ctrl-C to stop"

echo "# phone_bonsai pid=$PID port=$PORT start=$(date -Is)" >"$RSS_LOG"
(
    while :; do
        status="$(adb shell "grep -E '^(VmRSS|VmHWM)' /proc/$PID/status 2>/dev/null" 2>/dev/null | tr -d '\r' | tr '\n' ' ' || true)"
        if [[ -n "$status" ]]; then
            echo "$(date -Is) $status" >>"$RSS_LOG"
        else
            echo "$(date -Is) process-gone" >>"$RSS_LOG"
            break
        fi
        sleep 2
    done
) &
SAMPLER_PID=$!

cleanup() {
    local rc=$?
    trap - EXIT INT TERM
    if [[ -n "${SAMPLER_PID:-}" ]]; then
        kill "$SAMPLER_PID" >/dev/null 2>&1 || true
        wait "$SAMPLER_PID" >/dev/null 2>&1 || true
    fi
    if [[ -n "${PID:-}" ]]; then
        adb shell "kill -TERM '$PID' 2>/dev/null" >/dev/null 2>&1 || true
        for _ in 1 2 3; do
            adb shell "kill -0 '$PID' 2>/dev/null" >/dev/null 2>&1 || break
            sleep 1
        done
        adb shell "kill -KILL '$PID' 2>/dev/null" >/dev/null 2>&1 || true
    fi
    adb forward --remove "tcp:$PORT" >/dev/null 2>&1 || true
    adb pull "$REMOTE_LOG" "$LOCAL_SERVER_LOG" >/dev/null 2>&1 || true
    echo "stopped phone llama-server; forward removed; rss log: $RSS_LOG"
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

while :; do
    if ! adb shell "kill -0 '$PID' 2>/dev/null" >/dev/null 2>&1; then
        echo "error: phone llama-server exited; see $REMOTE_LOG" >&2
        exit 1
    fi
    sleep 5
done
