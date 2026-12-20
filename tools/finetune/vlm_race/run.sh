#!/usr/bin/env bash
# One llama-server at a time (Vulkan), prompt cache off, RAM watchdog. Each model runs alone, so its timings are valid.
set -u
D=/home/peexr/Work/Sift/tools/finetune/vlm_race
M=$HOME/models/vlm-race
BIN=$HOME/llama.cpp-upstream/build-vk/bin/llama-server
PY=/home/peexr/Work/Sift/tools/phase0/.venv/bin/python
avail_mb() { awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo; }
run_one() {  # name model mmproj limit outfile
  echo "=== $1 limit=$4 $(date +%H:%M:%S) avail=$(avail_mb)MB"
  # -lm none: the build-vk loader patch unmaps tensors after GPU upload, and token_embd stays on CPU (segfault otherwise)
  $BIN -m "$M/$2" --mmproj "$M/$3" -ngl 99 -c 4096 --parallel 1 --port 8123 --host 127.0.0.1 -lm none -cram 0 \
       > "$D/out/server_$1.log" 2>&1 &
  local srv=$!
  for i in $(seq 1 120); do curl -sf http://127.0.0.1:8123/health >/dev/null && break; sleep 1; done
  LIMIT=$4 $PY "$D/race.py" 8123 "$D/out/$5" > "$D/out/client_$5.log" 2>&1 &
  local cli=$!
  while kill -0 $cli 2>/dev/null; do
    if [ "$(avail_mb)" -lt 3000 ]; then echo "!!! RAM below 3 GB ($(avail_mb) MB), stopping $1"; kill $cli $srv; break; fi
    sleep 2
  done
  echo "    server RSS at end: $(ps -o rss= -p $srv 2>/dev/null | awk '{print int($1/1024)}') MB"
  kill $srv 2>/dev/null; wait $srv 2>/dev/null
  echo "=== $1 done $(date +%H:%M:%S) lines=$(wc -l < "$D/out/$5")"
}
run_one visionpsy2 VisionPsy2-850M-q8_0.gguf mmproj-VisionPsy2-850M-q8.gguf 400 desc_visionpsy2.jsonl
run_one qwen35_2b  Qwen3.5-2B-Q8_0.gguf      qwen35-2b-mmproj-F16.gguf      400 desc_qwen35_2b.jsonl
