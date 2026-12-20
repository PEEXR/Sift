#!/usr/bin/env bash
# PC GPU accuracy check of phone speed-ups for VisionPsy2: 512 px (standard answers) and 768 px compact answers.
set -u
D=/home/peexr/Work/Sift/tools/finetune/vlm_race
P0=/home/peexr/Work/Sift/tools/phase0
M=$HOME/models/vlm-race
BIN=$HOME/llama.cpp-upstream/build-vk/bin/llama-server
avail_mb() { awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo; }
echo "=== start $(date +%H:%M:%S) avail=$(avail_mb)MB"
$BIN -m "$M/VisionPsy2-850M-q8_0.gguf" --mmproj "$M/mmproj-VisionPsy2-850M-q8.gguf" -ngl 99 -c 4096 --parallel 1 \
     --port 8089 --host 127.0.0.1 -lm none -cram 0 --reasoning off > "$D/out/server_speedvar.log" 2>&1 &
srv=$!
for i in $(seq 1 120); do curl -sf http://127.0.0.1:8089/health >/dev/null && break; sleep 1; done
run() { # name, extra args
  cd $P0 && .venv/bin/python vlm_run.py --mode image_only --url http://127.0.0.1:8089 --output data/visionpsy2_$1.jsonl "${@:2}" > "$D/out/client_$1.log" 2>&1 &
  cli=$!
  while kill -0 $cli 2>/dev/null; do
    if [ "$(avail_mb)" -lt 3000 ]; then echo "!!! RAM below 3 GB, stopping"; kill $cli $srv; exit 1; fi
    sleep 2
  done
  echo "=== $1 done $(date +%H:%M:%S) lines=$(wc -l < $P0/data/visionpsy2_$1.jsonl)"
}
run q8_512 --max-side 512
run q8_768_compact --max-side 768 --compact
run q8_512_compact --max-side 512 --compact
kill $srv 2>/dev/null; wait $srv 2>/dev/null
