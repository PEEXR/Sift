#!/usr/bin/env bash
# VisionPsy2 as a zero-shot decider on all 962 screenshots via the Phase 0 harness (vlm_run.py, image_only, 768 px).
set -u
D=/home/peexr/Work/Sift/tools/finetune/vlm_race
P0=/home/peexr/Work/Sift/tools/phase0
M=$HOME/models/vlm-race
BIN=$HOME/llama.cpp-upstream/build-vk/bin/llama-server
avail_mb() { awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo; }
echo "=== start $(date +%H:%M:%S) avail=$(avail_mb)MB"
$BIN -m "$M/VisionPsy2-850M-q8_0.gguf" --mmproj "$M/mmproj-VisionPsy2-850M-q8.gguf" -ngl 99 -c 4096 --parallel 1 \
     --port 8089 --host 127.0.0.1 -lm none -cram 0 --reasoning off > "$D/out/server_decider.log" 2>&1 &
srv=$!
for i in $(seq 1 120); do curl -sf http://127.0.0.1:8089/health >/dev/null && break; sleep 1; done
cd $P0 && .venv/bin/python vlm_run.py --mode image_only --url http://127.0.0.1:8089 \
     --output data/visionpsy2_q8_image_only.jsonl > "$D/out/decider_client.log" 2>&1 &
cli=$!
while kill -0 $cli 2>/dev/null; do
  if [ "$(avail_mb)" -lt 3000 ]; then echo "!!! RAM below 3 GB, stopping"; kill $cli $srv; break; fi
  sleep 2
done
echo "server RSS $(ps -o rss= -p $srv | awk '{print int($1/1024)}') MB"
kill $srv 2>/dev/null; wait $srv 2>/dev/null
echo "=== done $(date +%H:%M:%S) lines=$(wc -l < $P0/data/visionpsy2_q8_image_only.jsonl)"
