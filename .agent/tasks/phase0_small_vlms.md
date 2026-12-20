# Task: Zero-shot test of LFM3-VL-2B and LFM3-Omni-2B on the 962 screenshots, PC GPU

**EXECUTION RULE (hard):** Work only under `tools/phase0/`. Do NOT run Gradle or adb, do NOT touch `app/`, do NOT commit. **GPU only** (RX 6600, 8 GB, Vulkan or ROCm build of llama.cpp); never fall back to CPU for real runs. Run one model server at a time. Before loading, check free VRAM (`rocm-smi --showmeminfo vram`); if less than 3 GB is free, stop and report, and do not kill other processes. Keep host RAM under about 6 GB. **Do NOT start full 962-screenshot runs**: write and fix the scripts, smoke-test with `--limit 20`, and finish with exact full-run commands and measured timings; the orchestrator runs the full jobs. Another worker builds a separate llama.cpp fork in `tools/phase0/llamacpp-prism/`; don't touch it, and don't touch `tools/phase0/llamacpp/build-android*`.

## Context
Sift (Android screenshot organiser) groups screenshots into user collections. All scores are agreement with Ornith 1.5 9B labels; see `comparisons.md` at the repo root.
- The in-app image classifier scores collections macro-F1 0.60 (device protocol) / 0.64 (random protocol).
- Bonsai 2 2B Q2_0, zero-shot on the screenshot: 0.71 alone, 0.74 fused ("band"), 3.8 s per screenshot on this GPU.
- Gemma 4 E2B scores 0.74.
- Junk tags: Jev 0.40, rules 0.27, Bonsai 0.28 (only 55 positives).

We want the same numbers for these new small models:

| Model | HF repo (check the card) | Input |
|---|---|---|
| LFM3-VL-2B | `LiquidAI/LFM3-VL-2B-GGUF` | screenshot (vision) |
| LFM3-Omni-2B | `LiquidAI/LFM3-Omni-2B-GGUF` (newest LFM3, 2026-10-27) | screenshot (image input; ignore audio) |

Both get the screenshot (`image_only`), plus `image_ocr` on the smoke set only. MiniCPM is out of scope: MiniCPM-V-4.7-1B is already covered in `data/report_minicpm.md` (use it as a reference row), and MiniCPM5 is text only.

Quantization: use **Q4_K_M**, or the closest the repo publishes, as the phone-realistic main run. On the 20-screenshot smoke also run Q8_0 and report top-answer agreement and |Δp| vs Q4_K_M. Use the published mmproj (prefer Q8_0/F16). Record file sizes (model + mmproj).

## Read first
- `bonsai_run.py`: the llama-server client. It asks the 5 collection + 4 junk statements in one grammar-constrained request and takes P(yes) from Yes/No token logprobs, thinking disabled; `--per-question` asks them separately. **Reuse it**: generalise it into `vlm_run.py`, or add flags to `bonsai_run.py`, without changing its default behaviour or output format. Watch for chat-template issues: LFM3 may have hybrid thinking (make sure it is off and the first answer token really is Yes/No), and tokenization may split " Yes" differently (check the logprob tokens).
- `eval_bonsai_random.py` (random protocol + fusions) and whichever script produced `data/report_bonsai2.md` (device protocol, junk). Generalise or reuse them so any `*_image_only.jsonl` / `*_ocr_only.jsonl` can be scored. `common.py`, `jev_collections.py`, `junk_common.py`, `eval_fusion.py`.
- Data: `data/screenshots/`, `data/ocr_rapidocr.jsonl`, `data/labels.jsonl`, `data/labels_junk_ornith.jsonl`, `data/device/sift_database`, `data/bonsai2_image_only.jsonl` (the Q2_0 reference run).

## Runtime
`tools/phase0/llamacpp/` is upstream llama.cpp at `fcac190`, with a PC build in `build/`. Check that it supports each architecture (LFM3-VL and LFM3-Omni with mtmd). If one isn't supported, you MAY `git pull` that tree and rebuild **only** `build/` with the GPU backend it already uses (check `build/CMakeCache.txt`). Afterwards, confirm Bonsai Q2_0 still loads and gives the same outputs on 3 screenshots. If a model still isn't supported, report it and skip it; don't hack around it.

## Smoke test (per model, `--limit 20`, use a `--file-list` that includes screenshots with junk tags)
- Outputs next to the Ornith labels and Bonsai Q2_0 for a few files.
- Median/p90 seconds per screenshot, image-token count, peak VRAM, and whether answers look calibrated or are all pinned near 0/1.
- Score the 20 (very noisy; only a sanity check).

## Done when
The summary gives, per model:
- whether it was supported;
- quant and file sizes;
- input mode;
- speed and VRAM;
- the Q4 vs Q8 agreement;
- calibration notes;
- any template/thinking fixes made.

It also lists the exact full-run commands (962 screenshots, one model at a time) with expected durations, and the evaluation command that writes `data/report_small_vlms.md`. That report should have one collections table (device + random protocol, alone and fused with the image classifier: `or`/`band`/`mean`, next to Bonsai Q2_0, MiniCPM-V-4.7-1B, Gemma 4 and the image classifier), a junk table, and a speed/size table.
