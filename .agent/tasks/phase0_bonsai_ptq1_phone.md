# Task: Bonsai 2 2B PTQ1_0 — build a runtime that loads it, then prepare the on-phone test

**EXECUTION RULE (hard):** Work only under `tools/phase0/`. Do NOT run Gradle, do NOT touch `app/`, do NOT commit. **Do NOT run adb** (no phone is attached; the orchestrator does all device work). **Do NOT use the GPU**: another worker owns the RX 6600 right now. Any PC smoke test runs on CPU only, with at most 5 screenshots. Do NOT modify or rebuild `tools/phase0/llamacpp/` (another worker uses it). Finish promptly with a summary.

## Context
Sift (Android screenshot organiser) is weighing a small local vision-language model for collection grouping. `Ternary-Bonsai-2-2B-Q2_0.gguf` (547 MB) + `Ternary-Bonsai-2-2B-mmproj-Q8_0.gguf` (365 MB) scored collections macro-F1 0.71 alone / 0.74 fused with the app's image classifier, at ~3.8 s per screenshot on the desktop GPU (see `comparisons.md` section 7 at the repo root, and `bonsai_run.py`). We want to know whether the smaller **`data/bonsai2/Ternary-Bonsai-2-2B-PTQ1_0.gguf` (429 MB)** is accurate enough and how fast it runs **on the phone** (vivo, arm64; exact SoC unknown, so detect it at run time).

**Known blocker:** stock llama.cpp cannot read the PTQ1_0 file. `gguf-py` fails with `143 is not a valid GGMLQuantizationType`. The stock tree in `tools/phase0/llamacpp/` (upstream ggml-org, has Q1_0=41/Q2_0=42/TQ1_0/TQ2_0 only) already has Android builds in `build-android/` (CPU) and `build-android-vk/` (Vulkan); they load Q2_0 but not PTQ1_0. Also check `data/bonsai2/Ternary-Bonsai-2-2B-PQ2_0.gguf` (517 MB), which probably needs the same fork.

## Steps
1. **Find the runtime.** Read the model cards of PrismML's Bonsai 2 repos on Hugging Face (the 2B ternary model and its GGUF repo) and find which llama.cpp fork/branch/commit supports PTQ1_0 / PQ2_0 (type id 143 and whatever PQ2_0 uses). Report the URL, commit and license. If no public runtime supports it, STOP and report what you found.
2. **Clone and build on PC (CPU)** into `tools/phase0/llamacpp-prism/` (`build/`, CPU backend only). Confirm `llama-server` loads PTQ1_0 + `mmproj-Q8_0`, and PQ2_0 too if supported. Check the vision path works: one screenshot through `bonsai_run.py --mode image_only --limit 3 --url ...` against that server. Record CPU seconds per screenshot (rough only).
3. **Cross-compile for Android** in `tools/phase0/llamacpp-prism/build-android/` with the NDK (`~/Android/Sdk/ndk/29.0.14206865`, arm64-v8a, android-28+, `-DGGML_OPENMP=OFF` if needed). Mirror how `tools/phase0/llamacpp/build-android` was configured (look at its `CMakeCache.txt`). Build `llama-server`, `llama-mtmd-cli` and `llama-bench`. Also build a Vulkan variant in `build-android-vk/` **only if** the fork's PTQ1_0 kernels exist for Vulkan; say which backends have PTQ1_0 kernels (CPU NEON? Vulkan? OpenCL?).
4. **Write `phone_bonsai.sh`** (bash, run from the PC by the orchestrator) that:
   - takes `--model PATH --mmproj PATH --backend cpu|vk --threads N --port P`;
   - prints the phone's SoC, CPU features (`/proc/cpuinfo` flags: asimddp, i8mm, sve), RAM and Android version;
   - pushes binaries + libs + model files to `/data/local/tmp/bonsai/` (skip files already there with the same size);
   - starts `llama-server` on the phone (`LD_LIBRARY_PATH`, `--ctx-size 4096`, no thinking, same server flags `bonsai_run.py` expects) and `adb forward tcp:P tcp:P`;
   - samples the server's RSS (`/proc/<pid>/status` VmRSS/VmHWM) every 2 s to a log;
   - stops the server and removes the forward on exit/Ctrl-C.
   Then `bonsai_run.py --url http://127.0.0.1:P --max-side 768 --mode image_only --file-list F --output data/bonsai2_ptq1_phone.jsonl` runs against the phone unchanged. If `bonsai_run.py` needs a change for this (e.g. a timeout), make it minimal and backward compatible.
5. **Write `phone_bonsai_subset.txt`**: 100 screenshot file names from `data/labels.jsonl`, stratified so each of the 5 collection categories has at least 12 positives, fixed seed. The full 962 at phone speed may take hours, so 100 is the phone run; PC accuracy on all 962 will come separately.
6. **PC accuracy command (do not run the full job):** write the exact commands to run PTQ1_0 on all 962 screenshots with the fork's PC build, and to score it like Q2_0: `eval_bonsai_random.py --bonsai data/bonsai2_ptq1_image_only.jsonl --report data/report_bonsai2_ptq1_random.md` plus the device-protocol evaluation used for `report_bonsai2.md` (find which script produced it). If the fork has a Vulkan backend with PTQ1_0 kernels, also give a GPU build command (`build-vk/`) but **do not build or run it** now.

## Done when
The summary gives:
- the fork (URL, commit, license);
- PC load and smoke results (3 screenshots: outputs next to the Q2_0 outputs for the same files from `data/bonsai2_image_only.jsonl`);
- which backends have PTQ1_0 kernels;
- the Android binaries built;
- `phone_bonsai.sh` usage;
- the subset file;
- the exact commands for the orchestrator: phone run, PC full run, evaluation.
