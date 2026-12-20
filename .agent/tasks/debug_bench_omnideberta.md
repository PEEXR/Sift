# Task: debug-only `bench` command timing OmniDeBERTa ONNX vs EmbeddingGemma 2 on device

Only edit `app/src/debug/java/com/peexr/sift/debug/DebugCommandReceiver.kt` (and, if cleaner, a new file `app/src/debug/java/com/peexr/sift/debug/OmniBench.kt`). Do not touch `app/src/main`. Do not run Gradle; Claude builds and tests.

## Command
`adb shell am broadcast -n com.peexr.sift/.debug.DebugCommandReceiver -a com.peexr.sift.DEBUG --es cmd bench [--es models a.onnx,b.onnx] [--ei n 12] [--ei threads 4] [--es eg2 70,140]`

- `models`: comma-separated file names inside `context.getExternalFilesDir("bench")` (the ONNX files are pushed there by adb). Default: every `*.onnx` in that dir, sorted by name.
- `n`: number of screenshots to time (default 12). `threads`: intra-op threads (default 4). `eg2`: EmbeddingGemma 2 budgets to time (default `70,140`; empty string = skip).

## Images
`dao.getAllScreenshotIds()` → first `n + 2` ids → `dao.getScreenshotsByIds(...)` → decode each `uri` (`Uri.parse`) with `contentResolver.openInputStream` + `BitmapFactory` ARGB_8888. Skip ones that fail to decode. The first 2 are warm-up, the rest are timed. Use the same images for every model.

## OmniDeBERTa models (each file in `models`)
- `OrtEnvironment.getEnvironment()`; `OrtSession.SessionOptions()` with `setIntraOpNumThreads(threads)`, CPU only (no NNAPI/XNNPACK). Time session creation (ms).
- Inputs (names exactly): `input_ids` int64 `[1, 261]` = `[1, 128009, 128001] + 256 × 128011 + [128002, 2]`; `attention_mask` int64 `[1, 261]` all 1; `pixel_values` float32 `[1, 3, 256, 256]`.
- Preprocess: `Bitmap.createScaledBitmap(bmp, 256, 256, true)`; channel-first RGB; value = (c / 255f − 0.5f) / 0.5f.
- Output name `sentence_embedding` (float `[1, 768]`); read it so the run isn't elided.
- Per image record: preprocess ms and inference ms (`System.nanoTime`). Close session afterwards.
- Also log `Debug.getPss()` (KB) before session creation and after the timed runs.

## EmbeddingGemma 2 (each budget in `eg2`)
`app.embeddingEngine.embedImage(Uri.parse(uri), budget)` on the same images (2 warm-up, then timed, wall time per call). This is the app's real path (includes decode + patchify).

## Output
Log tag `Sift.Bench`, one summary line per model/budget, e.g.
`BENCH model=300M-A115M_vision_int8.onnx n=12 threads=4 load_ms=850 infer_median_ms=... infer_mean_ms=... prep_median_ms=... pss_kb_before=... pss_kb_after=...`
`BENCH eg2 budget=140 n=12 median_ms=... mean_ms=...`
and a final `BENCH done`. Errors per model are logged and the next model continues. Run everything sequentially inside the existing `app.appScope.launch` / `goAsync` pattern on `Dispatchers.Default` (IO for decoding).

Add `"bench" -> OmniBench.run(app, intent)` (or inline) to the existing `when (cmd)`.
