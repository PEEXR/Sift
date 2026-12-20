# Active Task: replace EmbeddingGemma 2 with OmniDeBERTa (fine-tuned "c2", image + OCR) in the app

Do NOT commit. Do NOT add Claude/AI attribution anywhere. The orchestrator reviews the diff, builds and tests on the phone.

## Why
Offline tests on 962 real screenshots: our fine-tuned OmniDeBERTa-300M "c2" (int8 ONNX) scores 0.642 / 0.668 macro-F1 for collections vs EmbeddingGemma 2 (EG2, current app embedder) 0.611 / 0.651. c2 embeds the screenshot **together with its OCR text** (ML Kit text the app already extracts) in one pass.

## Scope
Replace EG2 as the app's embedder for **all three uses**: screenshot vectors (`EmbeddingWorker` → `embedImage`), search queries (`ScreenshotRepository` → `embedText`, line ~905) and collection-name/description vectors (`ScreenshotRepository.getOrEmbedText`, line ~113, used by `CollectionMatcher`). Keep the EG2 classes in the codebase (unused) so we can switch back; do not delete them.

Read first: `app/src/main/java/com/peexr/sift/data/embedding/` (EmbeddingEngine.kt, ModelStore.kt, ModelDownloader.kt, EmbeddingWorker.kt, GemmaTokenizer.kt, ImagePatchifier.kt, IndexingQuality.kt), `SiftApplication.kt`, `data/repository/ScreenshotRepository.kt`, `data/collections/`, `ui/settings/SettingsScreen.kt` (+ its ViewModel), `app/src/debug/java/com/peexr/sift/debug/DebugCommandReceiver.kt` and `OmniBench.kt` (already runs OmniDeBERTa ONNX on device; reuse its patterns).

## 1. Common interface
Introduce `interface ScreenshotEmbedder : AutoCloseable` in `data/embedding/` with:
- `suspend fun embedText(query: String): FloatArray` — 128-d, L2-normalized.
- `suspend fun embedImage(uri: Uri, ocrText: String?): FloatArray?` — 128-d, L2-normalized; null if the image cannot be decoded.
- `val modelId: String`, `val modelStore` (state flow for Settings), `suspend fun releaseVisionSession()` (or a generic release; keep what EmbeddingWorker needs).
Make the existing EG2 `EmbeddingEngine` implement it (its `embedImage(uri, ocrText)` ignores OCR and uses its configured budget). Switch all callers (SiftApplication, EmbeddingWorker, ScreenshotRepository, Settings, debug code) to the interface. `SiftApplication` constructs the **OmniDeBERTa** engine.

## 2. `OmniDebertaEngine` (new, `data/embedding/OmniDebertaEngine.kt`)
Model files (local only for now — no download URL yet):
- Directory: `context.getExternalFilesDir("models")/omnideberta-c2/` (so it can be filled with `adb push`).
- `c2_vision_quantized.onnx` — 266347660 bytes, SHA-256 `790FF955AE07C85CFC029E81B8577BAB7FD306C2C117C2C13C198536E766E36A`
- `tokenizer.json` — 8334337 bytes, SHA-256 `40284989E6559AD3AA9949AADEC041FDB5AFED85C75020D646FAC2869E9432E7`
- `modelId = "omnideberta-c2-pilot-int8"`.
Provide an Omni `ModelStore` variant (or parameterize ModelStore by directory + manifest) whose `isInstalled()` checks presence + size. URL fields empty: the downloader must not attempt a download for this manifest; Settings shows the model as "Not installed — developer build: push the files to <dir> with adb" instead of a download button, and "Ready" when present.

ONNX graph: inputs `input_ids` int64 [1, L], `attention_mask` int64 [1, L], `pixel_values` float32 [images, 3, 256, 256]; output `sentence_embedding` float32 [1, 768]. Final vector: first 128 dims then L2-normalize (reuse `truncateAndNormalize`).

**Image + OCR embedding** (must match `tools/finetune/score_local/score_candidates.py`, which produced the scores above):
- Pixels: decode the screenshot to ARGB_8888, resize to exactly 256×256 (ignore aspect ratio), RGB channels, value `(v / 255 − 0.5) / 0.5`, CHW layout, `pixel_values` shape [1,3,256,256]. The reference uses PIL LANCZOS; approximate with good downsampling: decode with `inSampleSize` (largest power of two keeping both sides ≥ 512), then repeatedly halve with `Bitmap.createScaledBitmap(..., filter = true)` while both sides ≥ 2×256, then one final filtered scale to 256×256. Keep the pixel→float conversion in a pure function (IntArray ARGB → FloatArray) so it is unit-testable.
- OCR text: `ocrText` collapsed with regex `\s+` → single space, trimmed; if empty → no OCR tokens. Tokenize **without** special tokens and keep the first **256** ids.
- `input_ids` = `[1, 128009, 128001] + [128011] × 256 + [128002] + ocrIds + [2]`; `attention_mask` = all ones, same length.

**Text embedding** (search queries and collection names):
- Text = `"task: search result | query: " + query`; tokenize **with** special tokens (`[CLS]`=1 … `[SEP]`=2, i.e. the tokenizer's post-processor); cap at 512 ids (keep `[SEP]` last).
- Run the **same** ONNX session with **zero images**: `pixel_values` shape [0, 3, 256, 256] (empty float tensor). Verified on PC: this works and gives the text embedding.

Sessions: one OrtSession, CPU, `intraOpNumThreads = min(4, cores)`, lazy load on IO, Mutex around inference, idle release after 60 s like EG2 (reuse `IdleReleaseTimer`).

## 3. `OmniTokenizer` (new, Kotlin, no native deps)
Port of the HF `tokenizers` pipeline in this tokenizer.json (inspect it; streaming-parse like GemmaTokenizer does — the file is 8 MB, 128k vocab):
- Normalizer: Sequence[ Replace regex `\s{2,}|[\n\r\t]` → `" "`, NFC, Strip right ].
- Pre-tokenizer: Metaspace (replacement `▁`, prepend_scheme `always`, split = true): split on spaces, each word prefixed with `▁`.
- Model: **Unigram** (vocab = list of [piece, logprob]), `unk_id` = 3, `byte_fallback` = false. Viterbi segmentation per pre-token maximizing total log-prob; characters not coverable by any piece become `[UNK]` (3); consecutive unknowns merge into a single `[UNK]` as HF does (check HF Unigram semantics and match the fixtures).
- Added/special tokens from `added_tokens` (`[PAD]`0 `[CLS]`1 `[SEP]`2 `[UNK]`3 `[MASK]`128000, `[IMG]`128001, `[/IMG]`128002, …): match them atomically in input text exactly as HF does (see fixture "[CLS] literal special [SEP] text").
- Post-processor (only when `addSpecial = true`): `[CLS] A [SEP]`.
- API: `encode(text: String, addSpecial: Boolean): IntArray`.
- **Acceptance:** `app/src/test/resources/omni_tokenizer_fixtures.json` lists strings with the exact expected `ids_no_special` and `ids_with_special` from the reference implementation. A JVM unit test must match **all** fixtures exactly. The test loads the tokenizer from `../tools/finetune/score_local/models/tokenizer.json` relative to the `app/` module dir (resolve robustly from the project root); if the file is missing, skip with `Assume`. Do not copy the 8 MB file into the repo.

## 4. Worker pipeline
`EmbeddingWorker.processItem` already runs ML Kit OCR before embedding. Pass the OCR text to `embedImage(uri, ocrText)`: use the perception result just computed, otherwise the screenshot's stored OCR text from the DB (add/extend a DAO query if `IndexingRow` lacks it). If OCR failed, embed with `ocrText = null`.
The EG2 token-budget / calibration / IndexingQuality logic does not apply to OmniDeBERTa (fixed 256×256 input): bypass it when the active embedder is Omni (keep the timing log), and hide the indexing-quality section in Settings when Omni is active. Do not delete IndexingQuality code.

## 5. Re-index on model change
Stored embeddings from EG2 are incompatible. Add `embeddingModelId` to `SettingsManager`. At app start (before indexing is scheduled), if the stored id ≠ the active embedder's `modelId`: set `embedding = NULL` for all screenshots (new DAO query), clear any persisted embedding-derived state (check `data/collections/` and the repository for persisted classifier weights / cached collection vectors / background vectors and invalidate them; in-memory caches like `textEmbeddingCache` must not survive a model switch), store the new id, and let the existing indexing flow re-embed. Keep the logic in a small pure/testable function.

## 6. Debug command for parity checking
In `DebugCommandReceiver` add command `omni_dump` (extras: `n` = max screenshots, default all): for each screenshot (DB order), compute the Omni embedding exactly as the worker does (same OCR source) but write the **full 768-d L2-normalized** vector (before truncation) plus `displayName`, OCR char count and seconds as one JSON line to `getExternalFilesDir("bench")/omni_dump.jsonl`; log `OMNI_DUMP done n=…` at the end. Expose a way to get the full vector from the engine (e.g. internal `embedImageFull`).

## 7. Tests (JVM, `app/src/test/...`)
- OmniTokenizer fixtures (above).
- `buildOmniImageInputIds(ocrIds)` layout incl. empty OCR and the 256 cap.
- OCR text normalization (whitespace collapse, trim, empty).
- Pixel conversion pure function (known ARGB values → expected floats, CHW order).
- Model-id invalidation decision function.
- Keep all existing tests passing; adapt tests that construct EmbeddingEngine/worker directly only as far as the interface change requires.

## Rules
- Only touch `app/`. No new third-party dependencies (onnxruntime-android 1.30.0 is already present). No network calls for this model.
- Run `./gradlew :app:testDebugUnitTest` and `./gradlew :app:assembleDebug` at the end and fix failures. Do not run instrumented tests and do not install on a device.
- Finish with a summary: files changed, how OCR reaches the embedder, how re-indexing triggers, test results, and anything you were unsure about (especially tokenizer edge cases and the zero-image tensor creation in ORT Java).
