# OmniDeBERTa-300M Finetuning Pipeline for Sift (Kaggle)

Fine-tunes `knowledgator/OmniDeBERTa-300M-A115M-Embedder` (Apache-2.0, pinned revision `39b33365a73c29eb91ff64159ad3f24025145093`) on public/rendered phone screenshots while keeping text-only embeddings bit-identical to the original model.

## Files

- `sift_train.py`: Resumable 6-stage training, evaluation, and ONNX export script.
- `run_all.sh`: Installs required Kaggle runtime dependencies if missing and runs `--stage all --cands c1,c1r,c2,c2a,c3`.
- `kernel-metadata.json.template`: Kaggle script kernel template (`enable_gpu: true`, `enable_internet: true`, `dataset_sources` placeholder).
- `test_sift_train.py`: Pure-Python CPU unit tests (no model download / no `trust_remote_code`).

## How Dataset Discovery Works Under `/kaggle/input/`

`sift_train.py` locates `manifest.jsonl` in this order:
1. Explicit `--data PATH` (either the folder containing `manifest.jsonl` or the path to `manifest.jsonl` itself).
2. `$SIFT_DATA_DIR` environment variable (when `--data` is omitted or `auto`).
3. Auto-discovery under `/kaggle/input/`: searches `/kaggle/input/manifest.jsonl`, `/kaggle/input/*/manifest.jsonl`, and `/kaggle/input/*/*/manifest.jsonl`. When uploading the dataset archive to Kaggle (for example as `YOUR_KAGGLE_USERNAME/sift-screenshot-dataset`), Kaggle mounts it at `/kaggle/input/<dataset-slug>/`, so `--data auto` (the default) finds `manifest.jsonl` automatically. If multiple datasets containing `manifest.jsonl` are attached, pass `--data /kaggle/input/<your-slug>`.
4. Local fallback under `tools/finetune/data/` when `/kaggle/input` does not exist.

Relative `path` entries inside `manifest.jsonl` (such as `images/r000123.png`) are resolved relative to the directory containing `manifest.jsonl`.

## Pipeline Stages (`--stage`)

All outputs are written under `--work` (default `/kaggle/working`).

| Stage | Description | Primary Output(s) |
|---|---|---|
| `ocr` | Runs RapidOCR (or PaddleOCR fallback) on items without `known_text` (`real`, `app_screen`); copies `known_text` when present | `ocr.jsonl` |
| `describe` | Uses `seed_description` verbatim when present (`rendered`, captioned `app_screen`); generates 1–3 sentence visual descriptions on GPU (bf16 if natively supported else fp32 — never fp16 by default, `--vlm-dtype`; left-padded batches, degeneracy guard with Qwen3-VL fallback, one worker per GPU when 2 GPUs; batched, flushed every <=200 items) for items without `seed_description` (`real`, uncaptioned `app_screen`) | `desc.jsonl` |
| `targets` | Runs the frozen original OmniDeBERTa-300M model to compute `desc_embs` (`title: none \| text: `) and 16x16 `anchor_embs` | `targets.npz` |
| `train --cand c1\|c1r\|c2\|c2a\|c3` | Freezes attention, text experts, audio, word/modality embeddings, and pooler; trains only `image_stem` + image FFN experts with overlap-aware bidirectional KL + anchor loss (`batch=64` via exact two-pass GradCache + gradient checkpointing), AdamW (`lr_stem=1e-4`, `lr_experts=3e-5`), cosine schedule, fp16 autocast; defaults `--target-tau 0.05 --anchor-weight 0.25`; model runs in `eval()` during training; logs per epoch the effective positives per row, mean anchor cosine and diagonal target mass; keeps `best_trainable.pt` (best val image->description R@1) and eval/export use that epoch; asserts frozen text embeddings are bit-identical (informational drift log for `c2a`) | `<cand>/checkpoint_latest.pt`, `<cand>/final_trainable.pt`, `<cand>/train_metrics.json` |
| `eval --cand c1\|c1r\|c2\|c2a\|c3` | Evaluates `val` and `heldout` R@1/R@5 (image->description) plus 20-repeat 10-shot L2-logistic regression probes on heldout topics (`recipe`, `space`, `shopping`) for original vs tuned | `eval_<cand>.json` |
| `export --cand c1\|c1r\|c2\|c2a\|c3` | Exports fp32 ONNX (`input_ids`, `attention_mask`, `pixel_values -> sentence_embedding`, variable text length; `c3` takes `[batch, 3, 576, 256]`) and int8 dynamic quantization (`QInt8`, `MatMul`/`Gemm`/`Gather`, so the word-embedding table is int8; sizes are logged against the stock ~268 MB `vision_model_quantized.onnx`), and validates mean cosine >= 0.97 vs torch on up to 50 `val` images | `<cand>_vision_fp32.onnx`, `<cand>_vision_quantized.onnx`, `<cand>_export_metrics.json` |
| `all --cands c1,c1r,c2,c2a,c3` | Runs `ocr -> describe -> targets`, then `train -> eval -> export` for each candidate | All of the above + `summary.json` |

### Candidates
- `c1`: 16x16 (256x256), image only.
- `c1r`: 16x16 (256x256), image only ablation trained without `app_screen` items (`train` split filtered; `val` and `heldout` unchanged for direct comparison with `c1`).
- `c2`: 16x16 (256x256), image + OCR text (`[CLS][EMBED][BOI] 256*patches [EOI] <ocr<=256> [SEP]`), 30% text-dropout steps.
- `c2a`: c2 + hand-written LoRA (rank 16, alpha 32) on attention query/key/value/output dense in every layer, trained with the image stem and experts (LoRA lr = stem lr); merged into the base weights before eval/export. Text-only embeddings of the tuned model drift (logged); the phone keeps using the stock text ONNX graph, so this is intended.
- `c3`: 36x16 (256 wide x 576 tall, preserving phone screenshot aspect; `row_embeddings` linearly interpolated 16->36 and trainable), image + OCR text, 30% text-dropout steps.

## VLM Choice & Licensing

- **Default VLM:** `LiquidAI/LFM3-VL-2B` (~2B params, `AutoModelForImageTextToText` + `AutoProcessor` with `trust_remote_code=True`). License: **LFM Open License v1.0** (Apache-2.0 based; free for individuals, research, non-profits, and commercial entities under $10M annual revenue; enterprise license required above $10M).
- **Automatic Fallback:** `Qwen/Qwen3-VL-2B-Instruct` (2B params, **Apache-2.0**). Used automatically if `LFM3-VL-2B` fails to load, or select it explicitly with `--vlm-model Qwen/Qwen3-VL-2B-Instruct` if strict OSI Apache-2.0 is preferred.

## Expected Runtimes on Kaggle 2xT4 (Estimate)

Assuming ~3,000 total images (~1,500 `real` + ~1,500 `rendered`) on a Kaggle T4 / 2xT4 instance (running on one T4 GPU for single-process stages):

| Stage | Estimated Time (T4) | Notes |
|---|---|---|
| `ocr` | ~3–6 min | Items without `known_text` (`real`, `app_screen`); `known_text` copied instantly |
| `describe` | ~12–25 min | Items without `seed_description` (~2B VLM fp16 `bs=8`); `seed_description` copied instantly |
| `targets` | ~1–2 min | 3,000 text + 3,000 16x16 image forward passes with frozen 300M model |
| `train` (`c1`/`c1r`, 4 ep) | ~3–5 min each | 261 tokens/seq, fp16 + GradCache (`c1r` trains on non-`app_screen` subset) |
| `train` (`c2`, 4 ep) | ~5–8 min | Up to 517 tokens/seq with OCR |
| `train` (`c3`, 4 ep) | ~12–20 min | Up to 837 tokens/seq (576 patches + OCR), `micro_batch=16` + GradCache |
| `eval` + `export` (all 3) | ~5–8 min | Includes fp32 export, `quantize_dynamic`, and 50-image ORT validation |
| **Total (`all`, 3k imgs)** | **~45–75 min** | Scales linearly for 15k images (~3–5 hours; resumes seamlessly across Kaggle sessions) |

*Note:* The pipeline uses a single GPU (`cuda:0`) so `OmniDebertaModel`'s custom expert routing and full batch-64 contrastive matrix work reliably without `DataParallel` split issues.

## How to Run & Resume

### Quick Smoke Test (CPU or GPU)
```bash
python3 tools/finetune/kaggle/sift_train.py \
  --stage all --cands c1,c1r,c2,c2a,c3 \
  --data path/to/data/v1 --work /tmp/sift_smoke \
  --smoke --describe-limit 2
```

### Kaggle Run
1. Copy `kernel-metadata.json.template` to `kernel-metadata.json` and fill in `YOUR_KAGGLE_USERNAME` and your uploaded dataset slug in `dataset_sources`.
2. Push via `kaggle kernels push -p tools/finetune/kaggle` (runs `sift_train.py --stage all --cands c1,c1r,c2,c2a,c3` automatically and bootstraps missing pip packages when `KAGGLE_KERNEL_RUN_TYPE` is set), OR run in a Kaggle notebook/terminal:
   ```bash
   bash run_all.sh
   ```

### Resuming After Interruption
- Every stage skips already-completed items/files under `--work`:
  - `ocr` / `describe`: skips any `id` already written to `ocr.jsonl` / `desc.jsonl` (flushed at least every 200 items in `describe`).
  - `targets`: skips any `id` already in `targets.npz`.
  - `train`: saves `<cand>/checkpoint_latest.pt` (trainable params, `logit_scale`, optimizer, scheduler, scaler, epoch, step) at the end of every epoch and every 30 minutes (`--ckpt-minutes 30`), resuming automatically at the exact epoch/batch; skips completed candidates that already have `<cand>/final_trainable.pt`.
  - `eval` / `export`: skips candidates whose `eval_<cand>.json` / quantized ONNX + metrics already exist.
- Pass `--force` to recompute a stage from scratch.


`--describe-mode vlm_all|seed_first` (default `vlm_all`): in `vlm_all` the VLM describes every item in one consistent style, with `seed_description` / `known_text[:300]` (rendered) or the app caption/category (app_screen) passed as a context hint only; hint and seed are stored in `desc.jsonl`. `seed_first` keeps the older behaviour (seed used verbatim when present).
