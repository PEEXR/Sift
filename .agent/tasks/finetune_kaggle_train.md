# Task: Kaggle training pipeline for OmniDeBERTa-300M (Sift screenshot encoder)

## Context
Read `.agent/tasks/finetune_dataset_builder.md` first (dataset + manifest format; another worker is building that in `tools/finetune/`, do not touch its files). We fine-tune **knowledgator/OmniDeBERTa-300M-A115M-Embedder** (Apache-2.0, custom code via `trust_remote_code=True`, pin revision `39b33365a73c29eb91ff64159ad3f24025145093`) so its image vectors separate phone-screenshot content better, while text queries keep working. Phone runtime is ONNX Runtime (int8 "quantized" graphs are 2.5× faster on ARM than weight-only int8). Collections are **multi-label**: losses must not push apart images whose descriptions overlap.

Known model facts (verified):
- Image input: 256×256 RGB, LANCZOS resize, `(x/255 − 0.5)/0.5`, 16 px patches → 256 patch tokens.
- Image-only token layout: `input_ids = [1, 128009(EMBED), 128001(BOI)] + 256×[128011] + [128002(EOI), 2]`, attention_mask all ones; output `pooler_output` (L2-normalised 768-d).
- Image stem (`OmniDebertaImageStem`) has learned `row_embeddings` / `column_embeddings` (16 each); `OmniDebertaModel.get_positions_2d` assumes a square 16×16 grid with `relative_2d_stride` 32. A working override for other grids (interpolate 16→N row embeddings; generalise `get_positions_2d` to rows×cols) is in `/tmp/claude-1000/-home-peexr-Work-Sift/00389cf8-45e9-4b69-bc85-04a7d0b22b36/scratchpad/omni/embed_grid.py` — copy that logic (do not import from scratch).
- Attention layers and the pooler are **shared** with text; each layer has a per-modality FFN expert (fixed routing). Text tokens use the text expert; with an image present, special tokens use the image expert.
- Text prompts: queries `task: search result | query: `, documents `title: none | text: `.

## Deliverables (only in `tools/finetune/kaggle/`)
- `sift_train.py`: one script with stages selected by `--stage`, all resumable (skip work already saved), all outputs under `--work` (default `/kaggle/working`):
  1. `ocr`: OCR text for every `kind=real` image with RapidOCR/PaddleOCR (PP-OCR mobile/small models, GPU if available); rendered images use `known_text`. → `ocr.jsonl`.
  2. `describe`: rich description for every `kind=real` image with a ~2B vision-language model on GPU (verify the exact Hugging Face id of Liquid AI's LFM3-VL-2B and its loader; fallback: another permissively licensed ≤3B VLM, state which). Prompt: describe in 1–3 plain sentences everything visible — type of screen or photo, topic, any embedded photo/meme, app-like context, language — no speculation. Batched, fp16, checkpoint every 200 items. Rendered items use `seed_description` (optionally lightly paraphrased: no). → `desc.jsonl`.
  3. `targets`: with the **frozen original model**, compute (a) description text embeddings (document prompt), (b) original image embeddings at 16×16 (anchor). → `targets.npz`.
  4. `train --cand c1|c2|c3`:
     - c1: 16×16, image only.
     - c2: 16×16, image + OCR text in one sequence (`[CLS][EMBED][BOI] patches [EOI] <ocr tokens, max 256> [SEP]`; check against the model's processor how image+text samples are laid out and match it exactly). Text dropout: 30% of steps without OCR text.
     - c3: like c2 but 36×16 grid (256 wide × 576 tall, aspect kept; row embeddings interpolated 16→36 and trainable).
     - Trainable: image stem + image FFN experts only. Freeze attention, text experts, audio, embeddings, pooler (so text-only embeddings are bit-identical to the original — assert this on a few strings after training).
     - Loss = overlap-aware contrastive + anchor: logits `s_ij = cos(img_i, desc_j)/τ` (τ learnable init 0.05); soft targets `softmax(cos(desc_i, desc_j)/0.02)` row-wise; KL(target‖softmax(s_i)) both directions; plus `λ·(1 − cos(img_i, anchor_i))`, λ = 0.5 (flag). Batch 64 (grad checkpointing / accumulation as needed), AdamW lr 3e-5 experts, 1e-4 stem, cosine schedule, 4 epochs (flags), fp16 autocast on T4.
     - Only `split=train` items are trained on; `val` for per-epoch metrics (image→description R@1/R@5, mean loss); `heldout` items are **never** trained on.
     - Checkpoint (trainable params + optimizer + step) every epoch and every 30 minutes; resume automatically.
  5. `eval`: on `val` and `heldout`: R@1/R@5 image→description for original vs tuned; plus a 10-shot logistic-regression probe per tag on heldout topics (recipes, space, shopping) vs original. → `eval_<cand>.json`.
  6. `export --cand ...`: ONNX graph with the **same inputs/outputs as the stock graphs** (`input_ids`, `attention_mask`, `pixel_values` → `sentence_embedding`), variable text length; c3 takes `pixel_values [1,3,576,256]`. Then int8 dynamic quantization (`onnxruntime.quantization.quantize_dynamic`, weights QInt8, MatMul/Gemm) → `<cand>_vision_quantized.onnx`; also keep fp32. Validate: cosine(ONNX quantized, torch) ≥ 0.97 mean on 50 val images; log it.
- `run_all.sh` / a `--stage all --cands c1,c2,c3` path that runs everything in order.
- `kernel-metadata.json.template`: Kaggle script kernel, `enable_gpu: true`, `enable_internet: true`, `dataset_sources` placeholder for the uploaded dataset; README note on how the script locates the dataset under `/kaggle/input/`.
- `README.md`: stages, expected runtimes on 2×T4 (estimate), outputs, how to resume.
- `--smoke` flag: 32 train + 16 val + 16 heldout images, 1 epoch, tiny batch, so the whole pipeline runs end to end on CPU in minutes (VLM step may use a tiny `--describe-limit`).

## Rules
- Do not run anything that downloads model code locally (no `trust_remote_code` locally); write code carefully and add pure-Python unit tests for the non-model parts (manifest loading, splits/held-out exclusion, soft-target loss math on random tensors, grid position function vs the original 16×16 behaviour) in `tools/finetune/kaggle/test_sift_train.py`, runnable with plain pytest on CPU without the model. Run those tests.
- No personal data, no secrets. Do not run Gradle. Only touch `tools/finetune/kaggle/`.
- Finish with a summary: files, chosen VLM + licence, anything uncertain (especially the image+text sequence layout and ONNX export of the custom model).

## Round 2 changes (app screenshots + ablation)
The dataset now has a third kind, `"kind": "app_screen"` (real phone screenshots from research datasets; field `"proprietary_content": true`; `seed_description` may be present or null). Update `sift_train.py`:
1. Manifest loading accepts kinds `real`, `rendered`, `app_screen`; keep `proprietary_content` (default false) on `ManifestItem`.
2. `ocr`: run OCR for every item without `known_text` (so real + app_screen); use `known_text` when present.
3. `describe`: for every item use `seed_description` when present, otherwise the VLM (so real items and app_screen items without captions get VLM descriptions).
4. New candidate `c1r` = c1 (16×16, image only) trained **without** `app_screen` items (filter train split only; val and heldout unchanged, so eval numbers are comparable). Add it to `CANDIDATE_SPECS` with a key like `"exclude_kinds": ["app_screen"]`, honoured in train; eval/export work as for other candidates. Default `--cands` becomes `c1,c1r,c2,c3`.
5. `--smoke` sampling draws from all three kinds.
6. Update tests (manifest kinds, c1r filtering, OCR/describe routing) and run them.

## Round 3 (after external review; Claude verified each item)
A. `HELDOUT_TOPICS` must be `("recipe", "space", "shopping")` (singular, matching `tools/finetune/config.py` `HELDOUT_TAGS`). Add a test that parses `tools/finetune/config.py` and asserts the two sets are equal.
B. `describe`: new flag `--describe-mode vlm_all|seed_first` (default `vlm_all`). In `vlm_all`, the VLM describes **every** item (real, rendered, app_screen) in one consistent style; pass available context as a hint in the prompt (rendered: `seed_description` + first 300 chars of `known_text`; app_screen: app name, category, caption/goal). The prompt asks for 1–3 plain sentences in the same style for all images; the hint is context, not text to copy. Store the hint and the seed in desc.jsonl for reference.
C. Defaults: `--target-tau 0.05`, `--anchor-weight 0.25`. Log per epoch: mean effective number of positives per row of the soft targets (exp of row entropy), mean anchor cosine, mean diagonal target mass.
D. Best checkpoint: track val image→description R@1 each epoch, save `best_trainable.pt`; eval and export use the best one (log which epoch).
E. Export: include `Gather` in `op_types_to_quantize` (so the word-embedding table is int8), log fp32 and quantized file sizes and compare with the stock `vision_model_quantized.onnx` (~268 MB); keep the ≥0.97 cosine validation.
F. During training put the model in `eval()` mode (dropout is 0.0 in this model anyway; this just removes any doubt); only gradients differ for trainable params.
G. New candidate `c2a` = c2 + LoRA (rank 16, alpha 32) on attention query/key/value and attention output dense in every layer, trained together with the image experts and stem. Rationale: on the phone, text queries use the **stock** text ONNX graph, so the image model's shared layers may change. For `c2a`, replace the bit-identical text check with: the separately loaded frozen model used for targets is untouched, and log how far text-only embeddings of the tuned model moved (informational). Merge LoRA into the weights before export. Default `--cands c1,c1r,c2,c2a,c3`. Use `peft` if available or a small hand-written LoRA wrapper (no new heavy deps).
H. Keep the attention-mask constant as is (matches the original model).
Update tests for A–G and run them.
