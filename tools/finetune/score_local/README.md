# score_local

Scores fine-tuned OmniDeBERTa ONNX image encoders on Sift's Phase 0 collection protocols (device + 20-seed random, 128-d / 768-d / joined with EmbeddingGemma 2).

Put candidate ONNX files in `models/` (the `stock` model and `tokenizer.json` are downloaded automatically), then:

    systemd-run --user --scope -q -p MemoryMax=5G \
      /home/peexr/Work/Sift/tools/phase0/.venv/bin/python score_candidates.py --models \
      stock=models/vision_model_quantized.onnx \
      c1=models/c1.onnx c1r=models/c1r.onnx \
      c2=models/c2.onnx:ocr c2a=models/c2a.onnx:ocr \
      c3=models/c3.onnx:36x16:ocr

Spec is `NAME=PATH[:ROWSxCOLS][:ocr]` (default grid 16x16, image only; `ocr` adds ML Kit OCR text from the backup JSON).
Embeddings are cached in `cache/<name>.npz` (use `--force` to redo; delete cache if the ONNX changes). `--threads N` sets ORT threads (default 8).
`--selftest` checks the pipeline with the stock model. Results go to `results.md`.
