# Task: dataset v3 for the Sift encoder fine-tune (closer to real phone screenshots)

## Context
Read first: `.agent/tasks/finetune_dataset_builder.md` (v1/v2 spec: manifest format, licence rules, splits, held-out topics) and the code in `tools/finetune/` (`build_dataset.py`, `config.py`, `app_sources.py`, `real_sources.py`, `rendered_specs.py`, `renderer.py`, `quality.py`, `text_corpus.py`, `templates/`). v2 lives in `tools/finetune/data/v2` (2,997 images; stats in `data/v2/stats.md`).

The Kaggle pilot trained on v2. On the public held-out set the fine-tuned model improved a lot (R@1 0.58 → 0.75), but on 962 real personal phone screenshots it only gained ~0.03–0.05 macro-F1. The gap is a **domain gap**: our images do not look like real screenshots. Findings:
- Training without the research app screenshots (`app_screen`) was clearly worse, so real phone screenshots are the most valuable data.
- Models fed OCR text got **worse on tweets** (0.73 → 0.58) while improving on chats/study notes. Real tweet screenshots usually contain an embedded photo/meme/video, quote posts, link cards, replies, dark mode, status bar and app chrome; our rendered tweets are mostly plain text cards.
- For rendered images the training OCR input was the clean DOM text (`known_text`), while real screenshots get noisy OCR (ML Kit in the app). Train/test mismatch.
- Real test collections: tweets, chats, memes, animals, study (but the model must generalise to any user collection, e.g. recipes, articles, space, shopping).

## Goal
Build `tools/finetune/data/v3` (~9–10k images) with the same manifest format and tooling as v2 (re-use and extend the builder; keep v2 reproducible: add a `--version v3` / config profile rather than breaking v2).

### Composition targets (approximate)
- **app_screen ≥ 40%** (~4k): more `smolagents/android-control` (2024-era apps; it has far more screenshots than we used — take several screenshots per episode only if visually distinct, max 3 per episode), more RICO-Screen2Words, and evaluate adding **Android in the Wild (AitW)** and/or **AMEX** if the licence is research-permissive (check and record in `sources.md`). Keep `proprietary_content: true`. Stream parquet/tfrecord **one row group / shard at a time** (earlier workers OOM'd loading whole datasets; keep RSS < 4 GB). Improve tags for app screens: derive from caption/goal text + app category with a keyword map, cap `settings` share ≤ 6%.
- **rendered ~35%** (~3.5k), with a realism pass on the templates:
  - Phone-native canvas: 1080×2340/2400 (20:9) and some 1080×1920; status bar (time, battery, signal icons), gesture/nav bar, system font stack (Roboto/Noto + Noto Color Emoji).
  - **Dark mode ≥ 40%** of renders.
  - Tweets/social posts: ≥ 60% with an embedded photo (CC0/CC BY photos already sourced; animals, food, memes, screenshots-of-screenshots), quote posts, link-preview cards, reply threads, like/retweet counts, verified badges, ads in feed. Tags must reflect the embedded content (tweet+animal, tweet+meme, tweet+news…).
  - Chats: group chats, voice-note bubbles, image bubbles (photos/memes/stickers), reply quotes, date separators, mixed languages incl. Hinglish/Hindi (Devanagari) and emoji-heavy; keyboard open in ~25%.
  - Memes: more formats (top/bottom text, multi-panel, text-above-image "Twitter meme" style, meme inside a chat or feed); some low-quality JPEG re-compression and crops.
  - Study: slides, handwritten-like notes, textbook pages, PDF viewer chrome, quiz/LMS screens, whiteboard photos.
  - Generic generalisation topics too (recipes, articles, shopping, space, finance, maps, tickets…) with the same chrome.
  - Screenshot artefacts: partial scroll positions (content cut at top/bottom), notification shade overlays in ~5%, screenshot-of-a-screenshot in ~3%.
- **real ~25%** (~2.5k): extend existing licence-checked sources; more animal photos (pets in natural phone-photo style), more meme-able photos, documents.
- Multi-tag ≥ 50%; held-out topics (`recipe`, `space`, `shopping`) handled exactly as in v2 (never in train; check in stats).

### OCR realism
For **every** image (rendered included) store `ocr_text` from a real OCR engine in the manifest-adjacent `ocr.jsonl` (RapidOCR, PP-OCR mobile, CPU; lines joined top-to-bottom, left-to-right with newlines), in addition to `known_text`. Training will feed the real-OCR text. Put this in a separate resumable step (`--stage ocr`) so it can be skipped/run on Kaggle if too slow on the PC (estimate time on 50 images first and report it; run it locally only if ≤ 2 h for the full set). Coordinate field names with `tools/finetune/kaggle/sift_train.py` (read how its `ocr` stage writes/reads `ocr.jsonl`; produce the same format) — do not edit `sift_train.py` itself; list any change it needs in your summary.

### Storage limits (important)
The PC disk has only ~5 GB free. Save images as JPEG quality 88, long side ≤ 1600 px (app screens keep aspect). Target ≤ 2.5 GB total for v3. Check free space before each source batch; stop cleanly with a message if `/home` has < 1.5 GB free. Delete temporary downloads as you go (HF cache: stream; don't keep full dataset copies). Report final size.

### Quality
- Contact sheet (`contact_sheet.py`) of 200 random v3 images in `data/v3/contact_sheet*.jpg`; look at it yourself (Read the image) and fix templates that look fake (unstyled HTML, overlapping text, empty areas, broken emoji boxes).
- Low-information filter as in v2. Dedup near-identical app screens (perceptual hash).
- `stats.md` as in v2 plus dark-mode share, embedded-photo share in tweets/chats, per-source licence summary.

## Rules
- Only touch `tools/finetune/` (not `tools/finetune/kaggle/sift_train.py`, not `score_local/`, not `runs/`). Do not run Gradle. No personal data: never read or use `tools/phase0/data/` (personal screenshots) — test data stays separate.
- No uploads (no Kaggle push), no git commits. Heavy steps one at a time; Chromium restart every 150 renders as v2 does.
- Respect licences as in the v1 spec; brand names/logos in rendered templates should stay generic (no real logos), but layouts may resemble common apps.
- Run existing tests/linters for the builder if present; add small tests for new pure functions (tag mapping, dark-mode/theme selection, split leakage).
- Finish with a summary: final counts by kind/source/split, size on disk, sample observations from the contact sheet, licences of new sources, OCR timing, and any changes `sift_train.py` needs.
