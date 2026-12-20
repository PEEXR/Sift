# Task: public screenshot-like dataset builder for fine-tuning OmniDeBERTa

## Context
Sift groups phone screenshots into user-made collections (open-ended: memes, chats, recipes, space, anything). We will fine-tune the OmniDeBERTa-300M image encoder on Kaggle so its vectors separate screenshot content better. Training pairs = image + rich text description (+ OCR text). **No personal data**: only public, licence-checked images and images we render ourselves. Collections overlap: one image can be several things at once (a cat meme = meme + animal; a tweet quoting a meme = tweet + meme). The dataset must contain many such multi-topic images and must never assume one label per image.

This task builds the dataset **on the PC** (Linux, Python 3, no GPU needed). A separate task writes the Kaggle notebook later. Do not write training code.

## Location
- Code: `tools/finetune/` (new). Entry point `tools/finetune/build_dataset.py`, helpers as you see fit, templates in `tools/finetune/templates/`.
- Output: `tools/finetune/data/` (add `tools/finetune/data/` to the repo `.gitignore`).
- Use a dedicated venv `tools/finetune/.venv` (requirements in `tools/finetune/requirements.txt`; Playwright + Chromium for rendering, Pillow, `datasets`/`huggingface_hub`, requests). Run downloaded data only as data (never execute code from datasets; `trust_remote_code=False`).

## CLI
`build_dataset.py --n 3000 --out tools/finetune/data/v1 --seed 0 [--only TOPIC,...] [--dry-run]`
- `--n` total images (pilot 3000; must scale to ~15000 later). `--dry-run`: build ~60 images across all sources/templates for inspection.
- Resumable: skips items already on disk; network failures retry then skip with a log line.

## Topic mix (open vocabulary tags; multi-label)
Roughly: our five (tweets, chats, memes, animals, study notes/papers/handwritten notes) together **30–40%**; the rest spread over: recipes, news/articles, shopping/product pages, receipts/payments, maps/travel/tickets, code, sports, music/podcasts, games, settings/system screens, notifications/home screens, forms/login, video/streaming UI, social profiles, space/astronomy, nature/landscapes, food photos, people/selfies-style photos (public-licence only), charts/finance, calendar/reminders, emails, quotes/text-on-background, other everyday screens. Target ≥ 30% of images with 2+ tags.

**Held-out topics:** `recipes`, `space`, `shopping` must be **excluded from the train split entirely** (including as secondary tags). Put ~100 images of each into a separate `heldout` split. Also a general `val` split (~5% of the rest, all other topics).

## Sources
1. **Real public images** (Hugging Face datasets or direct downloads). Candidates to verify (you must check each licence yourself and record it): RICO / Android UI screenshot sets, web/app UI screenshot datasets, DocLayNet or other document-layout sets, arXiv page renders from permissively licensed papers, Oxford-IIIT Pet or other permissive animal photo sets, NASA imagery (public domain) for space, Open Food Facts product images, public meme datasets, Wikimedia Commons. **Allowed licences:** CC0, public domain, CC BY, CC BY-SA, Apache-2.0, MIT, CDLA-Permissive. Anything non-commercial (NC), research-only, unclear, or derived from scraped social media with no licence: **do not download**; list it in `data/<v>/rejected_sources.md` with the reason so the owner can decide. Never use the Hateful Memes dataset.
2. **Rendered phone screenshots** (Playwright, headless Chromium, mobile viewport 412×915 CSS px at device scale factor 2.625 → 1081×2402 PNG; also some 360×800 and dark mode). HTML/CSS templates written by you, generic styling — **no real brand logos, names or exact copies of real apps**; plausible but generic chat app, microblog card, notes app, article reader, recipe page, shop page, settings, notification shade, email, calendar, music player, code editor, receipt, ticket. Fill them from permissively licensed text (e.g. Wikipedia CC BY-SA sentences, permissive dialogue/quote datasets — same licence rules) and from template generators (names, times, prices). Mix in real public photos inside templates (a chat message containing an animal photo, a microblog post with a meme image, an article with a space photo) to create overlapping tags. Some chats in Hinglish/Hindi (Devanagari) and other languages for variety.
3. Some screenshots of mixed/odd content: half-open keyboard, loading spinner, blank screen, error dialog (these are "accidental" screens), plus near-duplicate pairs (same template, tiny change).

## Manifest
`data/<v>/manifest.jsonl`, one line per image:
```json
{"id": "r000123", "path": "images/r000123.png", "split": "train|val|heldout",
 "kind": "real|rendered", "source": "rico", "source_url": "...", "license": "CC BY 4.0",
 "tags": ["chat", "animal"], "known_text": "full visible text if rendered, else null",
 "seed_description": "for rendered items: one or two plain sentences describing everything visible (type of screen, topic, any photo inside), else null",
 "width": 1081, "height": 2402}
```
- Real images keep original aspect; store as PNG or JPEG (quality 92), max long side 2400.
- `data/<v>/sources.md`: table of every source used, licence, count, attribution text.
- `data/<v>/stats.md`: counts per tag, per split, per source, % multi-tag, % rendered.

## Inspection aid
`tools/finetune/contact_sheet.py data/<v> --n 48 --out sheet.jpg`: random grid of thumbnails with id + tags printed under each, for visual review.

## Done when
- `--dry-run` produces ~60 images covering every template and every real source, with manifest, sources.md, stats.md and a contact sheet. Run it yourself and fix errors.
- Do NOT run the full `--n 3000` build (Claude will). Do not run Gradle. Only touch `tools/finetune/`, `.gitignore`.
- Print a summary: sources used + licences, sources rejected + why, templates written, any open questions.

## Review fixes (round 1, from Claude's dry-run review)
1. **Split-exclusive photos.** A given source photo (by source_url) may appear in exactly one split, whether as a standalone real item or embedded in a rendered screen. Held-out-split rendered items draw embedded photos only from a held-out-only pool; train/val never reuse them, and held-out never reuses train/val photos. Found: `Cardamom_buns.jpg` was r000020 (train) and embedded in s000009/s000031 (heldout) and s000035 (train). Add a check to stats.md: "photos shared across splits: 0" and fail the build if not 0.
2. **Attribution for embedded photos.** Rendered items get a manifest field `"embedded": [{"source_url", "license", "attribution", "title"}]`; sources.md lists embedded photos with attribution too. The item's `license` field must list the real licences involved.
3. **Descriptions include embedded photos.** `seed_description` must mention every embedded photo by its content (use the photo's title/category from its source, e.g. "an embedded photo of cardamom buns"), and must not claim the photo matches the text when it doesn't. Prefer matching photos to context where the pool allows (food photo for recipes, animal for animal posts).
4. **Memes.** No empty or placeholder panels ever. Every meme panel uses a real permissively licensed photo. Add more layouts: caption top/bottom over a photo, two-panel with two photos, caption-above-photo reaction style, meme shared inside a chat or microblog post, multi-panel comparison. Draw photos from Wikimedia Commons (CC0/PD/CC BY/BY-SA) categories that suit memes (animals, people reactions, objects, scenery).
5. **Photo reuse.** Grow the photo pools so that in a 3000-image build no photo is used more than 3 times in total; report max and mean reuse in stats.md.
Re-run the dry run, regenerate the contact sheet, and confirm each fix in the summary.

## Round 2: real app screenshots (owner decision)
The owner accepts training on research screenshot datasets whose images show proprietary apps (they were rejected earlier only on that ground). Add them as an **opt-in** source group:
- Flag `--include-app-screens` (default off), target share `--app-share 0.30` of `--n`.
- Candidates: RICO (and its derived sets with captions, e.g. Screen2Words / widget captions on Hugging Face), Android in the Wild, AndroidControl, other public phone-UI screenshot sets. Load without dataset scripts (`trust_remote_code=False`); prefer parquet/webdataset mirrors. Phone screenshots only (portrait), skip tablets/web.
- Manifest: `kind: "app_screen"`, `license` = the dataset's stated licence, plus `"proprietary_content": true`. List them in a separate section of sources.md. Keep everything else from rounds 0–1 (attribution, split-exclusive images, reuse cap).
- `seed_description`: if the dataset has a human caption (Screen2Words) or task text, build a description from it plus the app category; otherwise leave null (the VLM describes it on Kaggle).
- **Tags** from the app's store category and caption keywords, mapped to our tag vocabulary (e.g. Communication → chat, Social → social profile/tweet-like, Shopping → shopping, Food & Drink → recipe/food, Maps & Navigation → map/travel, Finance → finance, Music & Audio → music, Education → study_notes, News & Magazines → article/news). Held-out rule still holds: anything mapping to shopping, recipe or space goes to the heldout split or is dropped, never train.
- Report counts per dataset and per category in stats.md, and the share of app screens per split.
Dry run into `tools/finetune/data/dryrun3` with `--include-app-screens`, contact sheet, report.

### Round 2 recipe (Claude scouted; follow this exactly — two earlier attempts were OOM-killed while exploring)
Do NOT explore other datasets and do NOT load `Voxel51/rico/samples.json` (535 MB single JSON). Use exactly these two sources, read with `pyarrow.parquet` over `huggingface_hub.HfFileSystem`, **one row group at a time** (`ParquetFile.read_row_group(i, columns=[...])`), never `datasets.load_dataset` on them, never more than one file open:
1. `datasets/bevaya/RICO-Screen2Words/data/train-0000{0..7}-of-00008.parquet` (labels CC BY 4.0; ~1,968 rows/file, 20 row groups). Columns to read: `screenId, captions, app_package_name, play_store_name, category, image` (`image` is `{bytes, path}`; skip `image_icon`, `image_semantic`, `view_hierarchy`, `semantic_annotations`). `category` is the Play Store category → tags via a mapping table in config.py (e.g. Communication→chat, Social→social/profile, Shopping→shopping, Food & Drink→recipe/food, Maps & Navigation→map/travel, Finance→finance, Music & Audio→music, Education/Books & Reference→study_notes, News & Magazines→article/news, Weather, Sports→sports, Travel & Local→travel, Health & Fitness, Photography, Entertainment/Video Players→video, Productivity, Tools→settings, Games→game, Lifestyle, Business, Medical, Dating→chat/profile, Comics, Auto & Vehicles; add caption-keyword tags too (e.g. "login"/"sign in"→form, "map"→map, "chat"/"message"→chat, "recipe"→recipe). `seed_description` = "A screenshot of the Android app '<play_store_name>' (<category>): " + the first caption (other captions may be appended).
2. `datasets/smolagents/android-control/data/test-000{00..02}-of-00067.parquet` (1 row group per file, ~200 MB each — read one file, process, release, then the next). Columns: `goal, screenshots_b64, actions, step_instructions`. Take at most 2 screenshots per episode (first and middle), base64-decode → image. App from `actions[].app_name` where present. Tags from goal/step text keywords + app name (same vocabulary). `seed_description` = "A screenshot from the Android app '<app>' while a user works on: <goal>" (step instruction for that screenshot if available). License field: as stated on the dataset card (record "unspecified" if none) — owner accepted.
- Mix: ~75% RICO, ~25% AndroidControl within the app-screen share. Portrait only (height > width).
- Held-out rule as before (shopping/recipe/space → heldout or dropped, never train), split-exclusive images (by screenId / episode+step), reuse cap.
- Save images as JPEG q92, long side ≤ 2400.
- Peak RSS of build_dataset.py must stay < 2 GB; print peak RSS (`resource.getrusage`) at the end of the dry run.

## Round 3 (after external review; Claude verified each item)
1. **Low-information filter** for every image (all kinds) before saving: drop near-uniform images (e.g. grayscale std < ~12, or > 90% of pixels within the 3 most common colours after quantization, or very low edge density). This removes black camera frames, blank pages and WebSight colour-bar pages. Keep the deliberate `accidental` renders (they are tagged and wanted) — exempt items tagged `accidental` but cap them at 3% of the set. Report dropped counts per source in stats.md.
2. **Tighten `settings`:** only when the caption/goal/known text literally mentions settings/preferences/options screens, or the app is a system settings app; remove generic triggers (display, toggle, permissions, battery, volume) and drop the blanket Tools/Personalization → settings category mapping. Report the new tag share.
3. **Login/permission/dialog app screens:** keep them (users do screenshot these), but cap at 5% of app screens.
4. **Stratified val:** choose ~5% of each kind (real, rendered, app_screen) deterministically for val, not an independent coin flip; same split-exclusivity rules.
5. Dry run with `--include-app-screens` into `tools/finetune/data/dryrun4`, contact sheet, stats. Keep peak RSS < 2 GB and report it.
