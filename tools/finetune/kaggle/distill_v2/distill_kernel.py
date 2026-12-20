#!/usr/bin/env python3
"""Kaggle distillation pilot for OmniDeBERTa-300M c2 (image + OCR) on v2 public dataset.

Stages (all run automatically, resumable under /kaggle/working/distill_v2):
  1. probs   : Score 2,997 public v2 images with qvac/VisionPsy2-850M across 40 broad,
               orthogonal visual/semantic concepts -> teacher_probs.npz
  2. targets : Frozen stock OmniDeBERTa-300M text embeddings of desc.jsonl + 16x16 anchor
               image embeddings -> targets.npz
  3. train   : Fine-tune c2 (stem + image experts only) with:
                 overlap-aware contrastive KL + 0.25 * anchor
                 + distill_weight * (0.5 * BCE(H768 @ norm(e768), p) + 0.5 * BCE(H128 @ norm(e128), p))
               Both linear probe heads H768, H128 are discarded after training.
  4. export  : Export c2d_vision_fp32.onnx + two-step selective int8 quantization
               (MatMul/Gemm per-channel + /word_embeddings/Gather per-tensor) + cosine check.
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def ensure_deps() -> None:
    pkgs = []
    for mod, pkg in [
        ("transformers", "transformers>=4.57.0"),
        ("onnx", "onnx"),
        ("onnxruntime", "onnxruntime"),
    ]:
        try:
            __import__(mod)
        except ImportError:
            pkgs.append(pkg)
    if pkgs:
        print(f"[deps] installing {pkgs}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])


ensure_deps()

import torch
import torch.nn as nn
import torch.nn.functional as F

OMNI_MODEL_ID = "knowledgator/OmniDeBERTa-300M-A115M-Embedder"
OMNI_REVISION = "39b33365a73c29eb91ff64159ad3f24025145093"
TEACHER_MODEL_ID = "qvac/VisionPsy2-850M"

BOS_ID = 1
EOS_ID = 2
IMG_START_ID = 128001
IMG_END_ID = 128002
IMG_EXTRA_ID = 128009
IMG_PATCH_ID = 128011
NUM_PATCHES = 256
MAX_OCR_TOKENS = 256
MAX_TEXT_TOKENS = 512

# 40 broad, orthogonal concepts spanning social, humor, nature, study/work, utility, and UI meta properties.
CONCEPTS: list[tuple[str, str]] = [
    ("social_post", "This screenshot is a text post on X/Twitter, Threads, Bluesky, or a similar social feed."),
    ("comment_section", "This screenshot shows a comment section or reply thread under a post or video."),
    ("private_chat", "This screenshot is a private messaging chat (WhatsApp, Telegram, DM, SMS) with message bubbles."),
    ("video_player", "This screenshot shows a video player, Reel, TikTok, or YouTube playback screen."),
    ("profile_page", "This screenshot shows a user profile or account bio page."),
    ("meme", "This screenshot is a meme, joke image, or captioned image meant to be funny."),
    ("comic_art", "This screenshot shows a comic strip, illustration, anime, or digital drawing."),
    ("gaming", "This screenshot is from a video game, score screen, or game interface."),
    ("music_media", "This screenshot shows a music player, album art, playlist, or podcast screen."),
    ("animal", "This screenshot's main subject is an animal (pet, cat, dog, or wildlife)."),
    ("human_portrait", "This screenshot prominently shows a person's face, portrait, or selfie."),
    ("food_drink", "This screenshot prominently shows food, a meal, a dish, or a drink."),
    ("scenery_travel", "This screenshot shows outdoor scenery, landscape, architecture, or a travel scene."),
    ("object_product", "This screenshot prominently shows a physical object, gadget, or clothing item."),
    ("notes_textbook", "This screenshot shows study notes, a textbook page, handwritten notes, or lecture slides."),
    ("exam_question", "This screenshot shows an exam, quiz, or multiple-choice practice question."),
    ("math_formula", "This screenshot contains mathematical equations, derivations, or scientific formulas."),
    ("diagram_chart", "This screenshot shows a chart, graph, plot, flowchart, or technical diagram."),
    ("code_terminal", "This screenshot shows source code, a code editor, terminal output, or a programming error."),
    ("article_doc", "This screenshot shows a news article, blog post, essay, or long-form document."),
    ("recipe", "This screenshot shows a cooking recipe with ingredients or preparation steps."),
    ("table_data", "This screenshot shows a spreadsheet, table, schedule, or structured grid of numbers."),
    ("otp_code", "This screenshot shows a one-time password, verification code, or login code."),
    ("order_status", "This screenshot shows an order, shipping, delivery, refund, or booking status update."),
    ("payment_receipt", "This screenshot shows a payment confirmation, invoice, receipt, bank transfer, or bill."),
    ("ticket_pass", "This screenshot shows a ticket, boarding pass, reservation, or QR entry pass."),
    ("coupon_offer", "This screenshot shows a discount coupon, promo code, sale offer, or limited-time deal."),
    ("calendar_deadline", "This screenshot shows a calendar event, appointment, reminder, or deadline date."),
    ("shopping_listing", "This screenshot shows an online shopping product listing with a price and buy button."),
    ("map_navigation", "This screenshot shows a map, GPS directions, route, or location pin."),
    ("settings_menu", "This screenshot shows app settings, preferences, toggles, or a system menu."),
    ("notification_list", "This screenshot shows a notifications list, inbox, or email list."),
    ("search_results", "This screenshot shows search engine or in-app search results."),
    ("login_form", "This screenshot shows a login, sign-up, password, or permission prompt."),
    ("error_dialog", "This screenshot shows an error message, warning popup, crash, or failed-to-load screen."),
    ("home_lock_screen", "This screenshot shows a phone home screen, app icons, launcher, or lock screen."),
    ("dark_mode", "This image has a predominantly dark background or dark mode interface."),
    ("dense_text", "This image is dense with readable text (many lines or paragraphs)."),
    ("mostly_visual", "This image is mostly photographic or visual with little or no text."),
    ("real_photo", "This image is a real-world camera photo rather than a phone or app UI screenshot."),
]
CONCEPT_NAMES = [c[0] for c in CONCEPTS]
SYSTEM_PROMPT = "You are a careful screenshot classifier. Answer with exactly one word: Yes or No."


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def find_file(root: Path, name: str) -> Path:
    direct = root / name
    if direct.is_file():
        return direct
    for p in root.rglob(name):
        if p.is_file():
            return p
    raise FileNotFoundError(f"Could not find {name} under {root}")


def load_manifest_and_aux() -> tuple[Path, list[dict[str, Any]], dict[str, str], dict[str, str]]:
    k_in = Path("/kaggle/input")
    manifest_path = find_file(k_in, "manifest.jsonl")
    ds_dir = manifest_path.parent
    items = [json.loads(l) for l in manifest_path.read_text().splitlines() if l.strip()]

    desc_path = find_file(k_in, "desc.jsonl")
    ocr_path = find_file(k_in, "ocr.jsonl")
    descs = {d["id"]: d.get("description", "") for d in map(json.loads, open(desc_path))}
    ocrs = {d["id"]: re.sub(r"\s+", " ", (d.get("ocr_text") or "")).strip() for d in map(json.loads, open(ocr_path))}
    print(f"[data] ds_dir={ds_dir} items={len(items)} descs={len(descs)} ocrs={len(ocrs)}", flush=True)
    return ds_dir, items, descs, ocrs


def item_img_path(ds_dir: Path, item: dict[str, Any]) -> Path:
    rel = item.get("path") or item.get("image_path") or item.get("file") or ""
    p = ds_dir / rel
    if p.is_file():
        return p
    return find_file(ds_dir, Path(rel).name)


def answer_kind(tok_str: str) -> int:
    t = tok_str.strip().strip(".:,;\"'`").lower()
    if t == "yes":
        return 1
    if t == "no":
        return 0
    return -1


def stage_teacher_probs(ds_dir: Path, items: list[dict[str, Any]], work: Path) -> Path:
    out_path = work / "teacher_probs.npz"
    if out_path.is_file():
        print(f"[probs] Found {out_path}; skipping.", flush=True)
        return out_path
    try:
        cached = find_file(Path("/kaggle/input"), "teacher_probs.npz")
        print(f"[probs] Using cached {cached}", flush=True)
        return cached
    except FileNotFoundError:
        pass

    # Keep bulky temp files (img512, llamacpp, gguf) in /tmp so /kaggle/working stays tiny!
    tmp_dir = Path("/tmp/distill_scratch")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # 1) Write concepts40.json + resized 512px list.txt for sift-sys1 (parallelized)
    q_path = tmp_dir / "concepts40.json"
    q_path.write_text(json.dumps({
        "system": SYSTEM_PROMPT,
        "coll": CONCEPT_NAMES,
        "questions": [[k, stmt] for k, stmt in CONCEPTS],
    }, indent=1))

    list_path = tmp_dir / "list_all.txt"
    img_cache = tmp_dir / "img512"
    img_cache.mkdir(exist_ok=True)

    from concurrent.futures import ThreadPoolExecutor

    def _prep_one(it: dict[str, Any]) -> str:
        iid = str(it["id"])
        src = item_img_path(ds_dir, it)
        dst = img_cache / f"{iid}.jpg"
        if not dst.is_file():
            im = Image.open(src).convert("RGB")
            w, h = im.size
            s = 512.0 / max(w, h)
            if s < 1.0:
                im = im.resize((max(32, round(w * s)), max(32, round(h * s))), Image.Resampling.LANCZOS)
            im.save(dst, "JPEG", quality=90)
        return f"{iid}\t{dst}"

    t_prep = time.time()
    with ThreadPoolExecutor(max_workers=max(2, os.cpu_count() or 4)) as ex:
        lines = list(ex.map(_prep_one, items))
    list_path.write_text("\n".join(lines) + "\n")
    print(f"[probs] prepared {len(lines)} images in {img_cache} ({time.time()-t_prep:.1f}s)", flush=True)

    # 2) Build sift-sys1 with CUDA (SM75 for T4; GGML_CUDA_NO_VMM skips libcuda.so stub)
    sys1_bin = tmp_dir / "sift-sys1"
    llama_dir = tmp_dir / "llamacpp"
    sys1_src = find_file(Path("/kaggle/input"), "sys1.cpp")
    if not sys1_bin.is_file():
        if not llama_dir.is_dir():
            print("[probs] cloning llama.cpp @ 9c9074e ...", flush=True)
            subprocess.check_call(["git", "clone", "--filter=blob:none", "https://github.com/ggml-org/llama.cpp.git", str(llama_dir)])
            subprocess.check_call(["git", "-C", str(llama_dir), "checkout", "9c9074e"])
        build_dir = llama_dir / "build"
        cuda_arch = "75"
        if torch.cuda.is_available():
            cc = torch.cuda.get_device_capability(0)
            cuda_arch = f"{cc[0]}{cc[1]}"
        print(f"[probs] building llama.cpp + mtmd (CUDA arch={cuda_arch}, NO_VMM=ON) ...", flush=True)
        subprocess.check_call([
            "cmake", "-S", str(llama_dir), "-B", str(build_dir),
            "-DGGML_CUDA=ON", "-DGGML_CUDA_NO_VMM=ON", f"-DCMAKE_CUDA_ARCHITECTURES={cuda_arch}",
            "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_TESTS=OFF",
            "-DLLAMA_BUILD_SERVER=OFF", "-DLLAMA_CURL=OFF",
            "-DCMAKE_BUILD_TYPE=Release",
        ])
        ncpu = str(os.cpu_count() or 4)
        subprocess.check_call(["cmake", "--build", str(build_dir), "--target", "llama", "mtmd", "-j", ncpu])
        print("[probs] compiling sift-sys1 ...", flush=True)
        subprocess.check_call([
            "g++", "-O2", "-std=c++17", "-Wno-deprecated-declarations",
            str(sys1_src),
            f"-I{llama_dir}/include", f"-I{llama_dir}/ggml/include",
            f"-I{llama_dir}/tools/mtmd", f"-I{llama_dir}/vendor",
            f"-L{build_dir}/bin", "-lmtmd", "-lllama", "-lggml", "-lggml-base",
            f"-Wl,-rpath,{build_dir}/bin",
            "-o", str(sys1_bin),
        ])

    # 3) Download VisionPsy2-850M Q8_0 GGUF + mmproj
    gguf_dir = tmp_dir / "gguf"
    gguf_dir.mkdir(exist_ok=True)
    m_path = gguf_dir / "VisionPsy2-850M-q8_0.gguf"
    mm_path = gguf_dir / "mmproj-VisionPsy2-850M-q8.gguf"
    for url, dst in [
        ("https://huggingface.co/qvac/VisionPsy2-850M-GGUF/resolve/main/VisionPsy2-850M-q8_0.gguf", m_path),
        ("https://huggingface.co/qvac/VisionPsy2-850M-GGUF/resolve/main/mmproj-VisionPsy2-850M-q8.gguf", mm_path),
    ]:
        if not dst.is_file():
            print(f"[probs] downloading {dst.name} ...", flush=True)
            subprocess.check_call(["curl", "-sSL", "-o", str(dst), url])
            print(f"[probs] downloaded {dst.name} ({dst.stat().st_size/1048576:.1f} MB)", flush=True)

    # 4) 5-image smoke sanity check BEFORE running all 2,997!
    smoke_jsonl = work / "teacher_smoke.jsonl"
    if smoke_jsonl.is_file():
        smoke_jsonl.unlink()
    cmd_smoke = [
        str(sys1_bin), "-m", str(m_path), "-mm", str(mm_path),
        "-q", str(q_path), "-l", str(list_path), "-o", str(smoke_jsonl),
        "--image-max-tokens", "192", "-c", "2048", "--fa", "on", "--no-sys-cache",
        "--prompt-fmt", "short", "--limit", "5",
    ]
    print("[probs] running 5-image smoke check ...", flush=True)
    subprocess.check_call(cmd_smoke)
    smoke_rows = [json.loads(l) for l in smoke_jsonl.read_text().splitlines() if l.strip()]
    assert len(smoke_rows) == 5, f"Expected 5 smoke rows, got {len(smoke_rows)}"
    all_ps = []
    for r in smoke_rows:
        ps = r["coll"]
        all_ps.extend(ps.values())
        top5 = sorted(ps.items(), key=lambda x: x[1], reverse=True)[:5]
        print(f"  [smoke] {r['file']} ({r['seconds']:.2f}s) top5=" + ", ".join(f"{k}:{v:.2f}" for k, v in top5), flush=True)
    mean_p = float(np.mean(all_ps))
    print(f"[probs] smoke mean_p={mean_p:.3f}", flush=True)
    assert 0.03 < mean_p < 0.95, f"SANITY CHECK FAILED: smoke mean_p={mean_p:.4f} out of range (0.03, 0.95)!"

    # 5) Run all 2,997 images (resumable!)
    raw_jsonl = work / "teacher_probs.jsonl"
    cmd_full = [
        str(sys1_bin), "-m", str(m_path), "-mm", str(mm_path),
        "-q", str(q_path), "-l", str(list_path), "-o", str(raw_jsonl),
        "--image-max-tokens", "192", "-c", "2048", "--fa", "on", "--no-sys-cache",
        "--prompt-fmt", "short",
    ]
    print("[probs] running full 2,997-image sift-sys1 teacher scoring ...", flush=True)
    subprocess.check_call(cmd_full)

    # 6) Convert JSONL -> teacher_probs.npz
    row_map = {json.loads(l)["file"]: json.loads(l)["coll"] for l in open(raw_jsonl) if l.strip()}
    N = len(items)
    K = len(CONCEPT_NAMES)
    all_ids = [str(it["id"]) for it in items]
    probs = np.zeros((N, K), dtype=np.float32)
    for i, iid in enumerate(all_ids):
        d = row_map[iid]
        for j, k in enumerate(CONCEPT_NAMES):
            probs[i, j] = float(d[k])
    p_clip = np.clip(probs, 1e-6, 1.0 - 1e-6)
    logits = np.log(p_clip / (1.0 - p_clip)).astype(np.float32)
    np.savez_compressed(out_path, ids=np.array(all_ids), concepts=np.array(CONCEPT_NAMES), logits=logits, probs=probs)
    print(f"[probs] DONE -> {out_path} shape={probs.shape} mean_p={probs.mean():.3f}", flush=True)

    # Free disk before OmniDeBERTa training
    for p in (m_path, mm_path):
        if p.is_file():
            p.unlink()
    return out_path


def preprocess_omni_pil(img: Image.Image) -> torch.Tensor:
    im = img.convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)
    arr = (np.asarray(im, dtype=np.float32) / 255.0 - 0.5) / 0.5
    return torch.from_numpy(arr.transpose(2, 0, 1))


def build_c2_ids(ocr_ids: list[int]) -> list[int]:
    return [BOS_ID, IMG_EXTRA_ID, IMG_START_ID] + [IMG_PATCH_ID] * NUM_PATCHES + [IMG_END_ID] + ocr_ids[:MAX_OCR_TOKENS] + [EOS_ID]


def load_omni(device: torch.device):
    from transformers import AutoModel, AutoProcessor
    proc = AutoProcessor.from_pretrained(OMNI_MODEL_ID, revision=OMNI_REVISION, trust_remote_code=True)
    model = AutoModel.from_pretrained(OMNI_MODEL_ID, revision=OMNI_REVISION, trust_remote_code=True)
    model = model.to(device).eval()
    return model, proc


def stage_targets(ds_dir: Path, items: list[dict[str, Any]], descs: dict[str, str], work: Path) -> Path:
    out_path = work / "targets.npz"
    if out_path.is_file():
        print(f"[targets] Found {out_path}; skipping.", flush=True)
        return out_path
    try:
        cached = find_file(Path("/kaggle/input"), "targets.npz")
        print(f"[targets] Using cached {cached}", flush=True)
        return cached
    except FileNotFoundError:
        pass
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, proc = load_omni(device)
    model = model.float()
    tok = proc.tokenizer
    N = len(items)
    desc_embs = np.zeros((N, 768), dtype=np.float32)
    anchor_embs = np.zeros((N, 768), dtype=np.float32)
    empty_pv = torch.zeros((0, 3, 256, 256), dtype=torch.float32, device=device)

    with torch.inference_mode():
        # Text descriptions
        for s0 in range(0, N, 64):
            s1 = min(N, s0 + 64)
            texts = ["task: search result | query: " + descs.get(str(it["id"]), "") for it in items[s0:s1]]
            enc = tok(texts, padding=True, truncation=True, max_length=MAX_TEXT_TOKENS, return_tensors="pt")
            ids = enc["input_ids"].to(device)
            mask = enc["attention_mask"].to(device)
            out = model(input_ids=ids, attention_mask=mask, pixel_values=empty_pv)
            emb = out[0] if isinstance(out, tuple) else getattr(out, "pooler_output", out.last_hidden_state[:, 0])
            emb = F.normalize(emb.float(), dim=-1)
            desc_embs[s0:s1] = emb.cpu().numpy()

        # 16x16 image-only anchor embeddings
        base_ids = build_c2_ids([])
        for s0 in range(0, N, 32):
            s1 = min(N, s0 + 32)
            pvs = torch.stack([preprocess_omni_pil(Image.open(item_img_path(ds_dir, it))) for it in items[s0:s1]]).to(device)
            B = s1 - s0
            ids = torch.tensor([base_ids] * B, dtype=torch.long, device=device)
            mask = torch.ones_like(ids)
            out = model(input_ids=ids, attention_mask=mask, pixel_values=pvs)
            emb = out[0] if isinstance(out, tuple) else getattr(out, "pooler_output", out.last_hidden_state[:, 0])
            emb = F.normalize(emb.float(), dim=-1)
            anchor_embs[s0:s1] = emb.cpu().numpy()
            if (s1 % 640 == 0) or s1 == N:
                print(f"[targets] anchors {s1}/{N}", flush=True)

    np.savez_compressed(out_path, desc_embs=desc_embs, anchor_embs=anchor_embs)
    del model, proc
    torch.cuda.empty_cache()
    print(f"[targets] DONE -> {out_path}", flush=True)
    return out_path


def is_trainable_param(name: str) -> bool:
    return any(k in name for k in ("patch_proj", "embed_proj", "image_intermediate", "image_output", "image_norm", "row_pos", "col_pos", "pos_emb"))


MODALITY_TEXT = 0
MODALITY_IMAGE = 1


def compute_positions_2d(
    modality_ids: torch.Tensor,
    rows: int = 16,
    cols: int = 16,
    relative_2d_stride: int = 32,
) -> torch.Tensor:
    extra = relative_2d_stride - cols
    is_patch = (modality_ids == MODALITY_IMAGE).long()
    index = is_patch.cumsum(1) - is_patch
    finished = index // (rows * cols)
    row = torch.where(is_patch.bool(), (index % (rows * cols)) // cols, torch.zeros_like(index))
    shift = extra * ((rows - 1) * finished + row)
    return torch.arange(modality_ids.shape[1], device=modality_ids.device)[None] + shift


class VisionOnnxWrapper(nn.Module):
    """ONNX-friendly wrapper around OmniDebertaModel (avoids aten::isin and static bincount)."""

    def __init__(self, model: nn.Module, rows: int = 16, cols: int = 16):
        super().__init__()
        self.model = model
        self.rows = rows
        self.cols = cols
        self.patch_size = model.config.patch_size
        self.image_token_id = model.config.image_token_id
        self.embed_token_id = model.config.embed_token_id
        self.relative_2d_stride = model.config.relative_2d_stride
        self.register_buffer(
            "routed_token_ids",
            torch.tensor(list(model.config.expert_routed_token_ids), dtype=torch.long),
            persistent=False,
        )

    def _image_stem(self, pixel_values: torch.Tensor) -> torch.Tensor:
        stem = self.model.embeddings.image_stem
        images, channels = pixel_values.shape[:2]
        r, c, p = self.rows, self.cols, self.patch_size
        x = pixel_values.to(stem.patch_proj.weight.dtype)
        x = x.reshape(images, channels, r, p, c, p).permute(0, 2, 4, 3, 5, 1)
        x = stem.patch_proj(x.reshape(images, r * c, p * p * channels))
        pos = (
            stem.row_embeddings.weight[:, None, :] + stem.column_embeddings.weight[None, :, :]
        ).reshape(1, r * c, -1)
        return stem.layer_norm(x + pos.to(x.dtype))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
    ) -> torch.Tensor:
        emb_mod = self.model.embeddings
        encoder = self.model.encoder

        modality_ids = torch.zeros_like(input_ids)
        modality_ids = modality_ids.masked_fill(input_ids == self.image_token_id, MODALITY_IMAGE)

        hidden_states = emb_mod.word_embeddings(input_ids)
        if emb_mod.position_embeddings is not None:
            pos = torch.arange(input_ids.shape[1], device=input_ids.device)
            hidden_states = hidden_states + emb_mod.position_embeddings(pos)[None]
        if emb_mod.embed_proj is not None:
            hidden_states = emb_mod.embed_proj(hidden_states)
        hidden_states = emb_mod.LayerNorm(hidden_states)

        patches = self._image_stem(pixel_values)
        patches_flat = patches.reshape(-1, patches.shape[-1]).to(hidden_states.dtype)
        hidden_dim = hidden_states.shape[-1]
        img_pos = torch.nonzero((modality_ids == MODALITY_IMAGE).reshape(-1), as_tuple=False).reshape(-1)
        flat_emb = hidden_states.reshape(-1, hidden_dim)
        flat_emb = flat_emb.scatter(0, img_pos[:, None].expand(-1, hidden_dim), patches_flat)
        hidden_states = flat_emb.view_as(hidden_states)

        hidden_states = hidden_states + emb_mod.modality_embeddings(modality_ids).to(hidden_states.dtype)
        hidden_states = hidden_states * attention_mask[..., None].to(hidden_states.dtype)

        attn_bias = (1.0 - attention_mask[:, None, None, :].to(hidden_states.dtype)) * torch.finfo(
            hidden_states.dtype
        ).min

        rel_embeddings = encoder.get_rel_embedding()
        sequential = grid = None
        if rel_embeddings is not None:
            order = torch.arange(hidden_states.shape[1], device=hidden_states.device)[None]
            positions_2d = compute_positions_2d(
                modality_ids, rows=self.rows, cols=self.cols, relative_2d_stride=self.relative_2d_stride
            )
            mod_ns = sys.modules[encoder.__class__.__module__]
            build_rel = mod_ns.build_relative_position
            sequential = encoder.position_index(
                build_rel(order, encoder.position_buckets, encoder.max_relative_positions)
            )
            if self.model.config.relative_2d_layers:
                grid = encoder.position_index(
                    build_rel(positions_2d, encoder.position_buckets, encoder.max_relative_positions)
                )

        has_img = (modality_ids == MODALITY_IMAGE).any(1)
        medium = torch.where(
            has_img,
            torch.full_like(has_img, MODALITY_IMAGE, dtype=torch.long),
            torch.full_like(has_img, MODALITY_TEXT, dtype=torch.long),
        )
        special = (modality_ids == MODALITY_TEXT) & (
            input_ids.unsqueeze(-1) == self.routed_token_ids.view(1, 1, -1)
        ).any(-1)
        expert_ids = torch.where(special, medium[:, None], modality_ids).reshape(-1)

        is_img = expert_ids == MODALITY_IMAGE
        img_idx = torch.nonzero(is_img, as_tuple=False).reshape(-1)
        txt_idx = torch.nonzero(~is_img, as_tuple=False).reshape(-1)

        dummy_idx = torch.ones_like(is_img, dtype=torch.long).sum().reshape(1)
        img_idx_plus = torch.cat([img_idx, dummy_idx], dim=0)
        txt_idx_plus = torch.cat([txt_idx, dummy_idx], dim=0)
        dummy_row = torch.zeros((1, hidden_dim), dtype=hidden_states.dtype, device=hidden_states.device)

        for idx, layer in enumerate(encoder.layer, start=1):
            rel_pos = grid if grid is not None and idx in encoder.relative_2d_layers else sequential
            attn_out = layer.attention(hidden_states, attn_bias, rel_pos, rel_embeddings)
            flat = attn_out.reshape(-1, hidden_dim)
            flat_pad = torch.cat([flat, dummy_row], dim=0)

            txt_in = flat_pad.index_select(0, txt_idx_plus)
            img_in = flat_pad.index_select(0, img_idx_plus)
            txt_out = layer.output(layer.intermediate(txt_in), txt_in)
            img_out = layer.image_output(layer.image_intermediate(img_in), img_in)

            out_pad = torch.zeros_like(flat_pad)
            out_pad = out_pad.scatter(0, txt_idx_plus[:, None].expand(-1, hidden_dim), txt_out)
            out_pad = out_pad.scatter(0, img_idx_plus[:, None].expand(-1, hidden_dim), img_out)
            hidden_states = out_pad[:-1].view_as(attn_out)

        pool_pos = (input_ids == self.embed_token_id).int().argmax(1)
        pooled = hidden_states.gather(1, pool_pos[:, None, None].expand(-1, 1, hidden_dim)).squeeze(1)
        pooled = self.model.pooler(pooled)
        return F.normalize(pooled.float(), p=2, dim=-1).to(pooled.dtype)


def stage_train_and_export(
    ds_dir: Path,
    items: list[dict[str, Any]],
    ocrs: dict[str, str],
    targets_path: Path,
    probs_path: Path,
    work: Path,
) -> None:
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, proc = load_omni(device)
    model = model.float()
    tok = proc.tokenizer

    n_train_p = 0
    for name, p in model.named_parameters():
        req = is_trainable_param(name)
        p.requires_grad_(req)
        if req:
            n_train_p += p.numel()
    print(f"[train] trainable params: {n_train_p/1e6:.2f}M", flush=True)

    t_data = np.load(targets_path)
    desc_embs_all = torch.from_numpy(t_data["desc_embs"]).float()
    anchor_embs_all = torch.from_numpy(t_data["anchor_embs"]).float()
    p_data = np.load(probs_path, allow_pickle=True)
    teacher_probs_all = torch.from_numpy(p_data["probs"]).float()

    # Deterministic 90/10 split (matches pilot)
    N = len(items)
    order = list(range(N))
    random.Random(42).shuffle(order)
    val_set = set(order[: max(100, N // 10)])
    train_idx = [i for i in range(N) if i not in val_set]
    val_idx = sorted(val_set)
    print(f"[train] split train={len(train_idx)} val={len(val_idx)}", flush=True)

    # Probe heads (discarded after training!)
    # Initialize biases to logit(train mean teacher prob) and use learnable scale on L2-normalized vectors
    # so BCE starts calibrated and immediately drives real gradients into the backbone!
    K = len(CONCEPTS)
    head768 = nn.Linear(768, K).to(device)
    head128 = nn.Linear(128, K).to(device)
    with torch.no_grad():
        mean_p = teacher_probs_all[train_idx].mean(dim=0).clamp(1e-3, 1.0 - 1e-3)
        init_bias = torch.log(mean_p / (1.0 - mean_p)).to(device)
        head768.bias.copy_(init_bias)
        head128.bias.copy_(init_bias)
        nn.init.normal_(head768.weight, std=0.5)
        nn.init.normal_(head128.weight, std=0.5)
    head_scale768 = nn.Parameter(torch.tensor(8.0, device=device))
    head_scale128 = nn.Parameter(torch.tensor(8.0, device=device))
    logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), device=device))
    baseline_bce = float(F.binary_cross_entropy(mean_p.expand_as(teacher_probs_all[train_idx]), teacher_probs_all[train_idx]).item())
    print(f"[train] constant-prior baseline BCE={baseline_bce:.4f} (beat this!)", flush=True)

    # Pre-tokenize OCR once
    ocr_ids_all: list[list[int]] = []
    for it in items:
        o = ocrs.get(str(it["id"]), "")
        ocr_ids_all.append(tok.encode(o, add_special_tokens=False)[:MAX_OCR_TOKENS] if o else [])

    # Pre-load 256x256 uint8 images into RAM (~590 MB for 2,997 images, parallelized)
    from concurrent.futures import ThreadPoolExecutor
    imgs_u8 = np.empty((N, 3, 256, 256), dtype=np.uint8)
    def _load_one(i: int) -> None:
        im = Image.open(item_img_path(ds_dir, items[i])).convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)
        imgs_u8[i] = np.asarray(im, dtype=np.uint8).transpose(2, 0, 1)
    t_pre = time.time()
    with ThreadPoolExecutor(max_workers=max(2, os.cpu_count() or 4)) as ex:
        list(ex.map(_load_one, range(N)))
    print(f"[train] preloaded {N} images into RAM ({time.time()-t_pre:.1f}s)", flush=True)

    epochs = 4
    batch_size = 64
    micro_bs = 16
    distill_weight = 2.0
    anchor_weight = 0.25
    target_tau = 0.05

    backbone_params = [p for p in model.parameters() if p.requires_grad]
    head_params = list(head768.parameters()) + list(head128.parameters()) + [head_scale768, head_scale128]
    params = backbone_params + head_params + [logit_scale]
    opt = torch.optim.AdamW([
        {"params": backbone_params + [logit_scale], "lr": 1e-4, "weight_decay": 0.01},
        {"params": head_params, "lr": 5e-3, "weight_decay": 0.01},
    ])
    total_steps = epochs * (len(train_idx) // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=1e-5)

    def make_mb(idxs: list[int]):
        seqs = [build_c2_ids(ocr_ids_all[i]) for i in idxs]
        ml = max(len(s) for s in seqs)
        ids = torch.zeros((len(seqs), ml), dtype=torch.long, device=device)
        mask = torch.zeros((len(seqs), ml), dtype=torch.long, device=device)
        for j, s in enumerate(seqs):
            ids[j, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            mask[j, : len(s)] = 1
        pv = torch.from_numpy(imgs_u8[idxs]).to(device, dtype=torch.float32)
        pv = (pv / 255.0 - 0.5) / 0.5
        return ids, mask, pv

    def fwd_emb(idxs: list[int]) -> torch.Tensor:
        ids, mask, pv = make_mb(idxs)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            out = model(input_ids=ids, attention_mask=mask, pixel_values=pv)
            emb = out[0] if isinstance(out, tuple) else getattr(out, "pooler_output", out.last_hidden_state[:, 0])
        return emb.float()

    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    step = 0
    history = []
    for ep in range(1, epochs + 1):
        model.train()
        head768.train()
        head128.train()
        rng = random.Random(42 + ep)
        ep_idx = train_idx[:]
        rng.shuffle(ep_idx)
        losses, bces, conts = [], [], []
        t0 = time.time()
        for b0 in range(0, len(ep_idx) - batch_size + 1, batch_size):
            b_idx = ep_idx[b0 : b0 + batch_size]
            opt.zero_grad(set_to_none=True)

            # GradCache Pass 1 (no_grad)
            chunks = []
            with torch.no_grad():
                for m0 in range(0, batch_size, micro_bs):
                    chunks.append(fwd_emb(b_idx[m0 : m0 + micro_bs]).detach())
            emb_leaf = torch.cat(chunks, dim=0).requires_grad_(True)

            emb_n = F.normalize(emb_leaf, dim=-1)
            emb128_n = F.normalize(emb_leaf[:, :128], dim=-1)
            d_n = F.normalize(desc_embs_all[b_idx].to(device), dim=-1)
            a_n = F.normalize(anchor_embs_all[b_idx].to(device), dim=-1)
            tp = teacher_probs_all[b_idx].to(device)

            inv_tau = logit_scale.clamp(min=0.0, max=math.log(100.0)).exp()
            logits = (emb_n @ d_n.T) * inv_tau
            with torch.no_grad():
                ds = d_n @ d_n.T
                t_row = F.softmax(ds / target_tau, dim=1)
                t_col = F.softmax(ds.T / target_tau, dim=1)
            cont = 0.5 * (
                F.kl_div(F.log_softmax(logits, dim=1), t_row, reduction="batchmean")
                + F.kl_div(F.log_softmax(logits.T, dim=1), t_col, reduction="batchmean")
            )
            anc = (1.0 - (emb_n * a_n).sum(dim=-1)).mean()
            bce768 = F.binary_cross_entropy_with_logits(head768(emb_n) * head_scale768.clamp(0.5, 30.0), tp)
            bce128 = F.binary_cross_entropy_with_logits(head128(emb128_n) * head_scale128.clamp(0.5, 30.0), tp)
            bce = 0.5 * (bce768 + bce128)
            loss = cont + anchor_weight * anc + distill_weight * bce

            scaler.scale(loss).backward()
            cached_grad = emb_leaf.grad.detach()

            # GradCache Pass 2
            for m0 in range(0, batch_size, micro_bs):
                m_idx = b_idx[m0 : m0 + micro_bs]
                mb_emb = fwd_emb(m_idx)
                (mb_emb * cached_grad[m0 : m0 + len(m_idx)]).sum().backward()

            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            losses.append(float(loss.item()))
            bces.append(float(bce.item()))
            conts.append(float(cont.item()))

        # Quick val retrieval R@1
        model.eval()
        with torch.no_grad():
            ve = np.concatenate([F.normalize(fwd_emb(val_idx[i : i + 32]), dim=-1).cpu().numpy() for i in range(0, len(val_idx), 32)], axis=0)
            vd = F.normalize(desc_embs_all[val_idx], dim=-1).numpy()
            sim = ve @ vd.T
            r1 = float((sim.argmax(axis=1) == np.arange(len(val_idx))).mean())
        row = {"epoch": ep, "loss": float(np.mean(losses)), "cont": float(np.mean(conts)), "bce": float(np.mean(bces)), "val_r1": r1, "sec": round(time.time() - t0, 1)}
        history.append(row)
        print(f"[train] ep {ep}/{epochs} | loss={row['loss']:.4f} cont={row['cont']:.4f} bce={row['bce']:.4f} val_R@1={r1:.4f} ({row['sec']}s)", flush=True)

    (work / "train_metrics.json").write_text(json.dumps({
        "history": history,
        "baseline_bce": baseline_bce,
        "concepts": CONCEPT_NAMES,
        "distill_weight": distill_weight,
    }, indent=2))

    # Save trained weights BEFORE ONNX export so progress is never lost
    trainable_state = {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad}
    torch.save(trainable_state, work / "c2d_trainable.pt")
    print(f"[train] saved c2d_trainable.pt ({len(trainable_state)} tensors)", flush=True)

    # Export fp32 ONNX (legacy opset 17 with aten::isin-free wrapper, verbose=False for tiny logs)
    model = model.to(torch.device("cpu")).eval()
    model.config._attn_implementation = "eager"
    wrapper = VisionOnnxWrapper(model, rows=16, cols=16).eval()
    seq_a = build_c2_ids([500, 501, 502, 503])
    seq_b = build_c2_ids([500, 501]) + [0, 0]
    d_ids = torch.tensor([seq_a, seq_b], dtype=torch.long)
    d_mask = torch.tensor([[1] * len(seq_a), [1] * (len(seq_b) - 2) + [0, 0]], dtype=torch.long)
    d_pv = torch.randn(2, 3, 256, 256, dtype=torch.float32)

    fp32_path = work / "c2d_vision_fp32.onnx"
    torch.onnx.export(
        wrapper,
        (d_ids, d_mask, d_pv),
        str(fp32_path),
        input_names=["input_ids", "attention_mask", "pixel_values"],
        output_names=["sentence_embedding"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "length"},
            "attention_mask": {0: "batch", 1: "length"},
            "pixel_values": {0: "images"},
            "sentence_embedding": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
        verbose=False,
        do_constant_folding=True,
    )
    print(f"[export] wrote {fp32_path} ({fp32_path.stat().st_size/1048576:.1f} MB)", flush=True)

    # Verify fp32 ONNX against PyTorch on the dummy batch (batch=2 and text-only!)
    import onnxruntime as ort
    sess = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref_out = wrapper(d_ids, d_mask, d_pv).numpy()
    ort_out = sess.run(None, {
        "input_ids": d_ids.numpy(),
        "attention_mask": d_mask.numpy(),
        "pixel_values": d_pv.numpy(),
    })[0]
    cos_v = float(np.mean(np.sum(
        (ref_out / np.linalg.norm(ref_out, axis=-1, keepdims=True))
        * (ort_out / np.linalg.norm(ort_out, axis=-1, keepdims=True)),
        axis=-1,
    )))
    print(f"[export] fp32 cosine vs torch: {cos_v:.6f}", flush=True)
    # Smoke-test empty pixel_values (text-only embedding path used by app)
    t_ids = np.array([[BOS_ID, 500, 501, EOS_ID]], dtype=np.int64)
    t_out = sess.run(None, {
        "input_ids": t_ids,
        "attention_mask": np.ones_like(t_ids),
        "pixel_values": np.zeros((0, 3, 256, 256), dtype=np.float32),
    })[0]
    print(f"[export] text-only smoke shape: {t_out.shape}", flush=True)
    del sess

    # Also export baseline dynamic int8 (per-tensor, matches pilot c2) — we'll also test selective QUInt8 locally!
    from onnxruntime.quantization import QuantType, quantize_dynamic
    q8_path = work / "c2d_vision_quantized.onnx"
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(q8_path),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm", "Gather"],
        per_channel=False,
    )
    print(f"[export] wrote {q8_path} ({q8_path.stat().st_size/1048576:.1f} MB)", flush=True)


def main() -> None:
    work = Path("/kaggle/working/distill_v2")
    work.mkdir(parents=True, exist_ok=True)
    ds_dir, items, descs, ocrs = load_manifest_and_aux()
    probs_path = stage_teacher_probs(ds_dir, items, work)
    targets_path = stage_targets(ds_dir, items, descs, work)
    stage_train_and_export(ds_dir, items, ocrs, targets_path, probs_path, work)
    print("[done] ALL STAGES COMPLETE", flush=True)


if __name__ == "__main__":
    main()
