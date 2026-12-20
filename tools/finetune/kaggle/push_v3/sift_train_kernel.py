#!/usr/bin/env python3
"""Kaggle training, evaluation, and ONNX export pipeline for OmniDeBERTa-300M (Sift).

Stages (selected via --stage, resumable, outputs under --work):
  1. ocr      : RapidOCR/PaddleOCR on items without known_text (e.g. real, app_screen);
                items with known_text use it verbatim -> ocr.jsonl
  2. describe : ~2B GPU VLM (LFM3-VL-2B or Apache-2.0 fallback) on items without
                seed_description (e.g. real, uncaptioned app_screen); items with
                seed_description use it verbatim -> desc.jsonl
  3. targets  : Frozen original OmniDeBERTa-300M embeddings for descriptions & 16x16 anchor
                images -> targets.npz
  4. train    : Fine-tune c1 / c1r / c2 / c3 (stem + image experts only) with overlap-aware
                contrastive KL + anchor loss, exact batch-64 GradCache, checkpoints
  5. eval     : Val & heldout R@1/R@5 + 10-shot logistic regression probes on heldout
                topics (recipes, space, shopping) vs original -> eval_<cand>.json
  6. export   : Export fp32 ONNX (input_ids, attention_mask, pixel_values -> sentence_embedding)
                + int8 dynamic quantization + validation (>= 0.97 cosine vs torch)
  all         : Runs stages 1..3 once, then stages 4..6 for each candidate in --cands.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

# ---------------------------------------------------------------------------
# Constants (verified against knowledgator/OmniDeBERTa-300M-A115M-Embedder)
# ---------------------------------------------------------------------------

OMNI_MODEL_ID = "knowledgator/OmniDeBERTa-300M-A115M-Embedder"
OMNI_REVISION = "39b33365a73c29eb91ff64159ad3f24025145093"

DEFAULT_VLM_MODEL_ID = "qvac/VisionPsy2-850M"  # Qwen3.5-0.8B fine-tune, native Qwen3_5 class; won the local race (tie on quality, 1.7x faster than Qwen3.5-2B)
FALLBACK_VLM_MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"  # Apache-2.0, native transformers; proven on Kaggle (smoke v6)

BOS_TOKEN_ID = 1      # [CLS]
EOS_TOKEN_ID = 2      # [SEP]
PAD_TOKEN_ID = 0      # [PAD]
BOI_TOKEN_ID = 128001  # [IMG]
EOI_TOKEN_ID = 128002  # [/IMG]
EMBED_TOKEN_ID = 128009  # [EMBED]
IMAGE_TOKEN_ID = 128011  # [IMG_PATCH]

MODALITY_TEXT = 0
MODALITY_IMAGE = 1
MODALITY_AUDIO = 2

EXPERT_ROUTED_TOKEN_IDS = (
    0,
    1,
    2,
    128001,
    128002,
    128003,
    128004,
    128006,
    128007,
    128008,
    128009,
    128010,
)

QUERY_PROMPT = "task: search result | query: "
DOC_PROMPT = "title: none | text: "

DESCRIBE_PROMPT = (
    "Describe in 1 to 3 plain sentences everything visible in this image: "
    "the type of screen or photo, topic, any embedded photo or meme, "
    "app-like context, and language. Stick strictly to what is visible with no speculation."
)

DESCRIBE_HINT_SUFFIX = (
    "\n\nContext hint (may be incomplete or imperfect; it is background only, do not copy it, "
    "describe what you actually see): {hint}"
)
DESCRIBE_MODES = ("vlm_all", "seed_first")

ALLOWED_SPLITS = ("train", "val", "heldout")
ALLOWED_KINDS = ("real", "rendered", "app_screen")
HELDOUT_TOPICS = ("recipe", "space", "shopping")  # must equal tools/finetune/config.py HELDOUT_TAGS

CANDIDATE_SPECS: dict[str, dict[str, Any]] = {
    "c1": {"rows": 16, "cols": 16, "use_ocr": False, "exclude_kinds": []},
    "c1r": {"rows": 16, "cols": 16, "use_ocr": False, "exclude_kinds": ["app_screen"]},
    "c2": {"rows": 16, "cols": 16, "use_ocr": True, "exclude_kinds": []},
    "c2a": {"rows": 16, "cols": 16, "use_ocr": True, "exclude_kinds": [], "lora": True},
    "c3": {"rows": 36, "cols": 16, "use_ocr": True, "exclude_kinds": []},
}

LORA_RANK = 16
LORA_ALPHA = 32.0
# Matches attention q/k/v projections and the attention output dense (DeBERTa-style names), not FFN experts.
LORA_TARGET_RE = re.compile(
    r"(^|\.)attention\.(self\.)?(query|key|value|q|k|v)(_proj)?$"
    r"|(^|\.)attention\.output\.dense$"
)

TEXT_PROBE_STRINGS = [
    QUERY_PROMPT + "cat meme funny screenshot",
    QUERY_PROMPT + "chocolate chip cookie recipe ingredients",
    DOC_PROMPT + "A mobile chat conversation showing a sunset photo.",
    DOC_PROMPT + "Dark mode terminal showing Python stack trace.",
]


# ---------------------------------------------------------------------------
# Manifest & dataset discovery
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ManifestItem:
    id: str
    path: str
    split: str
    kind: str
    source: str
    source_url: str
    license: str
    tags: tuple[str, ...]
    known_text: str | None
    seed_description: str | None
    width: int | None
    height: int | None
    proprietary_content: bool = False

    def resolve_image_path(self, dataset_dir: Path) -> Path:
        p = Path(self.path)
        if p.is_absolute():
            return p
        return dataset_dir / p


def resolve_dataset_dir(
    data_arg: str | Path | None = None,
    kaggle_input_root: Path = Path("/kaggle/input"),
    local_fallback_root: Path = Path("tools/finetune/data"),
) -> tuple[Path, Path]:
    """Locate dataset directory and manifest.jsonl.

    Priority:
      1. Explicit --data path (directory containing manifest.jsonl, or manifest.jsonl itself)
      2. SIFT_DATA_DIR environment variable (if --data is None or 'auto')
      3. /kaggle/input/*/manifest.jsonl or /kaggle/input/*/*/manifest.jsonl
      4. Local fallback tools/finetune/data/*/manifest.jsonl or tools/finetune/data/manifest.jsonl
    """
    if data_arg is not None and str(data_arg).strip() and str(data_arg).strip().lower() != "auto":
        p = Path(data_arg)
        if p.is_file():
            return p.parent, p
        manifest = p / "manifest.jsonl"
        if manifest.is_file():
            return p, manifest
        raise FileNotFoundError(f"Could not find manifest.jsonl at explicit --data path: {p}")

    env_dir = os.environ.get("SIFT_DATA_DIR", "").strip()
    if env_dir:
        return resolve_dataset_dir(env_dir, kaggle_input_root, local_fallback_root)

    candidates: list[Path] = []
    if kaggle_input_root.is_dir():
        # Newer Kaggle mounts datasets at /kaggle/input/datasets/<owner>/<slug>/, so search 4 levels deep.
        for pattern in ("manifest.jsonl", "*/manifest.jsonl", "*/*/manifest.jsonl", "*/*/*/manifest.jsonl", "*/*/*/*/manifest.jsonl"):
            candidates.extend(sorted(kaggle_input_root.glob(pattern)))
    if not candidates and local_fallback_root.is_dir():
        for pattern in ("manifest.jsonl", "*/manifest.jsonl"):
            candidates.extend(sorted(local_fallback_root.glob(pattern)))

    unique_candidates = list(dict.fromkeys(c.resolve() for c in candidates if c.is_file()))
    if len(unique_candidates) == 1:
        m = unique_candidates[0]
        return m.parent, m
    if len(unique_candidates) > 1:
        listed = ", ".join(str(c) for c in unique_candidates)
        raise RuntimeError(
            f"Multiple manifest.jsonl files found ({listed}); pass --data explicitly to select one."
        )
    if kaggle_input_root.is_dir():
        shown = 0
        for dirpath, dirnames, filenames in os.walk(kaggle_input_root):
            depth = Path(dirpath).relative_to(kaggle_input_root).parts
            if len(depth) > 4:
                dirnames[:] = []
                continue
            print(f"[data] {dirpath}: {sorted(dirnames)[:5]} {sorted(filenames)[:5]}", flush=True)
            shown += 1
            if shown > 40:
                break
    raise FileNotFoundError(
        f"No manifest.jsonl found under {kaggle_input_root} or {local_fallback_root}; pass --data."
    )


def load_manifest(manifest_path: Path) -> list[ManifestItem]:
    """Load and validate manifest.jsonl, enforcing unique IDs and valid splits."""
    items: list[ManifestItem] = []
    seen_ids: set[str] = set()
    with Path(manifest_path).open("r", encoding="utf-8") as f:
        for line_num, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            row = json.loads(line)
            item_id = str(row["id"])
            if item_id in seen_ids:
                raise ValueError(f"Duplicate item id {item_id!r} at line {line_num} of {manifest_path}")
            seen_ids.add(item_id)

            split = str(row["split"])
            if split not in ALLOWED_SPLITS:
                raise ValueError(
                    f"Invalid split {split!r} for id {item_id!r} at line {line_num}; "
                    f"expected one of {ALLOWED_SPLITS}"
                )
            kind = str(row["kind"])
            if kind not in ALLOWED_KINDS:
                raise ValueError(
                    f"Invalid kind {kind!r} for id {item_id!r} at line {line_num}; "
                    f"expected one of {ALLOWED_KINDS}"
                )

            tags = tuple(str(t) for t in (row.get("tags") or []))
            items.append(
                ManifestItem(
                    id=item_id,
                    path=str(row["path"]),
                    split=split,
                    kind=kind,
                    source=str(row.get("source") or ""),
                    source_url=str(row.get("source_url") or ""),
                    license=str(row.get("license") or ""),
                    tags=tags,
                    known_text=row.get("known_text"),
                    seed_description=row.get("seed_description"),
                    width=row.get("width"),
                    height=row.get("height"),
                    proprietary_content=bool(row.get("proprietary_content") or False),
                )
            )
    return items


def partition_splits(
    items: Sequence[ManifestItem],
    forbid_heldout_topics_in_train: bool = True,
) -> dict[str, list[ManifestItem]]:
    """Partition manifest items into train, val, and heldout lists with strict checks."""
    splits: dict[str, list[ManifestItem]] = {s: [] for s in ALLOWED_SPLITS}
    for item in items:
        if item.split == "train" and forbid_heldout_topics_in_train:
            overlap = set(item.tags) & set(HELDOUT_TOPICS)
            if overlap:
                raise ValueError(
                    f"Split leakage: train item {item.id!r} carries heldout topic(s) {sorted(overlap)}"
                )
        splits[item.split].append(item)

    # Disjointness sanity check by ID
    seen: set[str] = set()
    for split_name in ALLOWED_SPLITS:
        for item in splits[split_name]:
            if item.id in seen:
                raise ValueError(f"Item {item.id!r} appears in multiple splits")
            seen.add(item.id)
    return splits


def filter_train_items_for_candidate(
    train_items: Sequence[ManifestItem],
    cand: str,
) -> list[ManifestItem]:
    """Filter train-split items according to the candidate's exclude_kinds policy."""
    if cand not in CANDIDATE_SPECS:
        raise ValueError(f"Unknown --cand {cand!r}; expected one of {list(CANDIDATE_SPECS)}")
    excluded = set(CANDIDATE_SPECS[cand].get("exclude_kinds") or ())
    if not excluded:
        return list(train_items)
    return [it for it in train_items if it.kind not in excluded]


def select_smoke_items(
    items: Sequence[ManifestItem],
    seed: int = 42,
    n_train: int = 32,
    n_val: int = 16,
    n_heldout: int = 16,
) -> list[ManifestItem]:
    """Deterministically sample up to 32 train + 16 val + 16 heldout items for --smoke."""
    rng = random.Random(seed)
    by_split = {s: [it for it in items if it.split == s] for s in ALLOWED_SPLITS}

    def sample_balanced_kinds(pool: list[ManifestItem], k: int) -> list[ManifestItem]:
        if len(pool) <= k:
            return list(pool)
        buckets: dict[str, list[ManifestItem]] = {
            kind: [it for it in pool if it.kind == kind] for kind in ALLOWED_KINDS
        }
        for b in buckets.values():
            rng.shuffle(b)
        picked: list[ManifestItem] = []
        while len(picked) < k:
            added = False
            for kind in ALLOWED_KINDS:
                if buckets[kind]:
                    picked.append(buckets[kind].pop(0))
                    added = True
                    if len(picked) >= k:
                        break
            if not added:
                break
        return picked

    def sample_heldout(pool: list[ManifestItem], k: int) -> list[ManifestItem]:
        if len(pool) <= k:
            return list(pool)
        # Round-robin over heldout topics while balancing kinds across selections
        buckets: dict[str, list[ManifestItem]] = {t: [] for t in HELDOUT_TOPICS}
        other: list[ManifestItem] = []
        shuffled = list(pool)
        rng.shuffle(shuffled)
        for it in shuffled:
            matched = False
            for t in HELDOUT_TOPICS:
                if t in it.tags:
                    buckets[t].append(it)
                    matched = True
                    break
            if not matched:
                other.append(it)
        picked: list[ManifestItem] = []
        seen: set[str] = set()
        kind_counts: dict[str, int] = {kind: 0 for kind in ALLOWED_KINDS}
        while len(picked) < k:
            added = False
            for t in HELDOUT_TOPICS:
                while buckets[t]:
                    best_idx = min(
                        range(len(buckets[t])),
                        key=lambda idx: kind_counts.get(buckets[t][idx].kind, 0),
                    )
                    cand = buckets[t].pop(best_idx)
                    if cand.id not in seen:
                        picked.append(cand)
                        seen.add(cand.id)
                        kind_counts[cand.kind] = kind_counts.get(cand.kind, 0) + 1
                        added = True
                        break
                if len(picked) >= k:
                    break
            if not added:
                break
        if len(picked) < k:
            remaining = [it for it in shuffled if it.id not in seen]
            while remaining and len(picked) < k:
                best_idx = min(
                    range(len(remaining)),
                    key=lambda idx: kind_counts.get(remaining[idx].kind, 0),
                )
                cand = remaining.pop(best_idx)
                picked.append(cand)
                seen.add(cand.id)
                kind_counts[cand.kind] = kind_counts.get(cand.kind, 0) + 1
        return picked

    selected = (
        sample_balanced_kinds(by_split["train"], n_train)
        + sample_balanced_kinds(by_split["val"], n_val)
        + sample_heldout(by_split["heldout"], n_heldout)
    )
    # Preserve original manifest ordering
    selected_ids = {it.id for it in selected}
    return [it for it in items if it.id in selected_ids]


# ---------------------------------------------------------------------------
# JSONL helpers (resumable stage outputs)
# ---------------------------------------------------------------------------


def load_jsonl_map(path: Path, key_field: str = "id") -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return records
    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if key_field in obj:
                records[str(obj[key_field])] = obj
    return records


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Grid override & image/sequence preprocessing
# (Copied & adapted for training/ONNX from embed_grid.py; no scratch import)
# ---------------------------------------------------------------------------


def interpolate_1d_table(table: torch.Tensor, target_len: int) -> torch.Tensor:
    """Linearly interpolate a (N, D) embedding table to (target_len, D) with align_corners=True."""
    if table.shape[0] == target_len:
        return table
    interp = F.interpolate(
        table.T.unsqueeze(0).float(),
        size=target_len,
        mode="linear",
        align_corners=True,
    )[0].T
    return interp.to(table.dtype)


def compute_positions_2d(
    modality_ids: torch.Tensor,
    rows: int,
    cols: int,
    relative_2d_stride: int = 32,
    image_modality_id: int = MODALITY_IMAGE,
) -> torch.Tensor:
    """Generalised 2-D patch positions for an arbitrary (rows x cols) grid.

    Reproduces OmniDebertaModel.get_positions_2d identically when rows=cols=16.
    Requires cols <= relative_2d_stride.
    """
    if cols > relative_2d_stride:
        raise ValueError(f"cols ({cols}) must be <= relative_2d_stride ({relative_2d_stride})")
    extra = relative_2d_stride - cols
    is_patch = (modality_ids == image_modality_id).long()
    index = is_patch.cumsum(1) - is_patch
    finished = index // (rows * cols)
    row = torch.where(is_patch.bool(), (index % (rows * cols)) // cols, torch.zeros_like(index))
    shift = extra * ((rows - 1) * finished + row)
    return torch.arange(modality_ids.shape[1], device=modality_ids.device)[None] + shift


def apply_grid_override(model: nn.Module, rows: int, cols: int) -> None:
    """Override image stem and get_positions_2d on a loaded OmniDebertaModel.

    Resizes row_embeddings / column_embeddings via linear interpolation so they
    remain proper nn.Embedding parameters (trainable in c3 and cleanly ONNX-exported).
    """
    if cols > model.config.relative_2d_stride:
        raise ValueError(
            f"Grid cols ({cols}) exceeds config.relative_2d_stride ({model.config.relative_2d_stride})"
        )
    stem = model.embeddings.image_stem
    if stem is None:
        raise ValueError("Model has no image_stem")

    if stem.row_embeddings.num_embeddings != rows:
        old_w = stem.row_embeddings.weight.data
        new_w = interpolate_1d_table(old_w, rows)
        new_emb = nn.Embedding(rows, old_w.shape[1], device=old_w.device, dtype=old_w.dtype)
        new_emb.weight.data.copy_(new_w)
        stem.row_embeddings = new_emb

    if stem.column_embeddings.num_embeddings != cols:
        old_w = stem.column_embeddings.weight.data
        new_w = interpolate_1d_table(old_w, cols)
        new_emb = nn.Embedding(cols, old_w.shape[1], device=old_w.device, dtype=old_w.dtype)
        new_emb.weight.data.copy_(new_w)
        stem.column_embeddings = new_emb

    stem._rows = rows
    stem._cols = cols

    def stem_forward(self_stem: nn.Module, pixel_values: torch.Tensor) -> torch.Tensor:
        images, channels = pixel_values.shape[:2]
        r, c, p = self_stem._rows, self_stem._cols, self_stem.patch_size
        x = pixel_values.to(self_stem.patch_proj.weight.dtype)
        x = x.reshape(images, channels, r, p, c, p).permute(0, 2, 4, 3, 5, 1)
        x = self_stem.patch_proj(x.reshape(images, r * c, p * p * channels))
        row_idx = torch.arange(r, device=x.device)
        col_idx = torch.arange(c, device=x.device)
        pos = self_stem.row_embeddings(row_idx)[:, None, :] + self_stem.column_embeddings(col_idx)[None, :, :]
        return self_stem.layer_norm(x + pos.reshape(1, r * c, -1).to(x.dtype))

    def positions_2d(self_model: nn.Module, modality_ids: torch.Tensor) -> torch.Tensor:
        return compute_positions_2d(
            modality_ids,
            rows=stem._rows,
            cols=stem._cols,
            relative_2d_stride=self_model.config.relative_2d_stride,
            image_modality_id=MODALITY_IMAGE,
        )

    stem.forward = types.MethodType(stem_forward, stem)
    model.get_positions_2d = types.MethodType(positions_2d, model)


def preprocess_pil_image(img: Image.Image, rows: int, cols: int, patch_size: int = 16) -> torch.Tensor:
    """Resize RGB image to (cols*16, rows*16) with LANCZOS and normalize to [-1, 1] CHW."""
    rgb = img.convert("RGB")
    target_w, target_h = cols * patch_size, rows * patch_size
    if rgb.size != (target_w, target_h):
        rgb = rgb.resize((target_w, target_h), Image.LANCZOS)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())


def build_image_text_token_ids(
    ocr_token_ids: Sequence[int] | None,
    num_patches: int,
    max_ocr_tokens: int = 256,
) -> list[int]:
    """Build OmniDeBERTa single-image (+ optional OCR text) token sequence.

    Layout matches OmniDebertaProcessor:
      [CLS(1), EMBED(128009), BOI(128001)] + num_patches * [IMAGE_PATCH(128011)]
      + [EOI(128002)] + ocr_tokens[:max_ocr_tokens] + [SEP(2)]
    """
    prefix = [BOS_TOKEN_ID, EMBED_TOKEN_ID, BOI_TOKEN_ID]
    patches = [IMAGE_TOKEN_ID] * num_patches
    tail = list(ocr_token_ids[:max_ocr_tokens]) if ocr_token_ids else []
    return prefix + patches + [EOI_TOKEN_ID] + tail + [EOS_TOKEN_ID]


def collate_multimodal_batch(
    pixel_tensors: Sequence[torch.Tensor],
    token_id_seqs: Sequence[Sequence[int]],
    pad_token_id: int = PAD_TOKEN_ID,
) -> dict[str, torch.Tensor]:
    """Pad variable-length token sequences on the right and stack pixel tensors."""
    batch_size = len(token_id_seqs)
    if batch_size == 0:
        raise ValueError("Cannot collate an empty batch")
    max_len = max(len(seq) for seq in token_id_seqs)
    input_ids = torch.full((batch_size, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
    for i, seq in enumerate(token_id_seqs):
        n = len(seq)
        input_ids[i, :n] = torch.as_tensor(seq, dtype=torch.long)
        attention_mask[i, :n] = 1
    pixel_values = torch.stack(list(pixel_tensors), dim=0)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "pixel_values": pixel_values,
    }


def tokenize_ocr_texts(
    tokenizer: Any,
    texts: Sequence[str],
    max_ocr_tokens: int = 256,
) -> list[list[int]]:
    """Tokenize OCR strings without BOS/EOS, truncated to max_ocr_tokens."""
    cleaned = [" ".join((t or "").split()) for t in texts]
    out: list[list[int]] = []
    # Tokenize non-empty strings in one batch for speed
    non_empty_idx = [i for i, s in enumerate(cleaned) if s]
    tok_map: dict[int, list[int]] = {}
    if non_empty_idx:
        encoded = tokenizer(
            [cleaned[i] for i in non_empty_idx],
            add_special_tokens=False,
            truncation=True,
            max_length=max_ocr_tokens,
        )
        for idx, ids in zip(non_empty_idx, encoded["input_ids"]):
            tok_map[idx] = list(ids)
    for i in range(len(cleaned)):
        out.append(tok_map.get(i, []))
    return out


# ---------------------------------------------------------------------------
# Trainable / frozen parameter splitting
# ---------------------------------------------------------------------------


def is_trainable_param_name(name: str) -> bool:
    """Only image_stem and layer image FFN experts are trainable."""
    return (
        name.startswith("embeddings.image_stem.")
        or name.startswith("model.embeddings.image_stem.")
        or ".image_intermediate." in name
        or ".image_output." in name
        or name.endswith(".lora_A")
        or name.endswith(".lora_B")
    )


def configure_trainable_parameters(
    model: nn.Module, return_lora: bool = False
) -> tuple[list[nn.Parameter], ...]:
    """Freeze everything except image_stem, image FFN experts (and LoRA params if present).

    Returns (stem_params, expert_params), plus lora_params when return_lora=True.
    """
    stem_params: list[nn.Parameter] = []
    expert_params: list[nn.Parameter] = []
    lora_params: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if is_trainable_param_name(name):
            param.requires_grad_(True)
            if name.endswith(".lora_A") or name.endswith(".lora_B"):
                lora_params.append(param)
            elif "image_stem." in name:
                stem_params.append(param)
            else:
                expert_params.append(param)
        else:
            param.requires_grad_(False)
    if not stem_params:
        raise RuntimeError("No image_stem parameters found to unfreeze")
    if not expert_params:
        raise RuntimeError("No image expert parameters found to unfreeze")
    if return_lora:
        return stem_params, expert_params, lora_params
    return stem_params, expert_params


class LoRALinear(nn.Module):
    """Minimal LoRA wrapper: y = base(x) + (alpha/r) * x A^T B^T. Base weights stay frozen."""

    def __init__(self, base: nn.Linear, rank: int = LORA_RANK, alpha: float = LORA_ALPHA) -> None:
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"LoRALinear needs nn.Linear, got {type(base).__name__}")
        self.base = base
        self.rank = int(rank)
        self.scaling = float(alpha) / float(rank)
        w = base.weight
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, dtype=w.dtype, device=w.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, dtype=w.dtype, device=w.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        a = self.lora_A.to(x.dtype)
        b = self.lora_B.to(x.dtype)
        return out + (x @ a.T @ b.T) * self.scaling

    @torch.no_grad()
    def merged_linear(self) -> nn.Linear:
        delta = (self.lora_B.float() @ self.lora_A.float()) * self.scaling
        self.base.weight.data.add_(delta.to(self.base.weight.dtype))
        return self.base


def apply_lora(
    model: nn.Module,
    rank: int = LORA_RANK,
    alpha: float = LORA_ALPHA,
    pattern: "re.Pattern[str]" = LORA_TARGET_RE,
) -> list[str]:
    """Wrap attention q/k/v/output Linear layers with LoRA in place; returns wrapped module names."""
    targets = [
        name for name, mod in model.named_modules()
        if isinstance(mod, nn.Linear) and pattern.search(name)
    ]
    if not targets:
        raise RuntimeError("apply_lora: no attention q/k/v/output Linear modules matched LORA_TARGET_RE")
    for name in targets:
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child, LoRALinear(getattr(parent, child), rank=rank, alpha=alpha))
    return targets


def merge_lora(model: nn.Module) -> int:
    """Fold every LoRALinear into its base Linear and put the plain Linear back. Returns count merged."""
    to_merge = [(n, m) for n, m in model.named_modules() if isinstance(m, LoRALinear)]
    for name, mod in to_merge:
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child, mod.merged_linear())
    return len(to_merge)


def effective_positives_per_row(target_row: torch.Tensor) -> torch.Tensor:
    """exp(entropy) of each row of a row-stochastic matrix: the effective number of positives."""
    p = target_row.clamp_min(1e-12)
    return torch.exp(-(target_row * p.log()).sum(dim=1))


def extract_trainable_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: param.detach().cpu().clone()
        for name, param in model.named_parameters()
        if is_trainable_param_name(name)
    }


def load_trainable_state_dict(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    model_params = dict(model.named_parameters())
    missing = [k for k in model_params if is_trainable_param_name(k) and k not in state]
    if missing:
        raise KeyError(f"Missing trainable parameters in checkpoint: {missing[:5]}")
    with torch.no_grad():
        for k, tensor in state.items():
            if k not in model_params:
                raise KeyError(f"Unexpected parameter in checkpoint: {k}")
            model_params[k].data.copy_(tensor.to(device=model_params[k].device, dtype=model_params[k].dtype))


# ---------------------------------------------------------------------------
# Overlap-aware contrastive + anchor loss & exact GradCache
# ---------------------------------------------------------------------------


def compute_overlap_contrastive_anchor_loss(
    img_embs: torch.Tensor,
    desc_embs: torch.Tensor,
    anchor_embs: torch.Tensor,
    logit_scale: torch.Tensor,
    target_tau: float = 0.05,
    anchor_weight: float = 0.25,
    max_inv_tau: float = 100.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute overlap-aware bidirectional KL contrastive loss + anchor cosine loss.

    - logits s_ij = cos(img_i, desc_j) / tau, where 1/tau = exp(logit_scale) clamped to [1, max_inv_tau]
    - soft targets P = softmax(cos(desc_i, desc_j) / target_tau) row-wise
    - contrastive = 0.5 * (KL(P_row || softmax(s, dim=1)) + KL(P_col || softmax(s^T, dim=1)))
    - anchor = mean(1 - cos(img_i, anchor_i))
    - total = contrastive + anchor_weight * anchor
    """
    img_n = F.normalize(img_embs.float(), dim=-1)
    desc_n = F.normalize(desc_embs.float(), dim=-1)
    anchor_n = F.normalize(anchor_embs.float(), dim=-1)

    inv_tau = logit_scale.float().clamp(min=0.0, max=math.log(max_inv_tau)).exp()
    logits = (img_n @ desc_n.T) * inv_tau

    with torch.no_grad():
        desc_sim = desc_n @ desc_n.T
        target_row = F.softmax(desc_sim / target_tau, dim=1)
        target_col = F.softmax(desc_sim.T / target_tau, dim=1)

    loss_i2t = F.kl_div(F.log_softmax(logits, dim=1), target_row, reduction="batchmean")
    loss_t2i = F.kl_div(F.log_softmax(logits.T, dim=1), target_col, reduction="batchmean")
    contrastive = 0.5 * (loss_i2t + loss_t2i)

    anchor_cos = (img_n * anchor_n).sum(dim=-1)
    anchor_loss = (1.0 - anchor_cos).mean()
    total = contrastive + anchor_weight * anchor_loss

    stats = {
        "eff_positives": float(effective_positives_per_row(target_row).mean().item()),
        "anchor_cos": float(anchor_cos.detach().mean().item()),
        "diag_mass": float(torch.diagonal(target_row).mean().item()),
        "loss": float(total.detach().item()),
        "contrastive": float(contrastive.detach().item()),
        "anchor": float(anchor_loss.detach().item()),
        "tau": float(1.0 / inv_tau.detach().item()),
    }
    return total, stats


def gradcache_step(
    forward_fn: Callable[[int, int], torch.Tensor],
    batch_size: int,
    micro_batch_size: int,
    desc_embs: torch.Tensor,
    anchor_embs: torch.Tensor,
    logit_scale: nn.Parameter,
    target_tau: float,
    anchor_weight: float,
    scaler: Any = None,
) -> dict[str, float]:
    """Run an exact full-batch contrastive step bounded by micro_batch_size memory.

    When micro_batch_size >= batch_size, runs a single forward/backward pass.
    Otherwise uses two-pass GradCache:
      Pass 1 (no_grad): collect all batch image embeddings
      Loss pass: compute full (batch_size x batch_size) loss & scaled grad wrt img_leaf + logit_scale
      Pass 2: replay each micro-batch with grad and backprop dot(img_mb, grad_leaf[s])
    """
    if micro_batch_size <= 0 or micro_batch_size >= batch_size:
        img_embs = forward_fn(0, batch_size)
        loss, stats = compute_overlap_contrastive_anchor_loss(
            img_embs,
            desc_embs,
            anchor_embs,
            logit_scale,
            target_tau=target_tau,
            anchor_weight=anchor_weight,
        )
        scaled_loss = scaler.scale(loss) if scaler is not None else loss
        scaled_loss.backward()
        return stats

    chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, batch_size, micro_batch_size):
            end = min(batch_size, start + micro_batch_size)
            chunks.append(forward_fn(start, end).detach().float())
    img_leaf = torch.cat(chunks, dim=0).requires_grad_(True)

    loss, stats = compute_overlap_contrastive_anchor_loss(
        img_leaf,
        desc_embs,
        anchor_embs,
        logit_scale,
        target_tau=target_tau,
        anchor_weight=anchor_weight,
    )
    scaled_loss = scaler.scale(loss) if scaler is not None else loss
    scaled_loss.backward()

    if img_leaf.grad is None:
        raise RuntimeError("GradCache failed to compute gradients for img_leaf")
    cached_grad = img_leaf.grad.detach()

    for start in range(0, batch_size, micro_batch_size):
        end = min(batch_size, start + micro_batch_size)
        img_mb = forward_fn(start, end).float()
        # cached_grad is already scaled by scaler if scaler was provided
        surrogate = (img_mb * cached_grad[start:end].to(img_mb.device)).sum()
        surrogate.backward()

    return stats


# ---------------------------------------------------------------------------
# Evaluation metrics & 10-shot logistic regression probe
# ---------------------------------------------------------------------------


def compute_retrieval_recall(
    query_embs: np.ndarray,
    target_embs: np.ndarray,
    ks: Sequence[int] = (1, 5),
) -> dict[str, float]:
    """Compute Recall@K for 1-to-1 matched rows (query i matches target i)."""
    if len(query_embs) == 0:
        return {f"R@{k}": 0.0 for k in ks}
    q = np.asarray(query_embs, dtype=np.float32)
    t = np.asarray(target_embs, dtype=np.float32)
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    t = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    sim = q @ t.T
    n = sim.shape[0]
    order = np.argsort(-sim, axis=1, kind="stable")
    gt = np.arange(n)[:, None]
    out: dict[str, float] = {}
    for k in ks:
        k_eff = min(int(k), n)
        hits = np.any(order[:, :k_eff] == gt, axis=1)
        out[f"R@{k}"] = float(np.mean(hits))
    return out


def train_logreg(
    X: np.ndarray,
    y: np.ndarray,
    lam: float = 1.0,
    max_iter: int = 50,
    tol: float = 1e-6,
) -> np.ndarray:
    """L2-regularized logistic regression with class-balanced sample weights (pure NumPy)."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, d = X.shape
    if n == 0:
        return np.zeros(d + 1, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        theta = np.zeros(d + 1, dtype=np.float64)
        theta[-1] = 10.0 if n_pos > 0 else -10.0
        return theta

    w_samples = np.where(y == 1, n / (2.0 * n_pos), n / (2.0 * n_neg))
    X_tilde = np.column_stack([X, np.ones(n, dtype=np.float64)])
    theta = np.zeros(d + 1, dtype=np.float64)
    reg_diag = np.ones(d + 1, dtype=np.float64)
    reg_diag[-1] = 0.0

    def bce_loss(th: np.ndarray) -> float:
        z = np.clip(X_tilde @ th, -30.0, 30.0)
        bce = w_samples * (np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z))))
        return float(np.sum(bce) + 0.5 * lam * np.sum(th[:-1] ** 2))

    for _ in range(max_iter):
        curr_loss = bce_loss(theta)
        logits = np.clip(X_tilde @ theta, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        grad = X_tilde.T @ (w_samples * (p - y)) + lam * (reg_diag * theta)
        w_diag = w_samples * p * (1.0 - p)
        H = (X_tilde.T * w_diag) @ X_tilde + lam * np.diag(reg_diag)
        H[-1, -1] += 1e-6
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = 0.05 * grad
        alpha = 1.0
        for _ in range(5):
            if bce_loss(theta - alpha * step) <= curr_loss:
                break
            alpha *= 0.5
        delta = alpha * step
        theta = theta - delta
        if float(np.max(np.abs(delta))) < tol:
            break
    return theta


def predict_logreg(X: np.ndarray, theta: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    X_tilde = np.column_stack([X, np.ones(len(X), dtype=np.float64)])
    logits = np.clip(X_tilde @ theta, -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)


def binary_f1(pred: np.ndarray, truth: np.ndarray) -> float:
    pred_b = np.asarray(pred, dtype=bool)
    truth_b = np.asarray(truth, dtype=bool)
    tp = int(np.sum(pred_b & truth_b))
    fp = int(np.sum(pred_b & ~truth_b))
    fn = int(np.sum(~pred_b & truth_b))
    return (2.0 * tp) / (2 * tp + fp + fn) if tp > 0 else 0.0


def run_fewshot_heldout_probes(
    items: Sequence[ManifestItem],
    orig_embs: np.ndarray,
    tuned_embs: np.ndarray,
    topics: Sequence[str] = HELDOUT_TOPICS,
    shots: int = 10,
    max_neg_shots: int = 50,
    repeats: int = 20,
    base_seed: int = 1000,
) -> dict[str, Any]:
    """Run paired K-shot logistic regression probes per heldout topic for original vs tuned."""
    per_topic: dict[str, Any] = {}

    active_topics: list[str] = []
    for topic in topics:
        pos_idx = [i for i, it in enumerate(items) if topic in it.tags]
        neg_idx = [i for i, it in enumerate(items) if topic not in it.tags]
        if len(pos_idx) < 2 or len(neg_idx) < 2:
            per_topic[topic] = {
                "skipped": True,
                "reason": f"insufficient samples (pos={len(pos_idx)}, neg={len(neg_idx)})",
            }
            continue
        k_eff = min(shots, max(1, len(pos_idx) // 2))
        n_neg_eff = min(max_neg_shots, max(k_eff, len(neg_idx) // 2), len(neg_idx) - 1)
        orig_scores: list[float] = []
        tuned_scores: list[float] = []
        for r in range(repeats):
            rng = random.Random(base_seed + r)
            tr_pos = rng.sample(pos_idx, k_eff)
            tr_neg = rng.sample(neg_idx, n_neg_eff)
            tr_set = set(tr_pos) | set(tr_neg)
            te_idx = [i for i in range(len(items)) if i not in tr_set]
            tr_idx = tr_pos + tr_neg
            y_tr = np.array([1.0] * len(tr_pos) + [0.0] * len(tr_neg), dtype=np.float64)
            y_te = np.array([1 if topic in items[i].tags else 0 for i in te_idx], dtype=bool)

            th_orig = train_logreg(orig_embs[tr_idx], y_tr, lam=1.0)
            p_orig = predict_logreg(orig_embs[te_idx], th_orig)
            orig_scores.append(binary_f1(p_orig >= 0.5, y_te))

            th_tuned = train_logreg(tuned_embs[tr_idx], y_tr, lam=1.0)
            p_tuned = predict_logreg(tuned_embs[te_idx], th_tuned)
            tuned_scores.append(binary_f1(p_tuned >= 0.5, y_te))

        active_topics.append(topic)
        per_topic[topic] = {
            "skipped": False,
            "k_shots": k_eff,
            "n_pos": len(pos_idx),
            "n_neg": len(neg_idx),
            "original_f1_mean": float(np.mean(orig_scores)),
            "original_f1_std": float(np.std(orig_scores)),
            "tuned_f1_mean": float(np.mean(tuned_scores)),
            "tuned_f1_std": float(np.std(tuned_scores)),
            "delta_f1": float(np.mean(tuned_scores) - np.mean(orig_scores)),
        }

    if active_topics:
        orig_macro = float(np.mean([per_topic[t]["original_f1_mean"] for t in active_topics]))
        tuned_macro = float(np.mean([per_topic[t]["tuned_f1_mean"] for t in active_topics]))
    else:
        orig_macro = 0.0
        tuned_macro = 0.0
    return {
        "shots_requested": shots,
        "repeats": repeats,
        "per_topic": per_topic,
        "macro_original_f1": orig_macro,
        "macro_tuned_f1": tuned_macro,
        "macro_delta_f1": tuned_macro - orig_macro,
    }


# ---------------------------------------------------------------------------
# ONNX-exportable Vision+Text wrapper (no .tolist() / masked_scatter)
# ---------------------------------------------------------------------------


class OmniDebertaVisionOnnxWrapper(nn.Module):
    """ONNX-friendly wrapper around a configured OmniDebertaModel (text + image only).

    Replaces static bincount().tolist() expert routing and masked_scatter with
    dynamic Scatter/NonZero/Gather ops padded by a single dummy row so:
      - variable sequence length (including 0 OCR text tokens) exports without
        hardcoded split sizes or empty-tensor DynamicQuantizeLinear crashes
      - variable batch size works cleanly
      - output matches PyTorch OmniDebertaModel.pooler_output
    """

    def __init__(self, model: nn.Module, rows: int, cols: int):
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
        input_ids: torch.LongTensor,
        attention_mask: torch.LongTensor,
        pixel_values: torch.FloatTensor,
    ) -> torch.FloatTensor:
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

        # Additive bidirectional attention mask compatible with eager attention
        attn_bias = (1.0 - attention_mask[:, None, None, :].to(hidden_states.dtype)) * torch.finfo(
            hidden_states.dtype
        ).min

        # Relative 1D & 2D position indices (matches OmniDebertaEncoder.forward)
        rel_embeddings = encoder.get_rel_embedding()
        sequential = grid = None
        if rel_embeddings is not None:
            order = torch.arange(hidden_states.shape[1], device=hidden_states.device)[None]
            positions_2d = compute_positions_2d(
                modality_ids,
                rows=self.rows,
                cols=self.cols,
                relative_2d_stride=self.relative_2d_stride,
                image_modality_id=MODALITY_IMAGE,
            )
            # Reuse model module's build_relative_position helper dynamically from encoder's module
            mod_ns = sys.modules[encoder.__class__.__module__]
            build_rel = mod_ns.build_relative_position
            sequential = encoder.position_index(
                build_rel(order, encoder.position_buckets, encoder.max_relative_positions)
            )
            if self.model.config.relative_2d_layers:
                grid = encoder.position_index(
                    build_rel(positions_2d, encoder.position_buckets, encoder.max_relative_positions)
                )

        # Expert routing (0 = text, 1 = image) without static counts.tolist()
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


# ---------------------------------------------------------------------------
# Model & runtime helpers (only invoked in pipeline stages, never in unit tests)
# ---------------------------------------------------------------------------


def select_device(device_arg: str = "auto") -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_omni_model_and_processor(
    dtype: torch.dtype = torch.float32,
    device: torch.device | None = None,
    attn_implementation: str | None = None,
) -> tuple[Any, Any]:
    from transformers import AutoModel, AutoProcessor

    processor = AutoProcessor.from_pretrained(
        OMNI_MODEL_ID,
        revision=OMNI_REVISION,
        trust_remote_code=True,
    )
    kwargs: dict[str, Any] = {
        "revision": OMNI_REVISION,
        "trust_remote_code": True,
        "dtype": dtype,
    }
    if attn_implementation is not None:
        kwargs["attn_implementation"] = attn_implementation
    try:
        model = AutoModel.from_pretrained(OMNI_MODEL_ID, **kwargs)
    except TypeError:
        kwargs.pop("dtype", None)
        kwargs["torch_dtype"] = dtype
        model = AutoModel.from_pretrained(OMNI_MODEL_ID, **kwargs)
    if device is not None:
        model = model.to(device)
    return model, processor


def get_active_items(
    manifest_path: Path,
    smoke: bool,
    seed: int,
    work_dir: Path,
) -> list[ManifestItem]:
    items = load_manifest(manifest_path)
    partition_splits(items)
    if smoke:
        smoke_items = select_smoke_items(items, seed=seed)
        atomic_write_json(
            work_dir / "smoke_ids.json",
            {
                "seed": seed,
                "counts": {
                    s: sum(1 for it in smoke_items if it.split == s) for s in ALLOWED_SPLITS
                },
                "kind_counts": {
                    k: sum(1 for it in smoke_items if it.kind == k) for k in ALLOWED_KINDS
                },
                "ids": [it.id for it in smoke_items],
            },
        )
        return smoke_items
    return items


# ---------------------------------------------------------------------------
# Stage 1: OCR
# ---------------------------------------------------------------------------


def _build_ocr_engine(engine_pref: str) -> tuple[str, Callable[[Path], str]]:
    use_gpu = torch.cuda.is_available() and not os.environ.get("SIFT_OCR_CPU")
    order = (
        ["rapidocr", "paddleocr"]
        if engine_pref == "auto"
        else [engine_pref]
    )
    errors: list[str] = []
    for name in order:
        if name == "rapidocr":
            try:
                try:
                    from rapidocr_onnxruntime import RapidOCR
                except ImportError:
                    from rapidocr import RapidOCR
                ocr = None
                if use_gpu:
                    try:
                        ocr = RapidOCR(det_use_cuda=True, cls_use_cuda=True, rec_use_cuda=True)
                    except Exception:
                        ocr = None
                if ocr is None:
                    ocr = RapidOCR()

                def run_rapid(img_path: Path) -> str:
                    res = ocr(str(img_path))
                    # rapidocr_onnxruntime returns (list_or_none, elapse); rapidocr v2+ may return object
                    items = res[0] if isinstance(res, tuple) else getattr(res, "txts", res)
                    if not items:
                        return ""
                    if isinstance(items, (list, tuple)) and items and isinstance(items[0], str):
                        return "\n".join(items)
                    return "\n".join(str(row[1]) for row in items if len(row) >= 2)

                return "rapidocr", run_rapid
            except Exception as exc:
                errors.append(f"rapidocr: {exc}")
        elif name == "paddleocr":
            try:
                from paddleocr import PaddleOCR

                ocr = PaddleOCR(use_angle_cls=True, lang="en", use_gpu=use_gpu, show_log=False)

                def run_paddle(img_path: Path) -> str:
                    res = ocr.ocr(str(img_path), cls=True)
                    if not res:
                        return ""
                    lines: list[str] = []
                    for page in res:
                        if not page:
                            continue
                        for line in page:
                            if len(line) >= 2 and isinstance(line[1], (list, tuple)):
                                lines.append(str(line[1][0]))
                    return "\n".join(lines)

                return "paddleocr", run_paddle
            except Exception as exc:
                errors.append(f"paddleocr: {exc}")

    raise ImportError(
        "No OCR backend available (install rapidocr-onnxruntime or paddleocr). Errors: "
        + "; ".join(errors)
    )


_OCR_FN: Callable[[Path], str] | None = None


def _ocr_worker_init(engine_pref: str) -> None:
    """Initializer for OCR pool workers: one CPU engine per worker process."""
    global _OCR_FN
    os.environ["SIFT_OCR_CPU"] = "1"
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    _name, fn = _build_ocr_engine(engine_pref)
    _OCR_FN = fn


def _ocr_worker_run(img_path: str) -> str:
    try:
        assert _OCR_FN is not None, "OCR worker not initialised"
        return _OCR_FN(Path(img_path))
    except Exception as exc:
        print(f"[ocr] Warning: failed on {img_path}: {exc}", file=sys.stderr, flush=True)
        return ""


def _make_ocr_executor(n_workers: int, engine_pref: str):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    # spawn: the parent may already hold torch/CUDA state, which must not be forked.
    return ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=mp.get_context("spawn"),
        initializer=_ocr_worker_init,
        initargs=(engine_pref,),
    )


def ocr_images_parallel(
    paths: Sequence[Path], n_workers: int, engine_pref: str, chunksize: int = 4
) -> "Any":
    """Yield OCR text for each path, in input order, using a pool of engine-owning workers."""
    if not paths:
        return
    with _make_ocr_executor(n_workers, engine_pref) as ex:
        yield from ex.map(_ocr_worker_run, [str(p) for p in paths], chunksize=chunksize)


def run_ocr_stage(args: argparse.Namespace, dataset_dir: Path, items: Sequence[ManifestItem], work_dir: Path) -> Path:
    out_path = work_dir / "ocr.jsonl"
    if args.force and out_path.exists():
        out_path.unlink()
    # Dataset v3+ ships real OCR text for every image (rendered included) so training sees noisy OCR
    # like the app's ML Kit text instead of clean known_text. Preload it; only missing ids are OCR'd here.
    shipped = dataset_dir / "ocr.jsonl"
    if shipped.exists() and not out_path.exists():
        out_path.parent.mkdir(parents=True, exist_ok=True)
        wanted = {it.id for it in items}
        n_pre = 0
        with shipped.open(encoding="utf-8") as f_in, out_path.open("w", encoding="utf-8") as f_out:
            for line in f_in:
                if line.strip() and json.loads(line).get("id") in wanted:
                    f_out.write(line if line.endswith("\n") else line + "\n")
                    n_pre += 1
        print(f"[ocr] Preloaded {n_pre} OCR entries shipped with the dataset ({shipped})", flush=True)
    done = load_jsonl_map(out_path)
    todo = [it for it in items if it.id not in done]
    print(f"[ocr] Total items={len(items)}, already saved={len(done)}, todo={len(todo)}", flush=True)
    if not todo:
        return out_path

    ocr_todo = [it for it in todo if it.known_text is None]
    n_workers = max(1, int(getattr(args, "ocr_workers", 1)))
    use_pool = len(ocr_todo) > 1 and n_workers > 1
    ocr_name, ocr_fn = ("none", lambda _: "")
    results: Any = iter(())
    if ocr_todo and use_pool:
        n_workers = min(n_workers, len(ocr_todo))
        ocr_name = "rapidocr" if args.ocr_engine in ("auto", "rapidocr") else args.ocr_engine
        print(f"[ocr] Using backend={ocr_name} with {n_workers} CPU worker processes on {len(ocr_todo)} images", flush=True)
        results = iter(
            ocr_images_parallel([it.resolve_image_path(dataset_dir) for it in ocr_todo], n_workers, args.ocr_engine)
        )
    elif ocr_todo:
        ocr_name, ocr_fn = _build_ocr_engine(args.ocr_engine)
        print(f"[ocr] Using backend={ocr_name} on {len(ocr_todo)} images without known_text", flush=True)
        results = (
            _safe_ocr(ocr_fn, it.resolve_image_path(dataset_dir)) for it in ocr_todo
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    n_ocr = 0
    with out_path.open("a", encoding="utf-8") as f_out:
        for idx, it in enumerate(todo, start=1):
            if it.known_text is not None:
                text, src = it.known_text, "known_text"
            else:
                text, src = next(results), ocr_name
                n_ocr += 1
            rec = {"id": it.id, "ocr_text": text, "source": src}
            f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if idx % 100 == 0 or idx == len(todo):
                f_out.flush()
                dt = time.monotonic() - t0
                print(
                    f"[ocr] {idx}/{len(todo)} done ({dt:.1f}s, {n_ocr / max(dt, 1e-9):.2f} OCR images/s)",
                    flush=True,
                )
    return out_path


def _safe_ocr(ocr_fn: Callable[[Path], str], img_path: Path) -> str:
    try:
        return ocr_fn(img_path)
    except Exception as exc:
        print(f"[ocr] Warning: failed on {img_path}: {exc}", file=sys.stderr)
        return ""


# ---------------------------------------------------------------------------
# Stage 2: Describe (seed_description when present, otherwise VLM)
# ---------------------------------------------------------------------------


VLM_DTYPE_CHOICES = ("auto", "float32", "bfloat16", "float16")
_CHAT_SPECIAL_RE = re.compile(r"<\|[^|>]{1,40}\|>|<\|?(?:im_start|im_end|endoftext|startoftext)\|?>")
_ASSISTANT_MARK_RE = re.compile(r"(?:^|\n)\s*assistant\s*[:\n]\s*", re.IGNORECASE)


def strip_chat_echo(text: str) -> str:
    """Drop chat-template special tokens and echoed 'user ... assistant' prefixes."""
    text = _CHAT_SPECIAL_RE.sub(" ", text)
    marks = list(_ASSISTANT_MARK_RE.finditer(text))
    if marks:
        text = text[marks[-1].end():]
    return re.sub(r"^\s*assistant\s*[:\n]\s*", "", text, flags=re.IGNORECASE)


def clean_vlm_description(raw_text: str) -> str:
    """Strip reasoning tags / chat-template echoes and normalize whitespace."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    cleaned = strip_chat_echo(cleaned)
    return " ".join(cleaned.split())


# --- degeneracy detection ---------------------------------------------------

_SANE_SYMBOLS = frozenset(".,'-:;()!?\"&/%$#+" "=<>[]{}_^|*~@" "\u2018\u2019\u201c\u201d\u2013\u2014\u2026\u00b0\u00d7\u00f7\u00b1\u2192\u00b2\u00b3\u2080")
_REPEAT_CHUNK_RE = re.compile(r"(.{3,}?)\1{4,}", re.DOTALL)


def degenerate_reason(text: str) -> str | None:
    """Return why a single description looks like garbage, or None if it looks sane."""
    t = text.strip()
    if not t:
        return "empty output"
    ok = sum(1 for c in t if c.isascii() and (c.isalpha() or c.isspace()))
    if ok / len(t) < 0.6:
        return f"only {ok / len(t):.0%} ASCII letters/spaces"
    m = _REPEAT_CHUNK_RE.search(t)
    if m and len(m.group(1).strip()) >= 3 and len(m.group(1)) * 5 >= 6:
        return f"chunk {m.group(1)!r} repeated >=5 times in a row"
    if "\ufffd" in t:
        return "replacement character in output"
    # Math/markup symbols and typographic quotes/dashes are normal in descriptions of notes, slides and
    # tables (counting them rejected sane math-page descriptions on Kaggle). Backslashes, backticks and
    # other symbols still count: they are what real gibberish is made of.
    odd = sum(1 for c in t if not (c.isalnum() or c.isspace() or c in _SANE_SYMBOLS))
    if len(t) >= 40 and odd / len(t) > 0.03:
        return f"{odd / len(t):.0%} unusual symbols"
    if len(t) < 15:
        return "too short"
    words = re.findall(r"[A-Za-z]+", t.lower())
    if len(words) >= 12 and len(set(words)) / len(words) < 0.3:
        return "very low word diversity"
    for w in set(words):
        if len(w) >= 6 and t.lower().count(w) >= 5 and len(words) < 40:
            return f"substring {w!r} occurs >=5 times"
    return None


def batch_degenerate_reason(descs: Sequence[str]) -> str | None:
    norm = [" ".join(d.split()).lower() for d in descs]
    if len(norm) > 1 and len(set(norm)) == 1:
        return "all outputs in the batch are identical"
    # Different images must not share a long identical opening (the LFM3 failure mode on Kaggle).
    # Real descriptions may share a stock opening ("This is a photograph taken from ..."), so compare 80 chars.
    long_ones = [d for d in norm if len(d) >= 80]
    if len(long_ones) >= 2:
        heads = [d[:80] for d in long_ones]
        top = max(heads.count(h) for h in set(heads))
        if top >= 2 and top >= len(long_ones) / 2:
            return f"{top}/{len(long_ones)} outputs share the same first 80 characters"
    for d in descs:
        r = degenerate_reason(d)
        if r:
            return f"{r}: {d[:80]!r}"
    return None


# --- dtype / padding / loading ----------------------------------------------


def resolve_vlm_dtype(dtype_arg: str, device: torch.device | str) -> torch.dtype:
    """bf16 only when the GPU truly supports it (no emulation); never silently fp16."""
    if dtype_arg not in VLM_DTYPE_CHOICES:
        raise ValueError(f"--vlm-dtype must be one of {VLM_DTYPE_CHOICES}, got {dtype_arg!r}")
    if dtype_arg != "auto":
        return getattr(torch, dtype_arg)
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return torch.float32
    try:
        ok = torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:
        ok = torch.cuda.is_bf16_supported()
    return torch.bfloat16 if ok else torch.float32


def configure_left_padding(processor: Any) -> None:
    """Decoder-only batched generation needs left padding and a pad token."""
    tok = getattr(processor, "tokenizer", None) or processor
    for obj in {id(tok): tok, id(processor): processor}.values():
        try:
            obj.padding_side = "left"
        except Exception:
            pass
    if getattr(tok, "pad_token_id", None) is None and getattr(tok, "eos_token_id", None) is not None:
        if getattr(tok, "eos_token", None) is not None:
            tok.pad_token = tok.eos_token
        else:
            tok.pad_token_id = tok.eos_token_id


def _is_qwen_vl(model_id: str) -> bool:
    return "qwen" in model_id.lower() and "vl" in model_id.lower()


def _is_native_vlm(model_id: str) -> bool:
    """VLMs whose architecture ships inside transformers (no remote code)."""
    m = model_id.lower()
    return _is_qwen_vl(m) or "qwen3.5" in m or "visionpsy" in m or "smolvlm" in m


def _load_vlm_and_processor(
    model_id: str,
    device: torch.device,
    dtype_arg: str = "auto",
) -> tuple[Any, Any]:
    """Load one VLM (+processor) on `device`. Qwen3-VL uses its native class, no remote code."""
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor

    dtype = resolve_vlm_dtype(dtype_arg, device)
    qwen = _is_qwen_vl(model_id)
    remote = not _is_native_vlm(model_id)
    print(f"[describe] Loading VLM {model_id} (dtype={dtype}, device={device})...", flush=True)
    proc = AutoProcessor.from_pretrained(model_id, trust_remote_code=remote)
    configure_left_padding(proc)
    cls = getattr(transformers, "Qwen3VLForConditionalGeneration", None) if qwen else None
    cls = cls or AutoModelForImageTextToText
    load_kwargs: dict[str, Any] = {"dtype": dtype}
    if remote:
        load_kwargs["trust_remote_code"] = True
    try:
        model = cls.from_pretrained(model_id, **load_kwargs)
    except TypeError:
        load_kwargs.pop("dtype", None)
        load_kwargs["torch_dtype"] = dtype
        model = cls.from_pretrained(model_id, **load_kwargs)
    model = model.to(device).eval()
    return model, proc


@dataclass
class VlmState:
    model_id: str
    model: Any
    processor: Any
    device: torch.device
    dtype_arg: str
    fallback_id: str | None
    on_fallback: bool = False


def _fallback_id(args_fallback: str | None, primary: str) -> str | None:
    if args_fallback and args_fallback.lower() != "none" and args_fallback != primary:
        return args_fallback
    return None


def init_vlm_state(args: argparse.Namespace, device: torch.device) -> VlmState:
    dtype_arg = getattr(args, "vlm_dtype", "auto")
    fb = _fallback_id(args.vlm_fallback, args.vlm_model)
    try:
        model, proc = _load_vlm_and_processor(args.vlm_model, device, dtype_arg)
        return VlmState(args.vlm_model, model, proc, device, dtype_arg, fb)
    except Exception as exc:
        if not fb:
            raise
        print(f"[describe] !!! Failed to load {args.vlm_model}: {exc}; using fallback {fb}", file=sys.stderr, flush=True)
        model, proc = _load_vlm_and_processor(fb, device, dtype_arg)
        return VlmState(fb, model, proc, device, dtype_arg, None, on_fallback=True)


def _switch_to_fallback(state: VlmState, reason: str) -> None:
    banner = "!" * 72
    print(
        f"{banner}\n[describe] !!! VLM {state.model_id} produced degenerate output ({reason}).\n"
        f"[describe] !!! Switching to fallback VLM {state.fallback_id}\n{banner}",
        file=sys.stderr,
        flush=True,
    )
    import gc

    state.model = None
    state.processor = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    state.model, state.processor = _load_vlm_and_processor(state.fallback_id, state.device, state.dtype_arg)
    state.model_id = state.fallback_id
    state.fallback_id = None
    state.on_fallback = True


def build_describe_hint(item: ManifestItem) -> str | None:
    """Context hint for the VLM (never copied verbatim by the prompt contract).

    rendered: seed_description + first 300 chars of known_text.
    app_screen: seed_description (carries app name, category, caption/goal) + tags.
    real: no hint.
    """
    parts: list[str] = []
    seed = " ".join((item.seed_description or "").split())
    if item.kind == "rendered":
        if seed:
            parts.append(seed)
        known = " ".join((item.known_text or "").split())[:300]
        if known:
            parts.append(f"Text on screen starts: {known}")
    elif item.kind == "app_screen":
        if seed:
            parts.append(seed)
        elif item.known_text:
            parts.append(" ".join(item.known_text.split())[:300])
        if item.tags:
            parts.append("Category tags: " + ", ".join(item.tags))
    return " ".join(parts) if parts else None


def build_describe_prompt(hint: str | None) -> str:
    if not hint:
        return DESCRIBE_PROMPT
    return DESCRIBE_PROMPT + DESCRIBE_HINT_SUFFIX.format(hint=hint)


def _chat_prompt(processor: Any, conv: Any) -> str:
    """Chat template with thinking disabled (Qwen3.5-family templates may think by default)."""
    try:
        return processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    except TypeError:
        return processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)


def _describe_batch_vlm(
    model: Any,
    processor: Any,
    images: Sequence[Image.Image],
    prompt: "str | Sequence[str]",
    max_new_tokens: int = 96,
) -> list[str]:
    """Greedy-generate descriptions for a batch of PIL images (left padded)."""
    configure_left_padding(processor)
    device = next(model.parameters()).device
    prompts_all: list[str] = [prompt] * len(images) if isinstance(prompt, str) else list(prompt)
    if len(prompts_all) != len(images):
        raise ValueError("prompt list length must match images")

    def run_subbatch(sub_imgs: Sequence[Image.Image], sub_prompts: Sequence[str]) -> list[str]:
        resized: list[Image.Image] = []
        for im in sub_imgs:
            rgb = im.convert("RGB")
            if max(rgb.size) > 1024:
                rgb.thumbnail((1024, 1024), Image.LANCZOS)
            resized.append(rgb)

        convs = [
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": pr}]}]
            for pr in sub_prompts
        ]
        prompts = [
            _chat_prompt(processor, c)
            for c in convs
        ]
        inputs = processor(text=prompts, images=resized, padding=True, return_tensors="pt")
        inputs = {
            k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in inputs.items()
        }
        prompt_len = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.1,
            )
        gen_ids = out_ids[:, prompt_len:]
        decoded = processor.batch_decode(gen_ids, skip_special_tokens=True)
        return [clean_vlm_description(d) for d in decoded]

    try:
        return run_subbatch(images, prompts_all)
    except Exception as exc:
        if len(images) == 1:
            raise
        print(f"[describe] Batched generation fallback to bs=1 ({exc})", file=sys.stderr, flush=True)
        out: list[str] = []
        for im, pr in zip(images, prompts_all):
            out.extend(run_subbatch([im], [pr]))
        return out


def describe_fallback_text(item: ManifestItem, hint: str | None) -> str:
    """Text used for an item whose VLM description stays degenerate: seed, else hint, else tags."""
    for t in (item.seed_description, hint):
        if t and t.strip():
            return " ".join(t.split())
    tags = ", ".join(getattr(item, "tags", None) or [])
    noun = "photo" if item.kind == "real" else "screenshot"
    return f"A {noun} showing {tags}." if tags else ""


def describe_batch_checked(
    state: VlmState, imgs: Sequence[Image.Image], prompts: Sequence[str],
    fallbacks: Sequence[str] | None = None,
) -> list[str]:
    """Generate one batch, rejecting degenerate output.

    Order: batch -> same batch at bs=1 -> fallback VLM (batch, then bs=1) -> RuntimeError.
    With ``fallbacks`` (one text per image), a minority of items that stay degenerate at bs=1
    get their fallback text instead of failing the whole run; a majority still raises.
    """
    while True:
        descs = _describe_batch_vlm(state.model, state.processor, imgs, prompts)
        reason = batch_degenerate_reason(descs)
        if reason is None:
            return descs
        print(f"[describe] Degenerate batch from {state.model_id} ({reason}); retrying at batch size 1", file=sys.stderr, flush=True)
        singles: list[str] = []
        for im, pr in zip(imgs, prompts):
            singles.extend(_describe_batch_vlm(state.model, state.processor, [im], [pr]))
        reason1 = None
        for d in singles:
            reason1 = degenerate_reason(d)
            if reason1:
                reason1 = f"{reason1}: {d[:80]!r}"
                break
        if reason1 is None:
            return singles
        bad = [i for i, d in enumerate(singles) if degenerate_reason(d)]
        isolated = len(bad) * 2 < len(singles) or len(singles) == 1
        if fallbacks is not None and isolated and all(fallbacks[i].strip() for i in bad):
            for i in bad:
                print(f"[describe] Item still degenerate at bs=1 ({degenerate_reason(singles[i])}: {singles[i][:80]!r}); "
                      f"using its fallback text", file=sys.stderr, flush=True)
                singles[i] = fallbacks[i]
            return singles
        if state.fallback_id:
            _switch_to_fallback(state, reason1)
            continue
        raise RuntimeError(
            f"VLM {state.model_id} still produces degenerate descriptions ({reason1}) and no fallback is left; "
            "refusing to write garbage targets."
        )


# --- sharding ----------------------------------------------------------------


def parse_shard(spec: str) -> tuple[int, int]:
    m = re.fullmatch(r"(\d+)/(\d+)", spec.strip())
    if not m or int(m.group(2)) < 1 or int(m.group(1)) >= int(m.group(2)):
        raise ValueError(f"Bad --describe-shard {spec!r}; expected i/n with 0 <= i < n")
    return int(m.group(1)), int(m.group(2))


def split_shards(seq: Sequence[Any], n: int) -> list[list[Any]]:
    """Split into n contiguous, near-equal chunks (order preserving, union == seq)."""
    size, rem = divmod(len(seq), n)
    out: list[list[Any]] = []
    pos = 0
    for i in range(n):
        end = pos + size + (1 if i < rem else 0)
        out.append(list(seq[pos:end]))
        pos = end
    return out


def describe_part_paths(work_dir: Path) -> list[Path]:
    return sorted(work_dir.glob("desc.part*.jsonl"))


def load_describe_done(work_dir: Path) -> dict[str, dict[str, Any]]:
    done = load_jsonl_map(work_dir / "desc.jsonl")
    for p in describe_part_paths(work_dir):
        for k, v in load_jsonl_map(p).items():
            done.setdefault(k, v)
    return done


def merge_describe_parts(work_dir: Path, delete_parts: bool = True) -> int:
    """Append part-file records (ids not yet in desc.jsonl) to desc.jsonl. Returns #merged."""
    out_path = work_dir / "desc.jsonl"
    parts = describe_part_paths(work_dir)
    if not parts:
        return 0
    seen = set(load_jsonl_map(out_path))
    merged = 0
    with out_path.open("a", encoding="utf-8") as f_out:
        for p in parts:
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue  # truncated last line of a killed worker
                if rec.get("id") in seen:
                    continue
                seen.add(rec["id"])
                f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                merged += 1
    if delete_parts:
        for p in parts:
            p.unlink()
            todo_f = p.with_name(p.name.replace(".jsonl", ".todo.json"))
            if todo_f.exists():
                todo_f.unlink()
    return merged


def build_shard_command(args: argparse.Namespace, shard: int, n_shards: int) -> list[str]:
    cmd = [
        sys.executable, str(Path(__file__).resolve()),
        "--stage", "describe",
        "--data", str(args.data),
        "--work", str(args.work),
        "--seed", str(args.seed),
        "--vlm-model", args.vlm_model,
        "--vlm-fallback", args.vlm_fallback,
        "--vlm-batch-size", str(args.vlm_batch_size),
        "--vlm-dtype", getattr(args, "vlm_dtype", "auto"),
        "--describe-mode", getattr(args, "describe_mode", "vlm_all"),
        "--device", f"cuda:{shard}",
        "--describe-shard", f"{shard}/{n_shards}",
    ]
    if args.smoke:
        cmd.append("--smoke")
    return cmd


def _run_shard_subprocesses(args: argparse.Namespace, n_shards: int) -> None:
    procs = [subprocess.Popen(build_shard_command(args, i, n_shards)) for i in range(n_shards)]
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f"describe shard workers failed with exit codes {codes}; partial results kept in desc.part*.jsonl")


def _describe_loop(
    args: argparse.Namespace,
    dataset_dir: Path,
    vlm_items: Sequence[ManifestItem],
    out_path: Path,
    device: torch.device,
    tag: str,
) -> None:
    state = init_vlm_state(args, device)
    bs = max(1, int(args.vlm_batch_size))
    processed_since_ckpt = 0
    t0 = time.monotonic()
    with out_path.open("a", encoding="utf-8") as f_out:
        for start in range(0, len(vlm_items), bs):
            batch_items = vlm_items[start : start + bs]
            imgs = [Image.open(it.resolve_image_path(dataset_dir)).convert("RGB") for it in batch_items]
            hints = [build_describe_hint(it) for it in batch_items]
            prompts = [build_describe_prompt(h) for h in hints]
            fallbacks = [describe_fallback_text(it, h) for it, h in zip(batch_items, hints)]
            descs = describe_batch_checked(state, imgs, prompts, fallbacks)
            if start == 0:
                for it, d in list(zip(batch_items, descs))[:3]:
                    print(f"[describe{tag}] sample {it.id}: {d}", flush=True)
            for it, desc, hint in zip(batch_items, descs, hints):
                f_out.write(
                    json.dumps(
                        {
                            "id": it.id,
                            "description": desc,
                            "source": state.model_id,
                            "hint": hint,
                            "seed_description": it.seed_description,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            processed_since_ckpt += len(batch_items)
            done_count = start + len(batch_items)
            if processed_since_ckpt >= 200 or done_count == len(vlm_items) or start == 0:
                f_out.flush()
                processed_since_ckpt = 0
                dt = time.monotonic() - t0
                print(
                    f"[describe{tag}] VLM {done_count}/{len(vlm_items)} saved ({dt:.1f}s, {done_count / max(dt, 1e-9):.2f} images/s on {device})",
                    flush=True,
                )
    del state
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _run_describe_shard_worker(args: argparse.Namespace, dataset_dir: Path, items: Sequence[ManifestItem], work_dir: Path) -> Path:
    shard, n_shards = parse_shard(args.describe_shard)
    part_path = work_dir / f"desc.part{shard}.jsonl"
    todo_file = work_dir / f"desc.part{shard}.todo.json"
    by_id = {it.id: it for it in items}
    if todo_file.exists():
        ids = json.loads(todo_file.read_text(encoding="utf-8"))
    else:
        pending = [it.id for it in items if it.id not in load_describe_done(work_dir)]
        ids = split_shards(pending, n_shards)[shard]
    done = load_describe_done(work_dir)
    shard_items = [by_id[i] for i in ids if i in by_id and i not in done]
    print(f"[describe shard {shard}/{n_shards}] {len(shard_items)} items on {args.device}", flush=True)
    if shard_items:
        _describe_loop(args, dataset_dir, shard_items, part_path, select_device(args.device), f" gpu{shard}")
    return part_path


def run_describe_stage(args: argparse.Namespace, dataset_dir: Path, items: Sequence[ManifestItem], work_dir: Path) -> Path:
    if getattr(args, "describe_shard", None):
        return _run_describe_shard_worker(args, dataset_dir, items, work_dir)

    out_path = work_dir / "desc.jsonl"
    if args.force:
        for p in [out_path, *describe_part_paths(work_dir), *work_dir.glob("desc.part*.todo.json")]:
            if p.exists():
                p.unlink()
    merged = merge_describe_parts(work_dir)
    if merged:
        print(f"[describe] Merged {merged} records from earlier shard part files.", flush=True)
    done = load_jsonl_map(out_path)
    todo = [it for it in items if it.id not in done]
    print(f"[describe] Total items={len(items)}, already saved={len(done)}, todo={len(todo)}", flush=True)
    if not todo:
        return out_path

    describe_limit = args.describe_limit
    if args.smoke and describe_limit is None:
        describe_limit = 2

    out_path.parent.mkdir(parents=True, exist_ok=True)
    describe_mode = getattr(args, "describe_mode", "vlm_all")
    if describe_mode not in DESCRIBE_MODES:
        raise ValueError(f"Unknown --describe-mode {describe_mode!r}; expected one of {DESCRIBE_MODES}")
    print(f"[describe] mode={describe_mode}", flush=True)

    # 1. seed_first only: write seed_description entries directly (no paraphrasing)
    seed_todo = (
        [it for it in todo if (it.seed_description or "").strip()] if describe_mode == "seed_first" else []
    )
    if seed_todo:
        with out_path.open("a", encoding="utf-8") as f_out:
            for it in seed_todo:
                desc = (it.seed_description or "").strip()
                f_out.write(
                    json.dumps({"id": it.id, "description": desc, "source": "seed_description"}, ensure_ascii=False)
                    + "\n"
                )
            f_out.flush()
        print(f"[describe] Wrote {len(seed_todo)} seed_description entries.", flush=True)

    # 2. Describe remaining items without seed_description using VLM
    if describe_mode == "seed_first":
        vlm_todo = [it for it in todo if not (it.seed_description or "").strip()]
    else:
        vlm_todo = list(todo)
    if not vlm_todo:
        return out_path

    vlm_items = vlm_todo[:describe_limit] if describe_limit is not None else vlm_todo
    skipped_smoke_items = vlm_todo[len(vlm_items):]

    if vlm_items:
        dev_arg = str(args.device)
        multi_gpu = (
            dev_arg in ("auto", "cuda")
            and torch.cuda.is_available()
            and torch.cuda.device_count() >= 2
            and len(vlm_items) >= 2
        )
        if multi_gpu:
            n_shards = 2
            print(f"[describe] {torch.cuda.device_count()} GPUs: running {n_shards} shard workers", flush=True)
            for i, chunk in enumerate(split_shards([it.id for it in vlm_items], n_shards)):
                (work_dir / f"desc.part{i}.todo.json").write_text(json.dumps(chunk), encoding="utf-8")
            t0 = time.monotonic()
            _run_shard_subprocesses(args, n_shards)
            n = merge_describe_parts(work_dir)
            dt = time.monotonic() - t0
            print(f"[describe] Merged {n} records into desc.jsonl ({n / max(dt, 1e-9):.2f} images/s total)", flush=True)
        else:
            _describe_loop(args, dataset_dir, vlm_items, out_path, select_device(args.device), "")

    if skipped_smoke_items:
        if not args.smoke:
            raise RuntimeError(
                f"--describe-limit={describe_limit} left {len(skipped_smoke_items)} items without seed_description undescribed in non-smoke mode."
            )
        ocr_map = load_jsonl_map(work_dir / "ocr.jsonl")
        with out_path.open("a", encoding="utf-8") as f_out:
            for it in skipped_smoke_items:
                ocr_snip = " ".join((ocr_map.get(it.id, {}).get("ocr_text") or "").split())[:180]
                tag_str = ", ".join(it.tags) or "screen"
                seed_txt = (it.seed_description or "").strip()
                if seed_txt:
                    desc, fb_source = seed_txt, "smoke_seed_fallback"
                else:
                    desc = f"An image or screenshot related to {tag_str}."
                    if ocr_snip:
                        desc += f" Visible text includes: {ocr_snip}."
                    fb_source = "smoke_fallback"
                f_out.write(
                    json.dumps(
                        {"id": it.id, "description": desc, "source": fb_source, "seed_description": it.seed_description},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            f_out.flush()
        print(f"[describe] Smoke fallback filled {len(skipped_smoke_items)} items beyond --describe-limit.", flush=True)

    return out_path


# ---------------------------------------------------------------------------
# Stage 3: Targets (frozen original model -> desc_embs + 16x16 anchor_embs)
# ---------------------------------------------------------------------------


def load_targets_npz(path: Path) -> tuple[dict[str, int], np.ndarray, np.ndarray]:
    if not path.is_file():
        return {}, np.empty((0, 768), dtype=np.float32), np.empty((0, 768), dtype=np.float32)
    with np.load(path, allow_pickle=False) as d:
        ids = [str(x) for x in d["ids"]]
        desc_embs = np.asarray(d["desc_embs"], dtype=np.float32)
        anchor_embs = np.asarray(d["anchor_embs"], dtype=np.float32)
    return {item_id: i for i, item_id in enumerate(ids)}, desc_embs, anchor_embs


def save_targets_npz(path: Path, ids: Sequence[str], desc_embs: np.ndarray, anchor_embs: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(
        tmp,
        ids=np.asarray(list(ids)),
        desc_embs=np.asarray(desc_embs, dtype=np.float32),
        anchor_embs=np.asarray(anchor_embs, dtype=np.float32),
    )
    os.replace(tmp, path)


def run_targets_stage(args: argparse.Namespace, dataset_dir: Path, items: Sequence[ManifestItem], work_dir: Path) -> Path:
    desc_map = load_jsonl_map(work_dir / "desc.jsonl")
    missing_desc = [it.id for it in items if it.id not in desc_map]
    if missing_desc:
        raise RuntimeError(
            f"Missing {len(missing_desc)} descriptions in {work_dir / 'desc.jsonl'} (e.g. {missing_desc[:3]}). Run --stage describe first."
        )

    out_path = work_dir / "targets.npz"
    if args.force and out_path.exists():
        out_path.unlink()

    existing_idx, existing_desc, existing_anchor = load_targets_npz(out_path)
    missing_items = [it for it in items if it.id not in existing_idx]
    print(f"[targets] Total={len(items)}, cached={len(existing_idx)}, todo={len(missing_items)}", flush=True)

    if missing_items:
        device = select_device(args.device)
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        model, processor = load_omni_model_and_processor(dtype=dtype, device=device)
        model.eval()
        tokenizer = processor.tokenizer

        bs = 16 if args.smoke else 64
        new_ids: list[str] = []
        new_desc_chunks: list[np.ndarray] = []
        new_anchor_chunks: list[np.ndarray] = []

        t0 = time.monotonic()
        with torch.no_grad():
            for start in range(0, len(missing_items), bs):
                batch = missing_items[start : start + bs]
                # (a) description text embeddings (document prompt)
                texts = [
                    processor.embed_token + DOC_PROMPT + (desc_map[it.id].get("description") or "")
                    for it in batch
                ]
                tok = tokenizer(
                    texts,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                tok = {k: v.to(device) for k, v in tok.items()}
                amp_ctx = (
                    torch.amp.autocast("cuda", dtype=torch.float16)
                    if device.type == "cuda"
                    else contextlib.nullcontext()
                )
                with amp_ctx:
                    d_out = model(**tok).pooler_output
                d_np = F.normalize(d_out.float(), dim=-1).cpu().numpy().astype(np.float32)

                # (b) original 16x16 anchor image embeddings
                px_tensors = [
                    preprocess_pil_image(Image.open(it.resolve_image_path(dataset_dir)), rows=16, cols=16)
                    for it in batch
                ]
                img_seqs = [build_image_text_token_ids(None, num_patches=256) for _ in batch]
                img_inputs = collate_multimodal_batch(px_tensors, img_seqs)
                img_inputs = {k: v.to(device) for k, v in img_inputs.items()}
                with amp_ctx:
                    a_out = model(**img_inputs).pooler_output
                a_np = F.normalize(a_out.float(), dim=-1).cpu().numpy().astype(np.float32)

                new_ids.extend(it.id for it in batch)
                new_desc_chunks.append(d_np)
                new_anchor_chunks.append(a_np)

                done_n = start + len(batch)
                if done_n % 256 == 0 or done_n == len(missing_items):
                    print(f"[targets] {done_n}/{len(missing_items)} ({time.monotonic() - t0:.1f}s)", flush=True)

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        add_desc = np.concatenate(new_desc_chunks, axis=0)
        add_anchor = np.concatenate(new_anchor_chunks, axis=0)
        add_map = {item_id: i for i, item_id in enumerate(new_ids)}

        merged_ids: list[str] = []
        merged_desc: list[np.ndarray] = []
        merged_anchor: list[np.ndarray] = []
        for it in items:
            merged_ids.append(it.id)
            if it.id in existing_idx:
                idx = existing_idx[it.id]
                merged_desc.append(existing_desc[idx])
                merged_anchor.append(existing_anchor[idx])
            else:
                idx = add_map[it.id]
                merged_desc.append(add_desc[idx])
                merged_anchor.append(add_anchor[idx])
        save_targets_npz(
            out_path,
            merged_ids,
            np.stack(merged_desc, axis=0),
            np.stack(merged_anchor, axis=0),
        )
    elif len(existing_idx) != len(items) or list(existing_idx.keys()) != [it.id for it in items]:
        # Re-order / filter to active items
        ordered_desc = np.stack([existing_desc[existing_idx[it.id]] for it in items], axis=0)
        ordered_anchor = np.stack([existing_anchor[existing_idx[it.id]] for it in items], axis=0)
        save_targets_npz(out_path, [it.id for it in items], ordered_desc, ordered_anchor)

    return out_path


# ---------------------------------------------------------------------------
# Candidate encoding helper (shared across train, eval, export)
# ---------------------------------------------------------------------------


def encode_items_batch(
    model: Any,
    batch_items: Sequence[ManifestItem],
    dataset_dir: Path,
    rows: int,
    cols: int,
    ocr_token_map: dict[str, list[int]] | None,
    use_ocr: bool,
    max_ocr_tokens: int,
    device: torch.device,
) -> torch.Tensor:
    px_tensors = [
        preprocess_pil_image(Image.open(it.resolve_image_path(dataset_dir)), rows=rows, cols=cols)
        for it in batch_items
    ]
    num_patches = rows * cols
    seqs = [
        build_image_text_token_ids(
            ocr_token_map.get(it.id) if (use_ocr and ocr_token_map is not None) else None,
            num_patches=num_patches,
            max_ocr_tokens=max_ocr_tokens,
        )
        for it in batch_items
    ]
    batch_inputs = collate_multimodal_batch(px_tensors, seqs)
    batch_inputs = {k: v.to(device) for k, v in batch_inputs.items()}
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.float16)
        if device.type == "cuda"
        else contextlib.nullcontext()
    )
    with amp_ctx:
        out = model(**batch_inputs).pooler_output
    return F.normalize(out.float(), dim=-1)


@torch.no_grad()
def encode_text_probes(model: Any, tokenizer: Any, strings: Sequence[str], device: torch.device) -> torch.Tensor:
    was_training = model.training
    model.eval()
    texts = [tokenizer.embed_token + s for s in strings]
    tok = tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
    tok = {k: v.to(device) for k, v in tok.items()}
    # Run in master fp32 for exact bit-identical frozen text comparison
    out = model(**tok).pooler_output
    if was_training:
        model.train()
    return F.normalize(out.float(), dim=-1).cpu()


def _verify_image_text_layout(processor: Any, tokenizer: Any) -> None:
    """Assert our build_image_text_token_ids matches OmniDebertaProcessor on 16x16."""
    dummy_img = Image.new("RGB", (256, 256), color=(128, 128, 128))
    probe_text = "Sample OCR text 123"
    proc_ids = processor(images=[dummy_img], text=[probe_text], return_tensors="pt")["input_ids"][0].tolist()
    ocr_ids = tokenize_ocr_texts(tokenizer, [probe_text], max_ocr_tokens=256)[0]
    manual_ids = build_image_text_token_ids(ocr_ids, num_patches=256, max_ocr_tokens=256)
    if proc_ids != manual_ids:
        raise AssertionError(
            f"Image+text sequence layout mismatch vs processor!\n"
            f"processor: {proc_ids[:10]} ... {proc_ids[-15:]}\n"
            f"manual:    {manual_ids[:10]} ... {manual_ids[-15:]}"
        )


def _prepare_ocr_tokens(
    items: Sequence[ManifestItem],
    work_dir: Path,
    tokenizer: Any,
    max_ocr_tokens: int,
) -> dict[str, list[int]]:
    ocr_map = load_jsonl_map(work_dir / "ocr.jsonl")
    missing = [it.id for it in items if it.id not in ocr_map]
    if missing:
        raise RuntimeError(
            f"Missing {len(missing)} OCR entries in {work_dir / 'ocr.jsonl'} (e.g. {missing[:3]}). Run --stage ocr first."
        )
    texts = [ocr_map[it.id].get("ocr_text") or "" for it in items]
    toks = tokenize_ocr_texts(tokenizer, texts, max_ocr_tokens=max_ocr_tokens)
    return {it.id: ids for it, ids in zip(items, toks)}


# ---------------------------------------------------------------------------
# Stage 4: Train
# ---------------------------------------------------------------------------


def _default_micro_batch(cand: str, batch_size: int, device: torch.device, requested: int) -> int:
    if requested > 0:
        return min(requested, batch_size)
    if device.type != "cuda":
        return min(16, batch_size)
    vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
    if vram_gb >= 24.0:
        return batch_size
    if cand == "c3":
        return min(16, batch_size)
    if cand in ("c2", "c2a"):
        return min(32, batch_size)
    return batch_size


def _evaluate_val_split(
    model: Any,
    val_items: Sequence[ManifestItem],
    dataset_dir: Path,
    target_idx_map: dict[str, int],
    desc_embs_all: np.ndarray,
    anchor_embs_all: np.ndarray,
    rows: int,
    cols: int,
    ocr_token_map: dict[str, list[int]] | None,
    use_ocr: bool,
    max_ocr_tokens: int,
    logit_scale: torch.Tensor,
    target_tau: float,
    anchor_weight: float,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    eval_bs = max(1, min(batch_size, len(val_items)))
    all_img_embs: list[np.ndarray] = []
    val_desc_np = np.stack([desc_embs_all[target_idx_map[it.id]] for it in val_items], axis=0)
    losses: list[float] = []
    weights: list[int] = []

    with torch.no_grad():
        for start in range(0, len(val_items), eval_bs):
            sub = val_items[start : start + eval_bs]
            img_t = encode_items_batch(
                model,
                sub,
                dataset_dir,
                rows=rows,
                cols=cols,
                ocr_token_map=ocr_token_map,
                use_ocr=use_ocr,
                max_ocr_tokens=max_ocr_tokens,
                device=device,
            )
            sub_idx = [target_idx_map[it.id] for it in sub]
            d_t = torch.from_numpy(desc_embs_all[sub_idx]).to(device)
            a_t = torch.from_numpy(anchor_embs_all[sub_idx]).to(device)
            loss_t, _ = compute_overlap_contrastive_anchor_loss(
                img_t,
                d_t,
                a_t,
                logit_scale.detach(),
                target_tau=target_tau,
                anchor_weight=anchor_weight,
            )
            losses.append(float(loss_t.item()))
            weights.append(len(sub))
            all_img_embs.append(img_t.cpu().numpy())

    if was_training:
        model.train()

    img_np = np.concatenate(all_img_embs, axis=0)
    rec = compute_retrieval_recall(img_np, val_desc_np, ks=(1, 5))
    mean_loss = float(np.average(losses, weights=weights)) if losses else 0.0
    return {"val_loss": mean_loss, "val_R@1": rec["R@1"], "val_R@5": rec["R@5"]}


def run_train_stage(args: argparse.Namespace, dataset_dir: Path, items: Sequence[ManifestItem], work_dir: Path) -> Path:
    cand = args.cand
    if cand not in CANDIDATE_SPECS:
        raise ValueError(f"Unknown --cand {cand!r}; expected one of {list(CANDIDATE_SPECS)}")
    spec = CANDIDATE_SPECS[cand]
    rows, cols, use_ocr = spec["rows"], spec["cols"], spec["use_ocr"]

    cand_dir = work_dir / cand
    cand_dir.mkdir(parents=True, exist_ok=True)
    final_path = cand_dir / "final_trainable.pt"
    ckpt_path = cand_dir / "checkpoint_latest.pt"

    if final_path.is_file() and not args.force:
        print(f"[train:{cand}] Found completed checkpoint {final_path}; skipping training.", flush=True)
        return final_path

    splits = partition_splits(items)
    train_items = filter_train_items_for_candidate(splits["train"], cand)
    val_items = splits["val"]
    if not train_items:
        raise RuntimeError(f"No split=train items remain for candidate {cand!r} after filtering")

    target_idx_map, desc_embs_all, anchor_embs_all = load_targets_npz(work_dir / "targets.npz")
    missing_targets = [it.id for it in (train_items + val_items) if it.id not in target_idx_map]
    if missing_targets:
        raise RuntimeError(
            f"Missing {len(missing_targets)} items in targets.npz (e.g. {missing_targets[:3]}). Run --stage targets first."
        )

    device = select_device(args.device)
    seed_everything(args.seed)

    # Keep master weights in fp32 for stable AdamW + bit-identical frozen text embeddings
    model, processor = load_omni_model_and_processor(dtype=torch.float32, device=device)
    tokenizer = processor.tokenizer

    if use_ocr:
        _verify_image_text_layout(processor, tokenizer)
        ocr_token_map = _prepare_ocr_tokens(train_items + val_items, work_dir, tokenizer, args.max_ocr_tokens)
    else:
        ocr_token_map = None

    # Save frozen text probe vectors before configuring grid / training
    ref_text_probes = encode_text_probes(model, tokenizer, TEXT_PROBE_STRINGS, device)

    apply_grid_override(model, rows=rows, cols=cols)
    if args.grad_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()

    use_lora = bool(spec.get("lora"))
    if use_lora:
        lora_names = apply_lora(model)
        print(f"[train:{cand}] LoRA r={LORA_RANK} alpha={LORA_ALPHA:g} on {len(lora_names)} attention linears", flush=True)
    stem_params, expert_params, lora_params = configure_trainable_parameters(model, return_lora=True)
    if use_lora and not lora_params:
        raise RuntimeError("LoRA requested but no LoRA parameters are trainable")
    logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / args.init_tau), dtype=torch.float32, device=device))

    param_groups = [
        {"params": stem_params, "lr": args.lr_stem, "weight_decay": 0.01},
        {"params": expert_params, "lr": args.lr_experts, "weight_decay": 0.01},
        {"params": [logit_scale], "lr": args.lr_stem, "weight_decay": 0.0},
    ]
    if lora_params:
        param_groups.append({"params": lora_params, "lr": args.lr_stem, "weight_decay": 0.0})
    optimizer = torch.optim.AdamW(param_groups)

    epochs = 1 if args.smoke else args.epochs
    batch_size = min(8, len(train_items)) if args.smoke else min(args.batch_size, len(train_items))
    batch_size = max(1, batch_size)
    micro_bs = _default_micro_batch(cand, batch_size, device, args.micro_batch_size)
    steps_per_epoch = math.ceil(len(train_items) / batch_size)
    total_steps = max(1, epochs * steps_per_epoch)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    start_epoch = 0
    resume_step_in_epoch = 0
    global_step = 0
    history: list[dict[str, Any]] = []
    best_path = cand_dir / "best_trainable.pt"

    if ckpt_path.is_file() and not args.force:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        if ckpt.get("cand") == cand and ckpt.get("rows") == rows and ckpt.get("cols") == cols:
            load_trainable_state_dict(model, ckpt["trainable_state_dict"])
            logit_scale.data.copy_(ckpt["logit_scale"].to(device))
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            if "scaler_state_dict" in ckpt and device.type == "cuda":
                scaler.load_state_dict(ckpt["scaler_state_dict"])
            start_epoch = int(ckpt["epoch"])
            resume_step_in_epoch = int(ckpt["step_in_epoch"])
            global_step = int(ckpt["global_step"])
            history = list(ckpt.get("history") or [])
            print(
                f"[train:{cand}] Resumed from {ckpt_path} at epoch={start_epoch} "
                f"step_in_epoch={resume_step_in_epoch} global_step={global_step}",
                flush=True,
            )

    def save_checkpoint(epoch_idx: int, step_in_epoch: int, completed: bool = False) -> None:
        payload = {
            "cand": cand,
            "rows": rows,
            "cols": cols,
            "epoch": epoch_idx,
            "step_in_epoch": step_in_epoch,
            "global_step": global_step,
            "trainable_state_dict": extract_trainable_state_dict(model),
            "logit_scale": logit_scale.detach().cpu(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if device.type == "cuda" else None,
            "history": history,
            "completed": completed,
        }
        tmp = ckpt_path.with_suffix(".pt.tmp")
        torch.save(payload, tmp)
        os.replace(tmp, ckpt_path)

    ckpt_interval_sec = max(10.0, float(args.ckpt_minutes) * 60.0)
    last_ckpt_time = time.monotonic()

    print(
        f"[train:{cand}] Starting: train={len(train_items)} (raw={len(splits['train'])}, "
        f"exclude_kinds={list(spec.get('exclude_kinds') or [])}), val={len(val_items)}, "
        f"grid={rows}x{cols}, use_ocr={use_ocr}, batch={batch_size}, micro_bs={micro_bs}, "
        f"epochs={epochs}, device={device}",
        flush=True,
    )

    def best_epoch_from_history() -> tuple[int, float]:
        b_ep, b_r1 = 0, -1.0
        for rec in history:
            if rec["val_R@1"] > b_r1:
                b_ep, b_r1 = int(rec["epoch"]), float(rec["val_R@1"])
        return b_ep, b_r1

    best_epoch, best_r1 = best_epoch_from_history()
    if best_epoch and not best_path.is_file():
        # Resumed without a best file (should not happen); fall back to treating the next epoch as best.
        best_epoch, best_r1 = 0, -1.0

    # Dropout is 0.0 everywhere in this model (config hidden/attention dropout = 0.0), so train() mode is
    # numerically identical to eval(); train() is used because HF gradient checkpointing only runs when
    # self.training is True, and c3 (36x16 + OCR) needs it to fit on a 16 GB T4.
    if any(getattr(model.config, k, 0.0) not in (0, 0.0, None) for k in ("hidden_dropout_prob", "attention_probs_dropout_prob")):
        raise RuntimeError("Model has non-zero dropout; GradCache two-pass parity would need RNG forking")

    for epoch in range(start_epoch, epochs):
        model.train()  # dropout is 0.0 (asserted above); train() keeps gradient checkpointing active
        rng = random.Random(args.seed + epoch)
        indices = list(range(len(train_items)))
        rng.shuffle(indices)

        skip_batches = resume_step_in_epoch if epoch == start_epoch else 0
        resume_step_in_epoch = 0

        epoch_losses: list[float] = []
        epoch_eff_pos: list[float] = []
        epoch_anchor_cos: list[float] = []
        epoch_diag_mass: list[float] = []
        t_ep = time.monotonic()

        for b_idx, start in enumerate(range(0, len(indices), batch_size)):
            step_rng_val = rng.random()  # consume deterministically per step even when skipping
            if b_idx < skip_batches:
                continue

            batch_idx = indices[start : start + batch_size]
            batch_items = [train_items[i] for i in batch_idx]
            drop_ocr = (not use_ocr) or (step_rng_val < args.text_dropout)

            t_ids = [target_idx_map[it.id] for it in batch_items]
            desc_t = torch.from_numpy(desc_embs_all[t_ids]).to(device)
            anchor_t = torch.from_numpy(anchor_embs_all[t_ids]).to(device)

            optimizer.zero_grad(set_to_none=True)

            def fwd_slice(s: int, e: int) -> torch.Tensor:
                return encode_items_batch(
                    model,
                    batch_items[s:e],
                    dataset_dir,
                    rows=rows,
                    cols=cols,
                    ocr_token_map=ocr_token_map,
                    use_ocr=not drop_ocr,
                    max_ocr_tokens=args.max_ocr_tokens,
                    device=device,
                )

            stats = gradcache_step(
                fwd_slice,
                batch_size=len(batch_items),
                micro_batch_size=micro_bs,
                desc_embs=desc_t,
                anchor_embs=anchor_t,
                logit_scale=logit_scale,
                target_tau=args.target_tau,
                anchor_weight=args.anchor_weight,
                scaler=scaler if device.type == "cuda" else None,
            )

            if device.type == "cuda":
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(stem_params + expert_params + lora_params, max_norm=1.0)
            if device.type == "cuda":
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            scheduler.step()
            global_step += 1
            epoch_losses.append(stats["loss"])
            epoch_eff_pos.append(stats["eff_positives"])
            epoch_anchor_cos.append(stats["anchor_cos"])
            epoch_diag_mass.append(stats["diag_mass"])

            if global_step % 10 == 0 or b_idx == steps_per_epoch - 1:
                print(
                    f"[train:{cand}] ep={epoch + 1}/{epochs} step={b_idx + 1}/{steps_per_epoch} "
                    f"loss={stats['loss']:.4f} contr={stats['contrastive']:.4f} "
                    f"anch={stats['anchor']:.4f} tau={stats['tau']:.4f} drop_ocr={drop_ocr}",
                    flush=True,
                )

            now = time.monotonic()
            if (now - last_ckpt_time) >= ckpt_interval_sec:
                save_checkpoint(epoch, b_idx + 1, completed=False)
                last_ckpt_time = now
                print(f"[train:{cand}] Saved periodic checkpoint at step {global_step}", flush=True)

        val_metrics = (
            _evaluate_val_split(
                model,
                val_items,
                dataset_dir,
                target_idx_map,
                desc_embs_all,
                anchor_embs_all,
                rows=rows,
                cols=cols,
                ocr_token_map=ocr_token_map,
                use_ocr=use_ocr,
                max_ocr_tokens=args.max_ocr_tokens,
                logit_scale=logit_scale,
                target_tau=args.target_tau,
                anchor_weight=args.anchor_weight,
                batch_size=batch_size,
                device=device,
            )
            if val_items
            else {"val_loss": 0.0, "val_R@1": 0.0, "val_R@5": 0.0}
        )
        ep_record = {
            "epoch": epoch + 1,
            "train_loss": float(np.mean(epoch_losses)) if epoch_losses else 0.0,
            "mean_eff_positives": float(np.mean(epoch_eff_pos)) if epoch_eff_pos else 0.0,
            "mean_anchor_cos": float(np.mean(epoch_anchor_cos)) if epoch_anchor_cos else 0.0,
            "mean_diag_target_mass": float(np.mean(epoch_diag_mass)) if epoch_diag_mass else 0.0,
            "elapsed_sec": round(time.monotonic() - t_ep, 2),
            **val_metrics,
        }
        history.append(ep_record)
        print(
            f"[train:{cand}] Epoch {epoch + 1}/{epochs} summary: "
            f"train_loss={ep_record['train_loss']:.4f} val_loss={ep_record['val_loss']:.4f} "
            f"val_R@1={ep_record['val_R@1']:.4f} val_R@5={ep_record['val_R@5']:.4f}",
            flush=True,
        )
        print(
            f"[train:{cand}] Epoch {epoch + 1} soft-target stats: eff_positives/row={ep_record['mean_eff_positives']:.2f} "
            f"anchor_cos={ep_record['mean_anchor_cos']:.4f} diag_target_mass={ep_record['mean_diag_target_mass']:.4f}",
            flush=True,
        )
        if ep_record["val_R@1"] > best_r1:
            best_epoch, best_r1 = epoch + 1, float(ep_record["val_R@1"])
            best_tmp = best_path.with_suffix(".pt.tmp")
            torch.save(
                {
                    "cand": cand,
                    "epoch": best_epoch,
                    "val_R@1": best_r1,
                    "trainable_state_dict": extract_trainable_state_dict(model),
                    "logit_scale": logit_scale.detach().cpu(),
                },
                best_tmp,
            )
            os.replace(best_tmp, best_path)
            print(f"[train:{cand}] New best val image->desc R@1={best_r1:.4f} at epoch {best_epoch}; saved {best_path.name}", flush=True)
        save_checkpoint(epoch + 1, 0, completed=(epoch + 1 == epochs))
        last_ckpt_time = time.monotonic()

    # Evaluation, text check and export use the best (by val image->description R@1) epoch.
    if best_path.is_file():
        best_payload = torch.load(best_path, map_location="cpu", weights_only=False)
        load_trainable_state_dict(model, best_payload["trainable_state_dict"])
        logit_scale.data.copy_(best_payload["logit_scale"].to(device))
        best_epoch, best_r1 = int(best_payload["epoch"]), float(best_payload["val_R@1"])
    print(f"[train:{cand}] Using best checkpoint: epoch {best_epoch}/{epochs} (val R@1={best_r1:.4f})", flush=True)

    post_text_probes = encode_text_probes(model, tokenizer, TEXT_PROBE_STRINGS, device)
    max_diff = float((post_text_probes - ref_text_probes).abs().max().item())
    text_cos = F.cosine_similarity(post_text_probes.float(), ref_text_probes.float(), dim=-1)
    text_drift = {
        "max_abs_diff": max_diff,
        "min_cosine": float(text_cos.min().item()),
        "mean_cosine": float(text_cos.mean().item()),
    }
    if use_lora:
        # Image model's shared attention layers change on purpose; the phone uses the stock text graph.
        # Targets came from the separately loaded frozen model (targets stage), which is untouched.
        print(
            f"[train:{cand}] (informational) text-only embedding drift of tuned model: "
            f"max_abs_diff={max_diff:.3e} mean_cos={text_drift['mean_cosine']:.5f} min_cos={text_drift['min_cosine']:.5f}",
            flush=True,
        )
    else:
        # Assert frozen text-only embeddings remain bit-identical to original
        if not torch.equal(post_text_probes, ref_text_probes):
            raise AssertionError(
                f"Frozen text-only embeddings changed after training! max_abs_diff={max_diff:.3e}"
            )
        print(f"[train:{cand}] Verified text-only embeddings bit-identical (max_abs_diff={max_diff:.1e}).", flush=True)

    final_payload = {
        "cand": cand,
        "rows": rows,
        "cols": cols,
        "use_ocr": use_ocr,
        "exclude_kinds": list(spec.get("exclude_kinds") or []),
        "num_train_items": len(train_items),
        "lora": use_lora,
        "best_epoch": best_epoch,
        "best_val_R@1": best_r1,
        "trainable_state_dict": extract_trainable_state_dict(model),
        "logit_scale": logit_scale.detach().cpu(),
        "history": history,
    }
    tmp_final = final_path.with_suffix(".pt.tmp")
    torch.save(final_payload, tmp_final)
    os.replace(tmp_final, final_path)
    atomic_write_json(
        cand_dir / "train_metrics.json",
        {
            "cand": cand,
            "exclude_kinds": list(spec.get("exclude_kinds") or []),
            "num_train_items": len(train_items),
            "lora": use_lora,
            "best_epoch": best_epoch,
            "best_val_R@1": best_r1,
            "text_embedding_drift": text_drift,
            "history": history,
        },
    )
    print(f"[train:{cand}] Saved final trainable weights to {final_path}", flush=True)
    return final_path


# ---------------------------------------------------------------------------
# Stage 5: Eval
# ---------------------------------------------------------------------------


def _load_tuned_model(cand: str, work_dir: Path, device: torch.device) -> tuple[Any, Any, dict[str, Any]]:
    spec = CANDIDATE_SPECS[cand]
    final_path = work_dir / cand / "final_trainable.pt"
    if not final_path.is_file():
        raise FileNotFoundError(f"Missing trained checkpoint {final_path}. Run --stage train --cand {cand} first.")
    payload = torch.load(final_path, map_location="cpu", weights_only=False)
    model, processor = load_omni_model_and_processor(dtype=torch.float32, device=device)
    apply_grid_override(model, rows=spec["rows"], cols=spec["cols"])
    if spec.get("lora"):
        apply_lora(model)
    load_trainable_state_dict(model, payload["trainable_state_dict"])
    if spec.get("lora"):
        merged = merge_lora(model)  # plain Linear weights again: eval/ONNX export see merged weights
        print(f"[load:{cand}] Merged LoRA into {merged} attention linears", flush=True)
    model.eval()
    return model, processor, payload


@torch.no_grad()
def _encode_split_embeddings(
    model: Any,
    items: Sequence[ManifestItem],
    dataset_dir: Path,
    rows: int,
    cols: int,
    ocr_token_map: dict[str, list[int]] | None,
    use_ocr: bool,
    max_ocr_tokens: int,
    device: torch.device,
    batch_size: int = 32,
) -> np.ndarray:
    chunks: list[np.ndarray] = []
    for start in range(0, len(items), batch_size):
        embs = encode_items_batch(
            model,
            items[start : start + batch_size],
            dataset_dir,
            rows=rows,
            cols=cols,
            ocr_token_map=ocr_token_map,
            use_ocr=use_ocr,
            max_ocr_tokens=max_ocr_tokens,
            device=device,
        )
        chunks.append(embs.cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0) if chunks else np.empty((0, 768), dtype=np.float32)


def run_eval_stage(args: argparse.Namespace, dataset_dir: Path, items: Sequence[ManifestItem], work_dir: Path) -> Path:
    cand = args.cand
    if cand not in CANDIDATE_SPECS:
        raise ValueError(f"Unknown --cand {cand!r}")
    out_path = work_dir / f"eval_{cand}.json"
    if out_path.is_file() and not args.force:
        print(f"[eval:{cand}] Found existing {out_path}; skipping.", flush=True)
        return out_path

    spec = CANDIDATE_SPECS[cand]
    rows, cols, use_ocr = spec["rows"], spec["cols"], spec["use_ocr"]
    splits = partition_splits(items)
    val_items = splits["val"]
    heldout_items = splits["heldout"]

    target_idx_map, desc_embs_all, anchor_embs_all = load_targets_npz(work_dir / "targets.npz")
    device = select_device(args.device)
    model, processor, _ = _load_tuned_model(cand, work_dir, device)
    ocr_token_map = (
        _prepare_ocr_tokens(val_items + heldout_items, work_dir, processor.tokenizer, args.max_ocr_tokens)
        if use_ocr
        else None
    )

    bs = 16 if args.smoke else 32
    eval_result: dict[str, Any] = {
        "cand": cand,
        "grid": [rows, cols],
        "use_ocr": use_ocr,
        "exclude_kinds": list(spec.get("exclude_kinds") or []),
        "counts": {"val": len(val_items), "heldout": len(heldout_items)},
    }

    for split_name, split_items in (("val", val_items), ("heldout", heldout_items)):
        if not split_items:
            continue
        idx = [target_idx_map[it.id] for it in split_items]
        desc_np = desc_embs_all[idx]
        orig_np = anchor_embs_all[idx]
        tuned_np = _encode_split_embeddings(
            model,
            split_items,
            dataset_dir,
            rows=rows,
            cols=cols,
            ocr_token_map=ocr_token_map,
            use_ocr=use_ocr,
            max_ocr_tokens=args.max_ocr_tokens,
            device=device,
            batch_size=bs,
        )
        orig_rec = compute_retrieval_recall(orig_np, desc_np, ks=(1, 5))
        tuned_rec = compute_retrieval_recall(tuned_np, desc_np, ks=(1, 5))

        split_block: dict[str, Any] = {
            "retrieval_image_to_desc": {
                "original": orig_rec,
                "tuned": tuned_rec,
                "delta_R@1": tuned_rec["R@1"] - orig_rec["R@1"],
                "delta_R@5": tuned_rec["R@5"] - orig_rec["R@5"],
            }
        }
        if use_ocr:
            tuned_no_ocr_np = _encode_split_embeddings(
                model,
                split_items,
                dataset_dir,
                rows=rows,
                cols=cols,
                ocr_token_map=None,
                use_ocr=False,
                max_ocr_tokens=args.max_ocr_tokens,
                device=device,
                batch_size=bs,
            )
            split_block["retrieval_image_to_desc"]["tuned_no_ocr"] = compute_retrieval_recall(
                tuned_no_ocr_np, desc_np, ks=(1, 5)
            )

        if split_name == "heldout":
            repeats = 3 if args.smoke else 20
            split_block["probe_10shot_heldout_topics"] = run_fewshot_heldout_probes(
                split_items,
                orig_embs=orig_np,
                tuned_embs=tuned_np,
                topics=HELDOUT_TOPICS,
                shots=10,
                repeats=repeats,
            )

        eval_result[split_name] = split_block

    atomic_write_json(out_path, eval_result)
    print(f"[eval:{cand}] Wrote {out_path}", flush=True)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_path


# ---------------------------------------------------------------------------
# Stage 6: Export ONNX + Dynamic Int8 Quantization + Validation
# ---------------------------------------------------------------------------


def run_export_stage(args: argparse.Namespace, dataset_dir: Path, items: Sequence[ManifestItem], work_dir: Path) -> Path:
    cand = args.cand
    if cand not in CANDIDATE_SPECS:
        raise ValueError(f"Unknown --cand {cand!r}")
    spec = CANDIDATE_SPECS[cand]
    rows, cols, use_ocr = spec["rows"], spec["cols"], spec["use_ocr"]

    fp32_path = work_dir / f"{cand}_vision_fp32.onnx"
    q8_path = work_dir / f"{cand}_vision_quantized.onnx"
    metrics_path = work_dir / f"{cand}_export_metrics.json"

    if fp32_path.is_file() and q8_path.is_file() and metrics_path.is_file() and not args.force:
        print(f"[export:{cand}] Found {fp32_path} and {q8_path}; skipping.", flush=True)
        return q8_path

    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    cpu = torch.device("cpu")
    model, processor, _ = _load_tuned_model(cand, work_dir, cpu)
    model.config._attn_implementation = "eager"
    wrapper = OmniDebertaVisionOnnxWrapper(model, rows=rows, cols=cols).eval()

    # Dummy inputs use batch=2 with differing lengths so dynamo/torch.export never specializes batch=1
    seq_a = build_image_text_token_ids([500, 501, 502, 503, 504, 505], num_patches=rows * cols)
    seq_b = build_image_text_token_ids([500, 501, 502], num_patches=rows * cols)
    dummy_batch = collate_multimodal_batch(
        [
            torch.randn(3, rows * 16, cols * 16, dtype=torch.float32),
            torch.randn(3, rows * 16, cols * 16, dtype=torch.float32),
        ],
        [seq_a, seq_b],
    )
    dummy_ids = dummy_batch["input_ids"]
    dummy_mask = dummy_batch["attention_mask"]
    dummy_px = dummy_batch["pixel_values"]

    fp32_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_fp32 = fp32_path.with_suffix(".onnx.tmp")

    exported_ok = False
    if hasattr(torch, "export") and hasattr(torch.export, "Dim"):
        try:
            dim_batch = torch.export.Dim("batch", min=1, max=128)
            dim_len = torch.export.Dim("length", min=2, max=8192)
            torch.onnx.export(
                wrapper,
                (dummy_ids, dummy_mask, dummy_px),
                str(tmp_fp32),
                input_names=["input_ids", "attention_mask", "pixel_values"],
                output_names=["sentence_embedding"],
                dynamic_shapes={
                    "input_ids": {0: dim_batch, 1: dim_len},
                    "attention_mask": {0: dim_batch, 1: dim_len},
                    "pixel_values": {0: dim_batch},
                },
                opset_version=18,
                dynamo=True,
                external_data=False,
                do_constant_folding=True,
            )
            exported_ok = True
        except Exception as exc:
            print(f"[export:{cand}] dynamo ONNX export fallback to legacy ({exc})", flush=True)

    if not exported_ok:
        export_kwargs: dict[str, Any] = {
            "input_names": ["input_ids", "attention_mask", "pixel_values"],
            "output_names": ["sentence_embedding"],
            "dynamic_axes": {
                "input_ids": {0: "batch", 1: "length"},
                "attention_mask": {0: "batch", 1: "length"},
                "pixel_values": {0: "images"},
                "sentence_embedding": {0: "batch"},
            },
            "opset_version": 17,
            "do_constant_folding": True,
        }
        try:
            torch.onnx.export(
                wrapper,
                (dummy_ids, dummy_mask, dummy_px),
                str(tmp_fp32),
                dynamo=False,
                **export_kwargs,
            )
        except TypeError:
            torch.onnx.export(
                wrapper,
                (dummy_ids, dummy_mask, dummy_px),
                str(tmp_fp32),
                **export_kwargs,
            )

    # Ensure single self-contained ONNX file if onnx package is present
    try:
        import onnx

        proto = onnx.load(str(tmp_fp32), load_external_data=True)
        onnx.save_model(proto, str(fp32_path), save_as_external_data=False)
        tmp_fp32.unlink(missing_ok=True)
    except ImportError:
        os.replace(tmp_fp32, fp32_path)

    print(f"[export:{cand}] Exported fp32 ONNX -> {fp32_path} ({fp32_path.stat().st_size / 1e6:.1f} MB)", flush=True)

    # Validate on up to 50 val images (both variable OCR length and 0-OCR-token fallback).
    splits = partition_splits(items)
    val_items = splits["val"][:50]
    if not val_items:
        raise RuntimeError("No val items available for ONNX validation")
    ocr_token_map = (
        _prepare_ocr_tokens(val_items, work_dir, processor.tokenizer, args.max_ocr_tokens)
        if use_ocr
        else None
    )
    ref_vecs: list[np.ndarray] = []
    ort_inputs: list[dict[str, np.ndarray]] = []
    with torch.no_grad():
        for i, it in enumerate(val_items):
            px = preprocess_pil_image(Image.open(it.resolve_image_path(dataset_dir)), rows=rows, cols=cols)
            # Item 0 is image-only to check dynamic routing with 0 text tokens
            ocr_ids = None if (not use_ocr or i == 0) else ocr_token_map.get(it.id)
            seq = build_image_text_token_ids(ocr_ids, num_patches=rows * cols, max_ocr_tokens=args.max_ocr_tokens)
            inp = collate_multimodal_batch([px], [seq])
            t_vec = model(**inp).pooler_output[0].float().numpy()
            ref_vecs.append(t_vec / max(float(np.linalg.norm(t_vec)), 1e-12))
            ort_inputs.append({
                "input_ids": inp["input_ids"].numpy().astype(np.int64),
                "attention_mask": inp["attention_mask"].numpy().astype(np.int64),
                "pixel_values": inp["pixel_values"].numpy().astype(np.float32),
            })

    so = ort.SessionOptions()
    so.intra_op_num_threads = min(4, os.cpu_count() or 4)

    def cosines(path: Path) -> list[float]:
        sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        out = []
        for ref, ort_in in zip(ref_vecs, ort_inputs):
            v = sess.run(["sentence_embedding"], ort_in)[0][0]
            out.append(float(np.dot(ref, v / max(float(np.linalg.norm(v)), 1e-12))))
        del sess
        return out

    cos_fp32 = cosines(fp32_path)
    mean_fp32, min_fp32 = float(np.mean(cos_fp32)), float(np.min(cos_fp32))
    print(f"[export:{cand}] fp32 cosine vs torch: mean={mean_fp32:.5f} min={min_fp32:.5f}", flush=True)
    if mean_fp32 < 0.999:
        raise AssertionError(f"ONNX fp32 mean cosine {mean_fp32:.5f} < 0.999; check export graph!")

    # Try several dynamic-quantization settings; keep the most faithful one (ties -> smaller file).
    configs = [
        ("matmul_gemm_perchannel", ["MatMul", "Gemm"], True),
        ("matmul_gemm_gather_perchannel", ["MatMul", "Gemm", "Gather"], True),
        ("matmul_gemm_gather_pertensor", ["MatMul", "Gemm", "Gather"], False),
    ]
    stock_mb = 268.0  # stock vision_model_quantized.onnx
    trials = []
    best = None
    for name, ops, per_channel in configs:
        tmp_q8 = q8_path.with_name(f"{q8_path.stem}.{name}.onnx.tmp")
        try:
            quantize_dynamic(
                model_input=str(fp32_path),
                model_output=str(tmp_q8),
                weight_type=QuantType.QInt8,
                op_types_to_quantize=ops,
                per_channel=per_channel,
            )
            cq = cosines(tmp_q8)
        except Exception as e:  # a config the quantizer cannot handle is skipped, not fatal
            print(f"[export:{cand}] quant config {name} failed: {e}", flush=True)
            tmp_q8.unlink(missing_ok=True)
            continue
        size_mb = tmp_q8.stat().st_size / 1e6
        trial = {"name": name, "ops": ops, "per_channel": per_channel, "size_mb": size_mb,
                 "cos_mean": float(np.mean(cq)), "cos_min": float(np.min(cq))}
        trials.append(trial)
        print(f"[export:{cand}] quant {name}: {size_mb:.1f} MB, cos mean={trial['cos_mean']:.4f} min={trial['cos_min']:.4f}", flush=True)
        key = (round(trial["cos_mean"], 3), -size_mb)
        if best is None or key > best[0]:
            if best is not None:
                best[1].unlink(missing_ok=True)
            best = (key, tmp_q8, trial)
        else:
            tmp_q8.unlink(missing_ok=True)
    if best is None:
        raise RuntimeError("All quantization configs failed")
    os.replace(best[1], q8_path)
    chosen = best[2]
    print(
        f"[export:{cand}] chosen quantization {chosen['name']}: {chosen['size_mb']:.1f} MB "
        f"(stock ~{stock_mb:.0f} MB), cos mean={chosen['cos_mean']:.4f} min={chosen['cos_min']:.4f} -> {q8_path}",
        flush=True,
    )
    if chosen["cos_mean"] < 0.97:
        print(f"[export:{cand}] WARNING: quantized cosine {chosen['cos_mean']:.4f} < 0.97; judge by downstream F1", flush=True)

    export_metrics = {
        "cand": cand,
        "num_val_images": len(val_items),
        "pixel_values_shape": [1, 3, rows * 16, cols * 16],
        "fp32_size_bytes": fp32_path.stat().st_size,
        "quantized_size_bytes": q8_path.stat().st_size,
        "stock_quantized_size_mb_approx": stock_mb,
        "cosine_fp32_vs_torch": {"mean": mean_fp32, "min": min_fp32},
        "quant_trials": trials,
        "chosen_quantization": chosen,
    }
    atomic_write_json(metrics_path, export_metrics)

    return q8_path


# ---------------------------------------------------------------------------
# Kaggle bootstrap & CLI entrypoint
# ---------------------------------------------------------------------------


def _maybe_bootstrap_kaggle_deps() -> None:
    """Install missing runtime deps only inside a live Kaggle kernel, then restart the process.

    Versions are checked via package metadata (never by importing transformers), and after pip
    installs anything the script re-executes itself so no stale modules from the old install stay
    loaded (a mixed old/new transformers raised `cannot import name 'is_torchcodec_usable'`).
    """
    if not os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or os.environ.get("SIFT_BOOTSTRAPPED") == "1":
        return
    from importlib import metadata

    def installed(dist: str) -> str | None:
        try:
            return metadata.version(dist)
        except metadata.PackageNotFoundError:
            return None

    wants: list[str] = []
    tv = installed("transformers")
    try:
        from packaging import version as _v
        too_old = tv is None or _v.parse(tv) < _v.parse("5.21.0")
    except Exception:
        too_old = tv is None
    if too_old:
        wants.append("transformers>=5.21.0")
    for dist in ("accelerate", "sentencepiece", "onnx", "onnxruntime", "rapidocr-onnxruntime"):
        if installed(dist) is None:
            wants.append(dist)
    print(f"[bootstrap] transformers={tv}; installing: {wants or 'nothing'}", flush=True)
    if not wants:
        return
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *wants])
    os.environ["SIFT_BOOTSTRAPPED"] = "1"
    print("[bootstrap] restarting the script in a fresh process", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os.execv(sys.executable, [sys.executable, *sys.argv])


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="OmniDeBERTa-300M Sift Kaggle training pipeline")
    p.add_argument(
        "--stage",
        default="all",
        choices=["ocr", "describe", "targets", "prep", "train", "eval", "export", "all"],
        help="Pipeline stage to execute (default: all)",
    )
    p.add_argument("--data", default="auto", help="Dataset directory or manifest.jsonl (default: auto)")
    p.add_argument("--work", default="/kaggle/working", help="Working output directory")
    p.add_argument("--cand", default="c1", choices=list(CANDIDATE_SPECS), help="Candidate for train/eval/export")
    p.add_argument("--seed-work", default=None,
                   help="Directory (searched recursively) with desc.jsonl/targets.npz from an earlier run to reuse")
    p.add_argument("--cands", default="c1,c1r,c2,c2a,c3", help="Comma-separated candidates for --stage all")
    p.add_argument("--device", default="auto", help="Device: auto, cuda, cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true", help="Run tiny 32/16/16 1-epoch CPU/GPU smoke test")
    p.add_argument("--force", action="store_true", help="Overwrite saved stage outputs instead of resuming")

    # Stage 1 & 2 options
    p.add_argument("--ocr-engine", default="auto", choices=["auto", "rapidocr", "paddleocr"])
    p.add_argument("--vlm-model", default=DEFAULT_VLM_MODEL_ID)
    p.add_argument("--vlm-fallback", default=FALLBACK_VLM_MODEL_ID)
    p.add_argument("--vlm-batch-size", type=int, default=8)
    p.add_argument("--vlm-dtype", default="auto", choices=list(VLM_DTYPE_CHOICES),
                   help="auto: bfloat16 if the GPU natively supports it, else float32 (never float16 unless asked)")
    p.add_argument("--ocr-workers", type=int, default=4, help="CPU worker processes for OCR (1 = in-process)")
    p.add_argument("--describe-shard", default=None, help=argparse.SUPPRESS)  # internal: 'i/n' worker mode
    p.add_argument("--describe-limit", type=int, default=None)
    p.add_argument(
        "--describe-mode",
        default="vlm_all",
        choices=list(DESCRIBE_MODES),
        help="vlm_all: VLM describes every item (seed/known_text only as a hint); seed_first: use seed_description when present",
    )

    # Stage 4 training hyperparameters
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--micro-batch-size", type=int, default=0, help="0 = auto per GPU VRAM / candidate")
    p.add_argument("--lr-stem", type=float, default=1e-4)
    p.add_argument("--lr-experts", type=float, default=3e-5)
    p.add_argument("--anchor-weight", "--lambda", dest="anchor_weight", type=float, default=0.25)
    p.add_argument("--init-tau", type=float, default=0.05)
    p.add_argument("--target-tau", type=float, default=0.05)
    p.add_argument("--text-dropout", type=float, default=0.3)
    p.add_argument("--max-ocr-tokens", type=int, default=256)
    p.add_argument("--ckpt-minutes", type=float, default=30.0)
    p.add_argument(
        "--grad-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    return p


SEED_WORK_FILES = ("desc.jsonl", "targets.npz", "ocr.jsonl")


def seed_work_files(seed_dir: Path, work_dir: Path) -> list[str]:
    """Copy finished stage outputs (e.g. from an earlier Kaggle kernel mounted under /kaggle/input) into work_dir.

    Searches seed_dir recursively; never overwrites files already in work_dir.
    """
    copied = []
    for name in SEED_WORK_FILES:
        dst = work_dir / name
        if dst.exists():
            continue
        # Several sources may carry the same file (e.g. a partial desc.jsonl and a finished one): take the largest.
        hits = sorted(seed_dir.rglob(name), key=lambda q: (-q.stat().st_size, str(q))) if seed_dir.exists() else []
        if hits:
            shutil.copy2(hits[0], dst)
            copied.append(name)
            print(f"[sift_train] seeded {name} from {hits[0]}", flush=True)
    if not copied:
        print(f"[sift_train] --seed-work {seed_dir}: nothing copied", flush=True)
    return copied


def main(argv: Sequence[str] | None = None) -> int:
    _maybe_bootstrap_kaggle_deps()
    args = build_arg_parser().parse_args(argv)
    work_dir = Path(args.work)
    work_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir, manifest_path = resolve_dataset_dir(args.data)
    if getattr(args, "seed_work", None):
        seed_work_files(Path(args.seed_work), work_dir)
    items = get_active_items(manifest_path, smoke=args.smoke, seed=args.seed, work_dir=work_dir)
    print(f"[sift_train] dataset={dataset_dir} items={len(items)} work={work_dir} stage={args.stage}", flush=True)

    if args.stage == "ocr":
        run_ocr_stage(args, dataset_dir, items, work_dir)
    elif args.stage == "describe":
        run_describe_stage(args, dataset_dir, items, work_dir)
    elif args.stage == "targets":
        run_targets_stage(args, dataset_dir, items, work_dir)
    elif args.stage == "prep":
        # GPU stages that need no OCR (run while OCR is still being computed elsewhere)
        run_describe_stage(args, dataset_dir, items, work_dir)
        run_targets_stage(args, dataset_dir, items, work_dir)
    elif args.stage == "train":
        run_train_stage(args, dataset_dir, items, work_dir)
    elif args.stage == "eval":
        run_eval_stage(args, dataset_dir, items, work_dir)
    elif args.stage == "export":
        run_export_stage(args, dataset_dir, items, work_dir)
    elif args.stage == "all":
        cands = [c.strip() for c in args.cands.split(",") if c.strip()]
        for c in cands:
            if c not in CANDIDATE_SPECS:
                raise ValueError(f"Unknown candidate {c!r} in --cands")
        run_ocr_stage(args, dataset_dir, items, work_dir)
        run_describe_stage(args, dataset_dir, items, work_dir)
        run_targets_stage(args, dataset_dir, items, work_dir)
        summary: dict[str, Any] = {"cands": {}}
        for c in cands:
            args.cand = c
            run_train_stage(args, dataset_dir, items, work_dir)
            eval_path = run_eval_stage(args, dataset_dir, items, work_dir)
            run_export_stage(args, dataset_dir, items, work_dir)
            summary["cands"][c] = {
                "eval": json.loads(eval_path.read_text(encoding="utf-8")),
                "export": json.loads((work_dir / f"{c}_export_metrics.json").read_text(encoding="utf-8")),
            }
        atomic_write_json(work_dir / "summary.json", summary)
        print(f"[sift_train] All candidates complete -> {work_dir / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    DEFAULT_ARGS = ['--stage', 'all', '--cands', 'c1,c2', '--seed-work', '/kaggle/input']  # Kaggle script kernels get no CLI args
    raise SystemExit(main(sys.argv[1:] or DEFAULT_ARGS))
