"""Pure-Python CPU unit tests for sift_train.py (no model downloads or trust_remote_code)."""

from __future__ import annotations

import json
import math
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sift_train as st  # noqa: E402


# ---------------------------------------------------------------------------
# Reference 16x16 OmniDeberta get_positions_2d (for parity testing)
# ---------------------------------------------------------------------------


def reference_16x16_positions_2d(
    modality_ids: torch.Tensor,
    grid: int = 16,
    relative_2d_stride: int = 32,
) -> torch.Tensor:
    extra = relative_2d_stride - grid
    is_patch = (modality_ids == st.MODALITY_IMAGE).long()
    index = is_patch.cumsum(1) - is_patch
    finished = index // (grid * grid)
    row = torch.where(is_patch.bool(), (index % (grid * grid)) // grid, torch.zeros_like(index))
    shift = extra * ((grid - 1) * finished + row)
    return torch.arange(modality_ids.shape[1], device=modality_ids.device)[None] + shift


# ---------------------------------------------------------------------------
# Manifest loading, dataset resolution, splits, and held-out exclusion
# ---------------------------------------------------------------------------


def _write_manifest(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _sample_rows(
    n_train: int = 40,
    n_val: int = 20,
    n_heldout: int = 21,
) -> list[dict]:
    kinds = ("real", "rendered", "app_screen")
    rows: list[dict] = []
    for i in range(n_train):
        kind = kinds[i % len(kinds)]
        row: dict = {
            "id": f"tr_{i:04d}",
            "path": f"images/tr_{i:04d}.png",
            "split": "train",
            "kind": kind,
            "source": "rico" if kind == "app_screen" else ("commons" if kind == "real" else "synth"),
            "source_url": "https://example.org",
            "license": "CC BY 4.0",
            "tags": ["chat", "meme"] if i % 3 == 0 else ["tweet"],
            "known_text": f"hello {i}" if kind == "rendered" else None,
            "seed_description": (
                f"Rendered screen {i}"
                if kind == "rendered"
                else (f"App screen caption {i}" if kind == "app_screen" and i % 2 == 0 else None)
            ),
            "width": 1081,
            "height": 2402,
        }
        if kind == "app_screen":
            row["proprietary_content"] = True
        rows.append(row)
    for i in range(n_val):
        kind = kinds[i % len(kinds)]
        row = {
            "id": f"va_{i:04d}",
            "path": f"images/va_{i:04d}.png",
            "split": "val",
            "kind": kind,
            "source": "rico" if kind == "app_screen" else "commons",
            "source_url": "https://example.org",
            "license": "CC BY 4.0",
            "tags": ["animal"],
            "known_text": f"val {i}" if kind == "rendered" else None,
            "seed_description": f"Val screen {i}" if kind == "rendered" else None,
            "width": 512,
            "height": 512,
        }
        if kind == "app_screen":
            row["proprietary_content"] = True
        rows.append(row)
    for i in range(n_heldout):
        topic = st.HELDOUT_TOPICS[i % len(st.HELDOUT_TOPICS)]
        kind = kinds[i % len(kinds)]
        row = {
            "id": f"ho_{i:04d}",
            "path": f"images/ho_{i:04d}.png",
            "split": "heldout",
            "kind": kind,
            "source": "nasa" if topic == "space" else "off",
            "source_url": "https://example.org",
            "license": "CC0",
            "tags": [topic, "photo"],
            "known_text": f"ho {i}" if kind == "rendered" else None,
            "seed_description": f"Heldout screen {i}" if kind == "rendered" else None,
            "width": 640,
            "height": 480,
        }
        if kind == "app_screen":
            row["proprietary_content"] = True
        rows.append(row)
    return rows


def test_load_manifest_and_splits(tmp_path: Path) -> None:
    manifest = tmp_path / "dataset" / "manifest.jsonl"
    rows = _sample_rows(12, 6, 6)
    _write_manifest(manifest, rows)
    # Append a blank line to ensure loader ignores blanks
    with manifest.open("a", encoding="utf-8") as f:
        f.write("\n   \n")

    items = st.load_manifest(manifest)
    assert len(items) == 24
    assert items[0].resolve_image_path(manifest.parent) == tmp_path / "dataset" / "images/tr_0000.png"
    assert items[0].kind == "real" and items[0].proprietary_content is False
    assert items[1].kind == "rendered" and items[1].proprietary_content is False
    assert items[2].kind == "app_screen" and items[2].proprietary_content is True

    splits = st.partition_splits(items)
    assert len(splits["train"]) == 12
    assert len(splits["val"]) == 6
    assert len(splits["heldout"]) == 6
    assert {it.id for it in splits["train"]}.isdisjoint({it.id for it in splits["heldout"]})


def test_manifest_rejects_duplicates_bad_splits_and_bad_kinds(tmp_path: Path) -> None:
    m_dup = tmp_path / "dup.jsonl"
    row = _sample_rows(1, 0, 0)[0]
    _write_manifest(m_dup, [row, row])
    with pytest.raises(ValueError, match="Duplicate"):
        st.load_manifest(m_dup)

    m_bad_split = tmp_path / "bad_split.jsonl"
    bad = dict(row, split="test")
    _write_manifest(m_bad_split, [bad])
    with pytest.raises(ValueError, match="Invalid split"):
        st.load_manifest(m_bad_split)

    m_bad_kind = tmp_path / "bad_kind.jsonl"
    bad_kind = dict(row, kind="video")
    _write_manifest(m_bad_kind, [bad_kind])
    with pytest.raises(ValueError, match="Invalid kind"):
        st.load_manifest(m_bad_kind)


def test_heldout_topic_leak_in_train_is_rejected(tmp_path: Path) -> None:
    rows = _sample_rows(4, 2, 3)
    # Inject a secondary heldout tag on a train item
    rows[1]["tags"] = ["chat", "recipe"]
    manifest = tmp_path / "manifest.jsonl"
    _write_manifest(manifest, rows)
    items = st.load_manifest(manifest)
    with pytest.raises(ValueError, match="Split leakage"):
        st.partition_splits(items)


def test_resolve_dataset_dir_kaggle_discovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SIFT_DATA_DIR", raising=False)
    kaggle_root = tmp_path / "kaggle_input"
    ds_dir = kaggle_root / "sift-dataset-v1"
    _write_manifest(ds_dir / "manifest.jsonl", _sample_rows(2, 1, 1))

    resolved_dir, resolved_manifest = st.resolve_dataset_dir(
        "auto",
        kaggle_input_root=kaggle_root,
        local_fallback_root=tmp_path / "none",
    )
    assert resolved_dir == ds_dir.resolve()
    assert resolved_manifest == (ds_dir / "manifest.jsonl").resolve()

    # Ambiguous when a second dataset with manifest.jsonl exists
    ds2_dir = kaggle_root / "sift-dataset-v2"
    _write_manifest(ds2_dir / "manifest.jsonl", _sample_rows(2, 1, 1))
    with pytest.raises(RuntimeError, match="Multiple manifest.jsonl"):
        st.resolve_dataset_dir("auto", kaggle_input_root=kaggle_root, local_fallback_root=tmp_path / "none")

    # Explicit --data resolves cleanly
    d_exp, m_exp = st.resolve_dataset_dir(ds2_dir)
    assert d_exp == ds2_dir and m_exp == ds2_dir / "manifest.jsonl"


def test_select_smoke_items_counts_and_balance(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.jsonl"
    _write_manifest(manifest, _sample_rows(90, 36, 36))
    items = st.load_manifest(manifest)
    smoke = st.select_smoke_items(items, seed=7)
    splits = st.partition_splits(smoke)
    assert len(splits["train"]) == 32
    assert len(splits["val"]) == 16
    assert len(splits["heldout"]) == 16
    # Deterministic across calls
    smoke2 = st.select_smoke_items(items, seed=7)
    assert [it.id for it in smoke] == [it.id for it in smoke2]
    # All 3 heldout topics present
    ho_tags = {t for it in splits["heldout"] for t in it.tags}
    assert set(st.HELDOUT_TOPICS).issubset(ho_tags)
    # All 3 kinds drawn across train, val, and heldout
    for split_name in ("train", "val", "heldout"):
        kinds_present = {it.kind for it in splits[split_name]}
        assert kinds_present == {"real", "rendered", "app_screen"}


def test_c1r_candidate_spec_and_train_filtering(tmp_path: Path) -> None:
    args = st.build_arg_parser().parse_args([])
    assert args.cands == "c1,c1r,c2,c2a,c3"
    assert args.target_tau == 0.05 and args.anchor_weight == 0.25
    assert args.describe_mode == "vlm_all"
    assert st.CANDIDATE_SPECS["c1r"] == {
        "rows": 16,
        "cols": 16,
        "use_ocr": False,
        "exclude_kinds": ["app_screen"],
    }

    manifest = tmp_path / "manifest.jsonl"
    _write_manifest(manifest, _sample_rows(12, 6, 6))
    items = st.load_manifest(manifest)
    splits = st.partition_splits(items)

    tr_c1 = st.filter_train_items_for_candidate(splits["train"], "c1")
    tr_c1r = st.filter_train_items_for_candidate(splits["train"], "c1r")
    assert len(tr_c1) == 12
    assert {it.kind for it in tr_c1} == {"real", "rendered", "app_screen"}
    assert len(tr_c1r) == 8
    assert {it.kind for it in tr_c1r} == {"real", "rendered"}
    # Val and heldout remain untouched for comparability
    assert {it.kind for it in splits["val"]} == {"real", "rendered", "app_screen"}
    assert {it.kind for it in splits["heldout"]} == {"real", "rendered", "app_screen"}


# ---------------------------------------------------------------------------
# Soft-target overlap-aware contrastive + anchor loss & GradCache math
# ---------------------------------------------------------------------------


def test_overlap_contrastive_anchor_loss_exact_formula() -> None:
    torch.manual_seed(0)
    img = torch.randn(4, 8, requires_grad=True)
    desc = torch.randn(4, 8)
    anchor = torch.randn(4, 8)
    logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.05)))

    loss, stats = st.compute_overlap_contrastive_anchor_loss(
        img, desc, anchor, logit_scale, target_tau=0.02, anchor_weight=0.5
    )

    # Independent manual reference calculation
    img_n = F.normalize(img.detach(), dim=-1)
    desc_n = F.normalize(desc, dim=-1)
    anch_n = F.normalize(anchor, dim=-1)
    s = (img_n @ desc_n.T) * (1.0 / 0.05)
    p_row = F.softmax((desc_n @ desc_n.T) / 0.02, dim=1)
    p_col = F.softmax((desc_n @ desc_n.T).T / 0.02, dim=1)
    kl_row = (p_row * (p_row.log() - F.log_softmax(s, dim=1))).sum(dim=1).mean()
    kl_col = (p_col * (p_col.log() - F.log_softmax(s.T, dim=1))).sum(dim=1).mean()
    anch_ref = (1.0 - (img_n * anch_n).sum(dim=-1)).mean()
    expected = 0.5 * (kl_row + kl_col) + 0.5 * anch_ref

    assert torch.allclose(loss.detach(), expected, atol=1e-6)
    assert math.isclose(stats["tau"], 0.05, rel_tol=1e-5)

    loss.backward()
    assert img.grad is not None and torch.isfinite(img.grad).all()
    assert logit_scale.grad is not None and torch.isfinite(logit_scale.grad).all()


def test_overlap_soft_target_respects_identical_descriptions() -> None:
    # Items 0 and 1 share an identical description; item 2 is orthogonal.
    d0 = torch.tensor([1.0, 0.0, 0.0, 0.0])
    d1 = torch.tensor([1.0, 0.0, 0.0, 0.0])
    d2 = torch.tensor([0.0, 1.0, 0.0, 0.0])
    desc = torch.stack([d0, d1, d2])
    img = desc.clone()
    anchor = desc.clone()
    logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.05)))

    # When img matches desc (and anchor), anchor loss = 0 and soft targets give ~0.5 mass to both 0 and 1
    loss_matched, stats = st.compute_overlap_contrastive_anchor_loss(
        img, desc, anchor, logit_scale, target_tau=0.02, anchor_weight=0.5
    )
    assert stats["anchor"] < 1e-6
    # Because cos(d0, d1)=1 and cos(d0, d2)=0, P[0,0]==P[0,1]~0.5; S[0,0]==S[0,1] -> very small KL
    assert stats["contrastive"] < 0.01
    assert loss_matched.item() < 0.01


def test_gradcache_matches_full_batch_gradients() -> None:
    torch.manual_seed(11)
    n, d_in, d_out = 10, 12, 8
    x = torch.randn(n, d_in)
    desc = torch.randn(n, d_out)
    anchor = torch.randn(n, d_out)

    def make_model():
        torch.manual_seed(99)
        net = nn.Sequential(nn.Linear(d_in, 16), nn.GELU(), nn.Linear(16, d_out))
        ls = nn.Parameter(torch.tensor(math.log(1.0 / 0.05)))
        return net, ls

    class MockScaler:
        def __init__(self, scale_val: float = 64.0):
            self.scale_val = scale_val

        def scale(self, t: torch.Tensor) -> torch.Tensor:
            return t * self.scale_val

    net_full, ls_full = make_model()
    net_gc, ls_gc = make_model()

    # 1) Single-pass full batch
    st.gradcache_step(
        lambda s, e: F.normalize(net_full(x[s:e]), dim=-1),
        batch_size=n,
        micro_batch_size=n,
        desc_embs=desc,
        anchor_embs=anchor,
        logit_scale=ls_full,
        target_tau=0.02,
        anchor_weight=0.5,
        scaler=None,
    )

    # 2) Two-pass GradCache with uneven micro-batches (4, 4, 2) + mock GradScaler
    scaler = MockScaler(64.0)
    st.gradcache_step(
        lambda s, e: F.normalize(net_gc(x[s:e]), dim=-1),
        batch_size=n,
        micro_batch_size=4,
        desc_embs=desc,
        anchor_embs=anchor,
        logit_scale=ls_gc,
        target_tau=0.02,
        anchor_weight=0.5,
        scaler=scaler,
    )

    # Unscale mock-scaled grads and compare every parameter gradient
    assert torch.allclose(ls_full.grad, ls_gc.grad / 64.0, atol=1e-5)
    for p_full, p_gc in zip(net_full.parameters(), net_gc.parameters()):
        assert torch.allclose(p_full.grad, p_gc.grad / 64.0, atol=1e-5)


# ---------------------------------------------------------------------------
# Grid positions, interpolation, freezing, and multimodal layout
# ---------------------------------------------------------------------------


def test_compute_positions_2d_matches_original_16x16() -> None:
    # 1) Single 16x16 image + OCR text + right padding
    seq_img_text = [1, 128009, 128001] + [128011] * 256 + [128002, 500, 501, 2, 0, 0]
    # 2) Pure text sequence (no image)
    seq_text = [1, 128009, 100, 101, 102, 2] + [0] * (len(seq_img_text) - 6)
    # 3) Two images back-to-back? Make length match max
    mod = torch.zeros((2, len(seq_img_text)), dtype=torch.long)
    mod[0, 3 : 3 + 256] = st.MODALITY_IMAGE

    got = st.compute_positions_2d(mod, rows=16, cols=16, relative_2d_stride=32)
    ref = reference_16x16_positions_2d(mod, grid=16, relative_2d_stride=32)
    assert torch.equal(got, ref)

    # Multi-image sequence parity
    two_img_len = 3 + 256 + 2 + 256 + 2
    mod2 = torch.zeros((1, two_img_len), dtype=torch.long)
    mod2[0, 3 : 3 + 256] = st.MODALITY_IMAGE
    mod2[0, 3 + 256 + 2 : 3 + 256 + 2 + 256] = st.MODALITY_IMAGE
    assert torch.equal(
        st.compute_positions_2d(mod2, rows=16, cols=16, relative_2d_stride=32),
        reference_16x16_positions_2d(mod2, grid=16, relative_2d_stride=32),
    )


def test_compute_positions_2d_36x16_and_validation() -> None:
    rows, cols, stride = 36, 16, 32
    n_patches = rows * cols  # 576
    seq_len = 3 + n_patches + 1 + 4 + 1
    mod = torch.zeros((1, seq_len), dtype=torch.long)
    mod[0, 3 : 3 + n_patches] = st.MODALITY_IMAGE

    pos = st.compute_positions_2d(mod, rows=rows, cols=cols, relative_2d_stride=stride)[0]
    # Prefix tokens 0, 1, 2
    assert pos[:3].tolist() == [0, 1, 2]
    # Patch (r, c) sits at 3 + r * stride + c
    for r in (0, 1, 17, 35):
        for c in (0, 5, 15):
            assert int(pos[3 + r * cols + c]) == 3 + r * stride + c
    # EOI and trailing text tokens continue strictly after last patch (35, 15) -> 3 + 35*32 + 16
    last_patch_pos = int(pos[3 + n_patches - 1])
    assert int(pos[3 + n_patches]) == last_patch_pos + 1
    assert pos[3 + n_patches :].tolist() == [last_patch_pos + 1 + i for i in range(6)]

    with pytest.raises(ValueError, match="relative_2d_stride"):
        st.compute_positions_2d(mod, rows=16, cols=40, relative_2d_stride=32)


def test_interpolate_1d_table() -> None:
    t = torch.arange(16 * 4, dtype=torch.float32).reshape(16, 4)
    assert torch.equal(st.interpolate_1d_table(t, 16), t)
    t36 = st.interpolate_1d_table(t, 36)
    assert t36.shape == (36, 4)
    # align_corners=True preserves exact endpoints and monotonicity
    assert torch.allclose(t36[0], t[0])
    assert torch.allclose(t36[-1], t[-1])
    assert (t36[1:] > t36[:-1]).all()


# ---------------------------------------------------------------------------
# Synthetic OmniDeberta-like module for freezing, grid override, & ONNX wrapper
# ---------------------------------------------------------------------------


class _DummyStem(nn.Module):
    def __init__(self, hidden: int = 16, grid: int = 16, patch: int = 16):
        super().__init__()
        self.patch_size = patch
        self.grid = grid
        self.patch_proj = nn.Linear(3 * patch * patch, hidden, bias=False)
        self.row_embeddings = nn.Embedding(grid, hidden)
        self.column_embeddings = nn.Embedding(grid, hidden)
        self.layer_norm = nn.LayerNorm(hidden, eps=1e-7)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        b, c = pixel_values.shape[:2]
        g, p = self.grid, self.patch_size
        x = pixel_values.reshape(b, c, g, p, g, p).permute(0, 2, 4, 3, 5, 1)
        x = self.patch_proj(x.reshape(b, g * g, p * p * c))
        idx = torch.arange(g, device=x.device)
        pos = self.row_embeddings(idx)[:, None, :] + self.column_embeddings(idx)[None, :, :]
        return self.layer_norm(x + pos.reshape(1, g * g, -1))


class _DummyEmbeddings(nn.Module):
    def __init__(self, hidden: int = 16):
        super().__init__()
        self.word_embeddings = nn.Embedding(128020, hidden, padding_idx=0)
        self.position_embeddings = None
        self.embed_proj = None
        self.LayerNorm = nn.LayerNorm(hidden, eps=1e-7)
        self.image_stem = _DummyStem(hidden=hidden)
        self.modality_embeddings = nn.Embedding(3, hidden)


class _DummyAttention(nn.Module):
    def __init__(self, hidden: int = 16):
        super().__init__()
        self.q = nn.Linear(hidden, hidden)

    def forward(self, x: torch.Tensor, attn_mask=None, rel_pos=None, rel_emb=None) -> torch.Tensor:
        return torch.tanh(self.q(x))


class _DummyFFN(nn.Module):
    def __init__(self, hidden: int = 16):
        super().__init__()
        self.dense = nn.Linear(hidden, hidden)

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None) -> torch.Tensor:
        y = F.gelu(self.dense(x))
        return y + residual if residual is not None else y


class _DummyLayer(nn.Module):
    def __init__(self, hidden: int = 16):
        super().__init__()
        self.attention = _DummyAttention(hidden)
        self.intermediate = _DummyFFN(hidden)
        self.output = _DummyFFN(hidden)
        self.image_intermediate = _DummyFFN(hidden)
        self.image_output = _DummyFFN(hidden)
        self.audio_intermediate = _DummyFFN(hidden)
        self.audio_output = _DummyFFN(hidden)


class _DummyEncoder(nn.Module):
    def __init__(self, hidden: int = 16):
        super().__init__()
        self.layer = nn.ModuleList([_DummyLayer(hidden), _DummyLayer(hidden)])
        self.position_buckets = 16
        self.max_relative_positions = 256
        self.relative_2d_layers = {1}

    def get_rel_embedding(self):
        return None


class _DummyOmniModel(nn.Module):
    def __init__(self, hidden: int = 16):
        super().__init__()
        self.config = SimpleNamespace(
            patch_size=16,
            image_size=256,
            relative_2d_stride=32,
            relative_2d_layers=[1],
            image_token_id=st.IMAGE_TOKEN_ID,
            embed_token_id=st.EMBED_TOKEN_ID,
            expert_routed_token_ids=list(st.EXPERT_ROUTED_TOKEN_IDS),
        )
        self.embeddings = _DummyEmbeddings(hidden)
        self.encoder = _DummyEncoder(hidden)
        self.pooler = nn.Linear(hidden, hidden)

    def get_positions_2d(self, modality_ids: torch.Tensor) -> torch.Tensor:
        return reference_16x16_positions_2d(modality_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor | None = None,
    ) -> SimpleNamespace:
        mod = torch.zeros_like(input_ids)
        mod = mod.masked_fill(input_ids == self.config.image_token_id, st.MODALITY_IMAGE)
        h = self.embeddings.LayerNorm(self.embeddings.word_embeddings(input_ids))
        if pixel_values is not None:
            patches = self.embeddings.image_stem(pixel_values).reshape(-1, h.shape[-1])
            h = h.masked_scatter((mod == st.MODALITY_IMAGE)[..., None], patches)
        h = h + self.embeddings.modality_embeddings(mod)
        h = h * attention_mask[..., None].float()

        # Reference expert routing via argsort/bincount/split
        has_img = (mod == st.MODALITY_IMAGE).any(1)
        med = torch.where(has_img, st.MODALITY_IMAGE, st.MODALITY_TEXT)
        routed = torch.tensor(self.config.expert_routed_token_ids, dtype=torch.long)
        special = (mod == st.MODALITY_TEXT) & torch.isin(input_ids, routed)
        exp_ids = torch.where(special, med[:, None], mod).reshape(-1)
        order = torch.argsort(exp_ids, stable=True)
        inv = torch.empty_like(order).scatter_(0, order, torch.arange(order.numel()))
        counts = torch.bincount(exp_ids, minlength=3).tolist()

        for layer in self.encoder.layer:
            att = layer.attention(h)
            shape = att.shape
            groups = att.reshape(-1, shape[-1])[order].split(counts)
            outs = [
                layer.output(layer.intermediate(groups[0]), groups[0]),
                layer.image_output(layer.image_intermediate(groups[1]), groups[1]),
                layer.audio_output(layer.audio_intermediate(groups[2]), groups[2]),
            ]
            h = torch.cat(outs)[inv].view(shape)

        pool_pos = (input_ids == self.config.embed_token_id).int().argmax(1)
        rows = torch.arange(h.shape[0])
        pooled = F.normalize(self.pooler(h[rows, pool_pos]).float(), dim=-1)
        return SimpleNamespace(pooler_output=pooled)


def test_grid_override_freezing_and_bit_identical_text() -> None:
    torch.manual_seed(3)
    model = _DummyOmniModel(hidden=16)

    text_ids = torch.tensor([[1, st.EMBED_TOKEN_ID, 20, 21, 22, 2], [1, st.EMBED_TOKEN_ID, 30, 2, 0, 0]])
    text_mask = (text_ids != 0).long()
    with torch.no_grad():
        ref_text_out = model(text_ids, text_mask, pixel_values=None).pooler_output.clone()

    st.apply_grid_override(model, rows=36, cols=16)
    assert model.embeddings.image_stem.row_embeddings.num_embeddings == 36
    assert model.embeddings.image_stem.column_embeddings.num_embeddings == 16

    stem_params, expert_params = st.configure_trainable_parameters(model)
    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
    assert any("row_embeddings" in n for n in trainable_names)
    assert all(
        n.startswith("embeddings.image_stem.") or ".image_intermediate." in n or ".image_output." in n
        for n in trainable_names
    )
    assert not any("word_embeddings" in n or "attention" in n or "pooler" in n for n in trainable_names)
    assert not any(".intermediate." in n or ".output." in n or "audio_" in n for n in trainable_names)

    # Simulate an optimizer step on trainable parameters
    opt = torch.optim.AdamW([{"params": stem_params, "lr": 1e-3}, {"params": expert_params, "lr": 1e-3}])
    seq = st.build_image_text_token_ids([20, 21], num_patches=36 * 16)
    batch = st.collate_multimodal_batch([torch.randn(3, 576, 256)], [seq])
    out = model(**batch).pooler_output
    (out.sum()).backward()
    opt.step()

    with torch.no_grad():
        post_text_out = model(text_ids, text_mask, pixel_values=None).pooler_output
    assert torch.equal(post_text_out, ref_text_out)

    # Trainable state extraction and reload round-trip
    saved = st.extract_trainable_state_dict(model)
    model2 = _DummyOmniModel(hidden=16)
    st.apply_grid_override(model2, rows=36, cols=16)
    st.load_trainable_state_dict(model2, saved)
    for k, v in saved.items():
        assert torch.equal(dict(model2.named_parameters())[k].data, v)


def test_onnx_wrapper_routing_parity_zero_and_variable_text() -> None:
    torch.manual_seed(5)
    model = _DummyOmniModel(hidden=16).eval()
    st.apply_grid_override(model, rows=4, cols=4)
    wrapper = st.OmniDebertaVisionOnnxWrapper(model, rows=4, cols=4).eval()

    # Case 1: Image-only (0 OCR tokens -> N_txt == 0!)
    seq_only = st.build_image_text_token_ids(None, num_patches=16)
    b1 = st.collate_multimodal_batch([torch.randn(3, 64, 64)], [seq_only])
    with torch.no_grad():
        ref1 = model(**b1).pooler_output
        got1 = wrapper(b1["input_ids"], b1["attention_mask"], b1["pixel_values"])
    assert torch.allclose(got1, ref1, atol=1e-6)

    # Case 2: Batch=2 with different OCR lengths and right padding
    seq_a = st.build_image_text_token_ids([20, 21, 22, 23], num_patches=16)
    seq_b = st.build_image_text_token_ids([30], num_patches=16)
    b2 = st.collate_multimodal_batch([torch.randn(3, 64, 64), torch.randn(3, 64, 64)], [seq_a, seq_b])
    with torch.no_grad():
        ref2 = model(**b2).pooler_output
        got2 = wrapper(b2["input_ids"], b2["attention_mask"], b2["pixel_values"])
    assert torch.allclose(got2, ref2, atol=1e-6)


# ---------------------------------------------------------------------------
# Preprocessing, retrieval metrics, and 10-shot logreg probe
# ---------------------------------------------------------------------------


def test_image_preprocessing_and_sequence_layout() -> None:
    img = Image.new("RGB", (400, 900), color=(255, 0, 128))
    px16 = st.preprocess_pil_image(img, rows=16, cols=16)
    assert px16.shape == (3, 256, 256)
    assert px16.min() >= -1.01 and px16.max() <= 1.01

    px36 = st.preprocess_pil_image(img, rows=36, cols=16)
    assert px36.shape == (3, 576, 256)

    seq = st.build_image_text_token_ids(list(range(10, 400)), num_patches=576, max_ocr_tokens=256)
    assert seq[:3] == [1, 128009, 128001]
    assert seq[3 : 3 + 576] == [128011] * 576
    assert seq[3 + 576] == 128002
    assert seq[-1] == 2
    assert len(seq) == 3 + 576 + 1 + 256 + 1


def test_retrieval_and_fewshot_probe_eval() -> None:
    rng = np.random.default_rng(123)
    items = [
        st.ManifestItem(
            id=f"ho_{i}",
            path=f"images/ho_{i}.png",
            split="heldout",
            kind="real",
            source="src",
            source_url="",
            license="CC0",
            tags=(st.HELDOUT_TOPICS[i % 3],),
            known_text=None,
            seed_description=None,
            width=256,
            height=256,
        )
        for i in range(60)
    ]

    # Retrieval R@1 / R@5 check
    eye = np.eye(10, dtype=np.float32)
    rec = st.compute_retrieval_recall(eye, eye, ks=(1, 5))
    assert rec["R@1"] == 1.0 and rec["R@5"] == 1.0

    # Original embeddings = random noise; Tuned embeddings = separable per heldout topic
    orig = rng.normal(size=(60, 16)).astype(np.float32)
    orig /= np.linalg.norm(orig, axis=1, keepdims=True)
    tuned = rng.normal(scale=0.1, size=(60, 16)).astype(np.float32)
    for i in range(60):
        tuned[i, i % 3] += 2.0
    tuned /= np.linalg.norm(tuned, axis=1, keepdims=True)

    probe = st.run_fewshot_heldout_probes(items, orig, tuned, shots=10, repeats=5)
    assert probe["macro_tuned_f1"] > 0.9
    assert probe["macro_delta_f1"] > 0.3
    for topic in st.HELDOUT_TOPICS:
        assert probe["per_topic"][topic]["k_shots"] == 10
        assert probe["per_topic"][topic]["tuned_f1_mean"] > 0.9


def test_ocr_and_describe_rendered_resume_and_clean(tmp_path: Path) -> None:
    assert (
        st.clean_vlm_description("<think>reasoning here\nmore</think>\n  A chat   screen.  ")
        == "A chat screen."
    )

    ds_dir = tmp_path / "ds"
    work_dir = tmp_path / "work"
    rows = [r for r in _sample_rows(6, 2, 0) if r["kind"] == "rendered"]
    manifest = ds_dir / "manifest.jsonl"
    _write_manifest(manifest, rows)
    items = st.load_manifest(manifest)

    args = st.build_arg_parser().parse_args(
        [
            "--stage", "all", "--cands", "c1,c2,c3", "--smoke", "--describe-limit", "2", "--lambda", "0.5",
            "--describe-mode", "seed_first",
        ]
    )
    assert args.smoke is True
    assert args.anchor_weight == 0.5

    ocr_path = st.run_ocr_stage(args, ds_dir, items[:2], work_dir)
    ocr_map1 = st.load_jsonl_map(ocr_path)
    assert set(ocr_map1) == {it.id for it in items[:2]}
    assert ocr_map1[items[0].id]["ocr_text"] == items[0].known_text

    # Re-run on full list: already-saved items stay once, only remaining appended
    st.run_ocr_stage(args, ds_dir, items, work_dir)
    ocr_lines = [ln for ln in ocr_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(ocr_lines) == len(items)

    desc_path = st.run_describe_stage(args, ds_dir, items, work_dir)
    desc_map = st.load_jsonl_map(desc_path)
    assert set(desc_map) == {it.id for it in items}
    assert desc_map[items[0].id]["description"] == items[0].seed_description
    assert desc_map[items[0].id]["source"] == "seed_description"


def test_ocr_and_describe_routing_across_kinds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ds_dir = tmp_path / "ds"
    work_dir = tmp_path / "work"
    rows = [
        {
            "id": "r_real",
            "path": "images/r_real.png",
            "split": "train",
            "kind": "real",
            "source": "commons",
            "source_url": "https://example.org",
            "license": "CC0",
            "tags": ["animal"],
            "known_text": None,
            "seed_description": None,
            "width": 64,
            "height": 64,
        },
        {
            "id": "r_rend",
            "path": "images/r_rend.png",
            "split": "train",
            "kind": "rendered",
            "source": "synth",
            "source_url": "https://example.org",
            "license": "CC0",
            "tags": ["chat"],
            "known_text": "rendered known text",
            "seed_description": "Rendered chat screen.",
            "width": 64,
            "height": 64,
        },
        {
            "id": "r_app_cap",
            "path": "images/r_app_cap.png",
            "split": "train",
            "kind": "app_screen",
            "source": "screen2words",
            "source_url": "https://example.org",
            "license": "CC BY 4.0",
            "tags": ["music"],
            "known_text": None,
            "seed_description": "Music player app screen.",
            "proprietary_content": True,
            "width": 64,
            "height": 64,
        },
        {
            "id": "r_app_nocap",
            "path": "images/r_app_nocap.png",
            "split": "val",
            "kind": "app_screen",
            "source": "rico",
            "source_url": "https://example.org",
            "license": "CC BY 4.0",
            "tags": ["settings"],
            "known_text": None,
            "seed_description": None,
            "proprietary_content": True,
            "width": 64,
            "height": 64,
        },
        {
            "id": "r_app_known",
            "path": "images/r_app_known.png",
            "split": "val",
            "kind": "app_screen",
            "source": "rico",
            "source_url": "https://example.org",
            "license": "CC BY 4.0",
            "tags": ["settings"],
            "known_text": "prefilled app text",
            "seed_description": "   ",
            "proprietary_content": True,
            "width": 64,
            "height": 64,
        },
    ]
    (ds_dir / "images").mkdir(parents=True, exist_ok=True)
    for r in rows:
        Image.new("RGB", (64, 64), color=(128, 128, 128)).save(ds_dir / r["path"])

    manifest = ds_dir / "manifest.jsonl"
    _write_manifest(manifest, rows)
    items = st.load_manifest(manifest)

    ocr_called: list[str] = []

    def fake_ocr_engine(pref: str):
        def fn(p: Path) -> str:
            ocr_called.append(p.stem)
            return f"ocr:{p.stem}"
        return "mock_ocr", fn

    monkeypatch.setattr(st, "_build_ocr_engine", fake_ocr_engine)

    args = st.build_arg_parser().parse_args(
        ["--stage", "all", "--device", "cpu", "--describe-mode", "seed_first", "--ocr-workers", "1",
         "--vlm-model", "mock/vlm"]
    )
    ocr_path = st.run_ocr_stage(args, ds_dir, items, work_dir)
    ocr_map = st.load_jsonl_map(ocr_path)
    assert set(ocr_called) == {"r_real", "r_app_cap", "r_app_nocap"}
    assert ocr_map["r_rend"] == {"id": "r_rend", "ocr_text": "rendered known text", "source": "known_text"}
    assert ocr_map["r_app_known"] == {"id": "r_app_known", "ocr_text": "prefilled app text", "source": "known_text"}
    assert ocr_map["r_app_cap"] == {"id": "r_app_cap", "ocr_text": "ocr:r_app_cap", "source": "mock_ocr"}
    assert ocr_map["r_real"] == {"id": "r_real", "ocr_text": "ocr:r_real", "source": "mock_ocr"}

    vlm_called_count = 0

    def fake_load_vlm(model_id: str, device: torch.device, dtype_arg: str = "auto"):
        return object(), object()

    def fake_describe_batch(model, processor, imgs, prompt: str, max_new_tokens: int = 160):
        nonlocal vlm_called_count
        vlm_called_count += len(imgs)
        return [f"vlm desc number {i} of a screen" for i in range(len(imgs))]

    monkeypatch.setattr(st, "_load_vlm_and_processor", fake_load_vlm)
    monkeypatch.setattr(st, "_describe_batch_vlm", fake_describe_batch)

    desc_path = st.run_describe_stage(args, ds_dir, items, work_dir)
    desc_map = st.load_jsonl_map(desc_path)
    # Only r_real, r_app_nocap, and r_app_known (whitespace seed_description) should hit VLM
    assert vlm_called_count == 3
    assert desc_map["r_rend"] == {"id": "r_rend", "description": "Rendered chat screen.", "source": "seed_description"}  # seed_first
    assert desc_map["r_app_cap"] == {"id": "r_app_cap", "description": "Music player app screen.", "source": "seed_description"}
    assert desc_map["r_real"]["source"] == "mock/vlm"
    assert desc_map["r_app_nocap"]["source"] == "mock/vlm"
    assert desc_map["r_app_known"]["source"] == "mock/vlm"


def test_c1r_train_stage_excludes_app_screen_only_from_train(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds_dir = tmp_path / "ds"
    work_dir = tmp_path / "work"
    (ds_dir / "images").mkdir(parents=True, exist_ok=True)

    rows = _sample_rows(6, 3, 0)  # 2 real, 2 rendered, 2 app_screen in train; 1 each in val
    for r in rows:
        Image.new("RGB", (64, 64), color=(100, 150, 200)).save(ds_dir / r["path"])
    manifest = ds_dir / "manifest.jsonl"
    _write_manifest(manifest, rows)
    items = st.load_manifest(manifest)

    rng = np.random.default_rng(0)
    ids = [it.id for it in items]
    st.save_targets_npz(
        work_dir / "targets.npz",
        ids,
        rng.normal(size=(len(ids), 16)).astype(np.float32),
        rng.normal(size=(len(ids), 16)).astype(np.float32),
    )

    class DummyTok:
        embed_token = ""

        def __call__(self, texts, padding=True, truncation=True, max_length=512, return_tensors="pt"):
            b = len(texts)
            ids_t = torch.tensor([[1, st.EMBED_TOKEN_ID, 20, 21, 2]] * b, dtype=torch.long)
            mask_t = torch.ones_like(ids_t)
            return {"input_ids": ids_t, "attention_mask": mask_t}

    def fake_load_omni(dtype=torch.float32, device=None, attn_implementation=None):
        return _DummyOmniModel(hidden=16), SimpleNamespace(tokenizer=DummyTok(), embed_token="")

    monkeypatch.setattr(st, "load_omni_model_and_processor", fake_load_omni)

    seen_train_ids: list[str] = []
    orig_encode = st.encode_items_batch

    def spy_encode(model, batch_items, *a, **kw):
        if torch.is_grad_enabled():
            seen_train_ids.extend(it.id for it in batch_items)
        return orig_encode(model, batch_items, *a, **kw)

    monkeypatch.setattr(st, "encode_items_batch", spy_encode)

    args = st.build_arg_parser().parse_args(
        ["--stage", "train", "--cand", "c1r", "--epochs", "1", "--batch-size", "4", "--device", "cpu"]
    )
    final_path = st.run_train_stage(args, ds_dir, items, work_dir)
    assert final_path.is_file()
    metrics = json.loads((work_dir / "c1r" / "train_metrics.json").read_text(encoding="utf-8"))
    assert metrics["cand"] == "c1r"
    assert metrics["exclude_kinds"] == ["app_screen"]
    assert metrics["num_train_items"] == 4  # 6 train items minus 2 app_screen items
    # Verify no app_screen IDs were passed to training forward passes
    kind_by_id = {it.id: it.kind for it in items}
    assert seen_train_ids
    assert all(kind_by_id[item_id] != "app_screen" for item_id in seen_train_ids)

    # Eval works identically for c1r and includes all val items (with app_screen)
    eval_path = st.run_eval_stage(args, ds_dir, items, work_dir)
    eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
    assert eval_data["cand"] == "c1r"
    assert eval_data["exclude_kinds"] == ["app_screen"]
    assert eval_data["counts"]["val"] == 3


def test_targets_npz_roundtrip_and_kaggle_template(tmp_path: Path) -> None:
    p = tmp_path / "targets.npz"
    ids = ["a", "b", "c"]
    d = np.random.default_rng(1).normal(size=(3, 768)).astype(np.float32)
    a = np.random.default_rng(2).normal(size=(3, 768)).astype(np.float32)
    st.save_targets_npz(p, ids, d, a)
    idx_map, d2, a2 = st.load_targets_npz(p)
    assert idx_map == {"a": 0, "b": 1, "c": 2}
    assert np.allclose(d, d2) and np.allclose(a, a2)

    tmpl = Path(__file__).resolve().parent / "kernel-metadata.json.template"
    meta = json.loads(tmpl.read_text(encoding="utf-8"))
    assert meta["kernel_type"] == "script"
    assert meta["enable_gpu"] is True
    assert meta["enable_internet"] is True
    assert isinstance(meta["dataset_sources"], list) and len(meta["dataset_sources"]) >= 1


# ---------------------------------------------------------------------------
# Round 3: A (heldout tags), B (vlm_all), C (stats), D (best ckpt), G (LoRA)
# ---------------------------------------------------------------------------


def test_heldout_topics_match_dataset_config() -> None:
    import ast

    cfg = Path(__file__).resolve().parents[1] / "config.py"
    tree = ast.parse(cfg.read_text(encoding="utf-8"))
    heldout = None
    for node in tree.body:
        target = None
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target, value = node.target.id, node.value
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            target, value = node.targets[0].id, node.value
        if target == "HELDOUT_TAGS":
            heldout = ast.literal_eval(value.args[0])
    assert heldout is not None
    assert set(st.HELDOUT_TOPICS) == set(heldout) == {"recipe", "space", "shopping"}


def test_describe_hint_and_prompt_per_kind() -> None:
    def mk(kind, seed=None, known=None, tags=()):
        return st.ManifestItem(
            id="x", path="x.png", split="train", kind=kind, source="", source_url="", license="",
            tags=tuple(tags), known_text=known, seed_description=seed, width=1, height=1,
        )

    assert st.build_describe_hint(mk("real", seed="ignored")) is None
    assert st.build_describe_prompt(None) == st.DESCRIBE_PROMPT
    h = st.build_describe_hint(mk("rendered", seed="A chat.", known="z" * 500))
    assert "A chat." in h and "z" * 300 in h and "z" * 301 not in h
    h = st.build_describe_hint(mk("app_screen", seed="App 'Foo' (Music): player", tags=("music",)))
    assert "App 'Foo'" in h and "music" in h
    prompt = st.build_describe_prompt(h)
    assert prompt.startswith(st.DESCRIBE_PROMPT) and "do not copy" in prompt and h in prompt


def test_describe_vlm_all_sends_every_item_to_vlm_with_hints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ds_dir = tmp_path / "ds"
    work_dir = tmp_path / "work"
    (ds_dir / "images").mkdir(parents=True)
    rows = _sample_rows(3, 3, 0)
    for r in rows:
        Image.new("RGB", (64, 64)).save(ds_dir / r["path"])
    _write_manifest(ds_dir / "manifest.jsonl", rows)
    items = st.load_manifest(ds_dir / "manifest.jsonl")
    seen_prompts: list[str] = []

    monkeypatch.setattr(st, "_load_vlm_and_processor", lambda m, device, dtype_arg="auto": (object(), object()))

    def fake_batch(model, processor, imgs, prompt, max_new_tokens=160):
        prompts = [prompt] * len(imgs) if isinstance(prompt, str) else list(prompt)
        seen_prompts.extend(prompts)
        return [f"a plain screenshot number {chr(97 + i)}" for i in range(len(imgs))]

    monkeypatch.setattr(st, "_describe_batch_vlm", fake_batch)
    args = st.build_arg_parser().parse_args(
        ["--stage", "describe", "--device", "cpu", "--vlm-model", "mock/vlm"]
    )
    assert args.describe_mode == "vlm_all"
    desc = st.load_jsonl_map(st.run_describe_stage(args, ds_dir, items, work_dir))
    assert len(seen_prompts) == len(items) == len(desc)
    assert all(d["source"] == "mock/vlm" for d in desc.values())
    rendered = [it for it in items if it.kind == "rendered"][0]
    assert desc[rendered.id]["seed_description"] == rendered.seed_description
    assert desc[rendered.id]["hint"] and rendered.seed_description in desc[rendered.id]["hint"]
    assert sum("Context hint" in p for p in seen_prompts) >= 2


def test_loss_stats_effective_positives_anchor_and_diag_mass() -> None:
    d = F.normalize(torch.tensor([[1.0, 0, 0], [1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]), dim=-1)
    _, stats = st.compute_overlap_contrastive_anchor_loss(
        d.clone(), d, d.clone(), torch.tensor(math.log(20.0)), target_tau=0.05, anchor_weight=0.25
    )
    assert stats["anchor_cos"] == pytest.approx(1.0, abs=1e-5)
    # rows 0,1 have two (near) equal positives, rows 2,3 one: mean eff ~ (2+2+1+1)/4
    assert stats["eff_positives"] == pytest.approx(1.5, abs=0.02)
    assert stats["diag_mass"] == pytest.approx((0.5 + 0.5 + 1 + 1) / 4, abs=0.02)
    uniform = torch.full((3, 3), 1 / 3)
    assert st.effective_positives_per_row(uniform).tolist() == pytest.approx([3.0] * 3, abs=1e-4)


def test_lora_wrapper_zero_init_merge_and_param_filter() -> None:
    torch.manual_seed(0)
    model = _DummyOmniModel(hidden=16)
    ids = torch.tensor([[1, st.EMBED_TOKEN_ID, 20, 21, 2]])
    mask = torch.ones_like(ids)
    with torch.no_grad():
        ref = model(ids, mask, None).pooler_output.clone()

    names = st.apply_lora(model, rank=4, alpha=8)
    assert len(names) == 2 and all(n.endswith("attention.q") for n in names)
    assert all(isinstance(model.encoder.layer[i].attention.q, st.LoRALinear) for i in range(2))
    with torch.no_grad():  # B = 0 => identical output
        assert torch.allclose(model(ids, mask, None).pooler_output, ref, atol=1e-6)

    st.apply_grid_override(model, rows=16, cols=16)
    stem_p, exp_p, lora_p = st.configure_trainable_parameters(model, return_lora=True)
    assert len(lora_p) == 4 and all(p.requires_grad for p in lora_p)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert not any(n.endswith(".base.weight") or n.endswith(".base.bias") for n in trainable)
    # train LoRA only for a few steps, state round-trip, then merge
    opt = torch.optim.AdamW(lora_p, lr=1e-2)
    for _ in range(3):
        opt.zero_grad()
        model(ids, mask, None).pooler_output.sum().backward()
        opt.step()
    with torch.no_grad():
        tuned = model(ids, mask, None).pooler_output.clone()
    assert not torch.allclose(tuned, ref, atol=1e-6)

    state = st.extract_trainable_state_dict(model)
    assert sum(k.endswith(".lora_A") for k in state) == 2
    merged = st.merge_lora(model)
    assert merged == 2
    assert not any(isinstance(m, st.LoRALinear) for m in model.modules())
    assert not any("lora" in n for n, _ in model.named_parameters())
    with torch.no_grad():
        assert torch.allclose(model(ids, mask, None).pooler_output, tuned, atol=1e-5)


def test_lora_target_regex_matches_attention_only() -> None:
    rx = st.LORA_TARGET_RE
    for ok in (
        "encoder.layer.3.attention.self.query_proj",
        "encoder.layer.3.attention.self.key_proj",
        "model.encoder.layer.0.attention.self.value_proj",
        "encoder.layer.3.attention.output.dense",
        "encoder.layer.0.attention.q",
    ):
        assert rx.search(ok), ok
    for bad in (
        "encoder.layer.3.image_intermediate.dense",
        "encoder.layer.3.output.dense",
        "encoder.layer.3.image_output.dense",
        "pooler.dense",
    ):
        assert not rx.search(bad), bad


def test_c2a_spec_and_default_cands() -> None:
    spec = st.CANDIDATE_SPECS["c2a"]
    assert spec["use_ocr"] is True and spec["rows"] == spec["cols"] == 16 and spec["lora"] is True
    assert (st.LORA_RANK, st.LORA_ALPHA) == (16, 32.0)
    assert "c2a" in st.build_arg_parser().parse_args([]).cands.split(",")


@pytest.mark.parametrize("cand", ["c1r", "c2a"])
def test_train_best_checkpoint_eval_mode_and_lora_export_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cand: str
) -> None:
    ds_dir = tmp_path / "ds"
    work_dir = tmp_path / "work"
    (ds_dir / "images").mkdir(parents=True)
    rows = _sample_rows(6, 3, 0)
    for r in rows:
        Image.new("RGB", (64, 64), color=(100, 150, 200)).save(ds_dir / r["path"])
    _write_manifest(ds_dir / "manifest.jsonl", rows)
    items = st.load_manifest(ds_dir / "manifest.jsonl")
    rng = np.random.default_rng(0)
    ids = [it.id for it in items]
    st.save_targets_npz(
        work_dir / "targets.npz", ids,
        rng.normal(size=(len(ids), 16)).astype(np.float32),
        rng.normal(size=(len(ids), 16)).astype(np.float32),
    )
    if cand == "c2a":
        (work_dir).mkdir(parents=True, exist_ok=True)
        with (work_dir / "ocr.jsonl").open("w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps({"id": it.id, "ocr_text": "hello", "source": "t"}) + "\n")

    class DummyTok:
        embed_token = ""

        def __call__(self, texts, padding=True, truncation=True, max_length=512, return_tensors="pt", **kw):
            b = len(texts)
            t = torch.tensor([[1, st.EMBED_TOKEN_ID, 20, 21, 2]] * b, dtype=torch.long)
            return {"input_ids": t, "attention_mask": torch.ones_like(t)}

    train_modes: list[bool] = []

    def fake_load_omni(dtype=torch.float32, device=None, attn_implementation=None):
        return _DummyOmniModel(hidden=16), SimpleNamespace(tokenizer=DummyTok(), embed_token="")

    monkeypatch.setattr(st, "load_omni_model_and_processor", fake_load_omni)
    if cand == "c2a":
        monkeypatch.setattr(st, "_verify_image_text_layout", lambda p, t: None)
        monkeypatch.setattr(
            st, "_prepare_ocr_tokens", lambda its, wd, tok, mx: {it.id: [20, 21] for it in its}
        )
    orig_encode = st.encode_items_batch

    def spy(model, batch_items, *a, **kw):
        if torch.is_grad_enabled():
            train_modes.append(model.training)
        return orig_encode(model, batch_items, *a, **kw)

    monkeypatch.setattr(st, "encode_items_batch", spy)

    args = st.build_arg_parser().parse_args(
        ["--stage", "train", "--cand", cand, "--epochs", "2", "--batch-size", "4", "--device", "cpu"]
    )
    final = st.run_train_stage(args, ds_dir, items, work_dir)
    assert train_modes and all(train_modes)  # train() keeps gradient checkpointing (dropout is 0.0)
    best = work_dir / cand / "best_trainable.pt"
    assert best.is_file()
    metrics = json.loads((work_dir / cand / "train_metrics.json").read_text(encoding="utf-8"))
    hist = metrics["history"]
    assert len(hist) == 2
    for rec in hist:
        assert {"mean_eff_positives", "mean_anchor_cos", "mean_diag_target_mass"} <= set(rec)
        assert rec["mean_eff_positives"] >= 1.0 - 1e-6
    best_ep = max(hist, key=lambda r: (r["val_R@1"], -r["epoch"]))["epoch"]
    assert metrics["best_epoch"] == best_ep
    assert metrics["lora"] is (cand == "c2a")
    payload = torch.load(final, map_location="cpu", weights_only=False)
    best_payload = torch.load(best, map_location="cpu", weights_only=False)
    assert payload["best_epoch"] == best_payload["epoch"]
    for k, v in best_payload["trainable_state_dict"].items():
        assert torch.equal(payload["trainable_state_dict"][k], v)
    if cand == "c2a":
        assert any(k.endswith(".lora_A") for k in payload["trainable_state_dict"])
        assert "text_embedding_drift" in metrics
        model, _, _ = st._load_tuned_model(cand, work_dir, torch.device("cpu"))
        assert not any(isinstance(m, st.LoRALinear) for m in model.modules())


# ---------------------------------------------------------------------------
# Describe/OCR robustness: degeneracy guard, dtype, padding, shards, OCR pool
# ---------------------------------------------------------------------------

GIBBERISH = (
    "Thesix barcel of a notness-naledaitedHammer_auto-correctly "
    "naledaitedaitedaitedaitedaitedaitedaitedaitedaited"
)
SANE = "A phone screenshot of a chat app showing a conversation about dinner plans, in English."


def test_degeneracy_detector() -> None:
    assert st.degenerate_reason(GIBBERISH) is not None
    assert st.degenerate_reason(SANE) is None
    assert st.degenerate_reason("") is not None
    assert st.degenerate_reason("#### 1234 !!?? %%%% 5678 ////") is not None
    assert st.degenerate_reason("the cat " * 12) is not None
    assert st.batch_degenerate_reason([SANE, SANE]) == "all outputs in the batch are identical"
    assert st.batch_degenerate_reason([SANE]) is None
    assert st.batch_degenerate_reason([SANE, "A photo of a red bicycle leaning on a wall."]) is None
    assert st.batch_degenerate_reason([SANE, GIBBERISH]) is not None


def test_clean_drops_chat_echo() -> None:
    assert st.clean_vlm_description("user\nDescribe this\nassistant\nA cat on a sofa.") == "A cat on a sofa."
    assert st.clean_vlm_description("<|im_start|>assistant\nA dog.<|im_end|>") == "A dog."


def test_vlm_dtype_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    cuda = torch.device("cuda:0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: False)
    assert st.resolve_vlm_dtype("auto", cuda) is torch.float32  # T4: never fp16
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: True)
    assert st.resolve_vlm_dtype("auto", cuda) is torch.bfloat16
    assert st.resolve_vlm_dtype("auto", torch.device("cpu")) is torch.float32
    assert st.resolve_vlm_dtype("float16", cuda) is torch.float16
    assert st.resolve_vlm_dtype("float32", cuda) is torch.float32
    with pytest.raises(ValueError):
        st.resolve_vlm_dtype("int4", cuda)
    assert st.build_arg_parser().parse_args([]).vlm_dtype == "auto"


def test_left_padding_setup() -> None:
    tok = SimpleNamespace(padding_side="right", pad_token_id=None, eos_token_id=7, eos_token="</s>", pad_token=None)
    proc = SimpleNamespace(tokenizer=tok, padding_side="right")
    st.configure_left_padding(proc)
    assert tok.padding_side == "left" and proc.padding_side == "left"
    assert tok.pad_token == "</s>"


def test_describe_batch_checked_retry_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    imgs = [Image.new("RGB", (8, 8))] * 3
    prompts = ["p"] * 3
    sane = [f"A sensible description number {w}." for w in ("one", "two", "three")]

    # 1) batch degenerate, bs=1 fine -> no fallback
    def gen1(model, proc, im, pr, max_new_tokens=96):
        return [GIBBERISH] * len(im) if len(im) > 1 else [sane[0]]

    monkeypatch.setattr(st, "_describe_batch_vlm", gen1)
    state = st.VlmState("primary", "m1", "p1", torch.device("cpu"), "auto", "fallback")
    assert st.describe_batch_checked(state, imgs, prompts) == [sane[0]] * 3
    assert state.model_id == "primary"

    # 2) primary always bad -> fallback used
    loads = []

    def gen2(model, proc, im, pr, max_new_tokens=96):
        return [GIBBERISH] * len(im) if model == "m1" else sane[: len(im)]

    monkeypatch.setattr(st, "_describe_batch_vlm", gen2)
    monkeypatch.setattr(st, "_load_vlm_and_processor", lambda mid, dev, dt="auto": loads.append(mid) or ("m2", "p2"))
    state = st.VlmState("primary", "m1", "p1", torch.device("cpu"), "auto", "fallback")
    assert st.describe_batch_checked(state, imgs, prompts) == sane
    assert loads == ["fallback"] and state.model_id == "fallback" and state.on_fallback

    # 3) fallback also bad -> error
    monkeypatch.setattr(st, "_describe_batch_vlm", lambda m, p, im, pr, max_new_tokens=96: [GIBBERISH] * len(im))
    state = st.VlmState("primary", "m1", "p1", torch.device("cpu"), "auto", "fallback")
    with pytest.raises(RuntimeError, match="degenerate"):
        st.describe_batch_checked(state, imgs, prompts)

    # no fallback configured -> error right away
    state = st.VlmState("primary", "m1", "p1", torch.device("cpu"), "auto", None)
    with pytest.raises(RuntimeError):
        st.describe_batch_checked(state, imgs, prompts)


def test_describe_batch_vlm_sets_left_padding_and_params() -> None:
    seen = {}

    class FakeModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.zeros(1))

        def generate(self, **kw):
            seen.update(kw)
            ids = kw["input_ids"]
            return torch.cat([ids, torch.full((ids.shape[0], 2), 5)], dim=1)

    class FakeProc:
        tokenizer = SimpleNamespace(padding_side="right", pad_token_id=None, eos_token_id=1, eos_token="e", pad_token=None)
        padding_side = "right"

        def apply_chat_template(self, conv, add_generation_prompt, tokenize):
            return "x"

        def __call__(self, text, images, padding, return_tensors):
            assert self.tokenizer.padding_side == "left"
            return {"input_ids": torch.ones(len(text), 3, dtype=torch.long)}

        def batch_decode(self, ids, skip_special_tokens):
            assert ids.shape == (2, 2)
            return ["assistant\nA cat.", "A dog."]

    out = st._describe_batch_vlm(FakeModel(), FakeProc(), [Image.new("RGB", (4, 4))] * 2, "q")
    assert out == ["A cat.", "A dog."]
    assert seen["do_sample"] is False and seen["max_new_tokens"] == 96
    assert seen["repetition_penalty"] == pytest.approx(1.1)


def test_shard_split_parse_and_merge(tmp_path: Path) -> None:
    assert st.split_shards(list(range(5)), 2) == [[0, 1, 2], [3, 4]]
    assert st.split_shards([], 2) == [[], []]
    assert sum(st.split_shards(list(range(9)), 2), []) == list(range(9))
    assert st.parse_shard("1/2") == (1, 2)
    with pytest.raises(ValueError):
        st.parse_shard("2/2")

    (tmp_path / "desc.jsonl").write_text(json.dumps({"id": "a", "description": "x"}) + "\n")
    (tmp_path / "desc.part0.jsonl").write_text(
        json.dumps({"id": "a", "description": "dup"}) + "\n" + json.dumps({"id": "b", "description": "y"}) + "\n"
    )
    (tmp_path / "desc.part1.jsonl").write_text(json.dumps({"id": "c", "description": "z"}) + "\n{trunc")
    assert set(st.load_describe_done(tmp_path)) == {"a", "b", "c"}
    assert st.merge_describe_parts(tmp_path) == 2
    merged = st.load_jsonl_map(tmp_path / "desc.jsonl")
    assert set(merged) == {"a", "b", "c"} and merged["a"]["description"] == "x"
    assert not list(tmp_path.glob("desc.part*"))


def test_describe_stage_two_gpu_shards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ds_dir, work_dir = tmp_path / "ds", tmp_path / "work"
    (ds_dir / "images").mkdir(parents=True)
    rows = _sample_rows(4, 2, 0)
    for r in rows:
        Image.new("RGB", (16, 16)).save(ds_dir / r["path"])
    _write_manifest(ds_dir / "manifest.jsonl", rows)
    items = st.load_manifest(ds_dir / "manifest.jsonl")
    work_dir.mkdir()
    # one id already done in a leftover part file -> must be skipped (resumability)
    (work_dir / "desc.part0.jsonl").write_text(json.dumps({"id": items[0].id, "description": "old"}) + "\n")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    launched = []

    def fake_run(args, n):
        for i in range(n):
            ids = json.loads((work_dir / f"desc.part{i}.todo.json").read_text())
            launched.append(ids)
            with (work_dir / f"desc.part{i}.jsonl").open("a") as f:
                for _id in ids:
                    f.write(json.dumps({"id": _id, "description": f"d {i}", "source": "m"}) + "\n")

    monkeypatch.setattr(st, "_run_shard_subprocesses", fake_run)
    args = st.build_arg_parser().parse_args(["--stage", "describe", "--work", str(work_dir)])
    path = st.run_describe_stage(args, ds_dir, items, work_dir)
    assert len(launched) == 2 and items[0].id not in sum(launched, [])
    assert set(st.load_jsonl_map(path)) == {it.id for it in items}
    assert not list(work_dir.glob("desc.part*"))

    cmd = st.build_shard_command(args, 1, 2)
    assert cmd[cmd.index("--device") + 1] == "cuda:1" and cmd[cmd.index("--describe-shard") + 1] == "1/2"


def test_ocr_pool_preserves_order_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import time as _time
    from concurrent.futures import ThreadPoolExecutor

    ds_dir, work_dir = tmp_path / "ds", tmp_path / "work"
    (ds_dir / "images").mkdir(parents=True)
    rows = _sample_rows(8, 2, 0)
    for r in rows:
        Image.new("RGB", (16, 16)).save(ds_dir / r["path"])
    _write_manifest(ds_dir / "manifest.jsonl", rows)
    items = st.load_manifest(ds_dir / "manifest.jsonl")
    assert len([it for it in items if it.known_text is None]) >= 3

    def fake_engine(pref):
        def fn(p: Path) -> str:
            _time.sleep(0.05 if hash(p.stem) % 2 else 0.0)  # scramble completion order
            return f"ocr:{p.stem}"
        return "mock_ocr", fn

    monkeypatch.setattr(st, "_build_ocr_engine", fake_engine)
    monkeypatch.setattr(
        st, "_make_ocr_executor",
        lambda n, pref: ThreadPoolExecutor(max_workers=n, initializer=st._ocr_worker_init, initargs=(pref,)),
    )
    args = st.build_arg_parser().parse_args(["--stage", "ocr", "--ocr-workers", "4"])
    assert args.ocr_workers == 4
    path = st.run_ocr_stage(args, ds_dir, items, work_dir)
    recs = [json.loads(ln) for ln in path.read_text().splitlines()]
    assert [r["id"] for r in recs] == [it.id for it in items]
    for r, it in zip(recs, items):
        if it.known_text is None:
            assert r == {"id": it.id, "ocr_text": f"ocr:{Path(it.path).stem}", "source": "rapidocr"}
        else:
            assert r["source"] == "known_text"
    # resume: nothing appended
    st.run_ocr_stage(args, ds_dir, items, work_dir)
    assert len(path.read_text().splitlines()) == len(items)


def test_guard_catches_real_kaggle_lfm3_gibberish():
    g = ("Thesix barcel of a notness-naledaitedrumager ...In-Her‑out(\\\\->h-facom.�...IN, the '2/**` and "
         "then-to-correctly, the daylaskedHammer_auto/Thesix barcel of a notting—the... IngramersideL either in the "
         "'dou.agg peright themized-pro-rhythm_IN、 I, the 'obv")
    assert st.degenerate_reason(g) is not None
    assert st.batch_degenerate_reason([g, g + " x", "The", g]) is not None
    good = [
        "A dark-mode messaging app conversation in Hindi with five chat bubbles; one shows a sunset photo.",
        "A screenshot of the Android app \"Fidelity\" showing S&P 500, Nasdaq and Dow values with red charts.",
        "A meme with white caption text over a photo of a surprised cat at 2 AM checking the fridge.",
    ]
    assert all(st.degenerate_reason(x) is None for x in good)
    assert st.batch_degenerate_reason(good) is None


def test_guard_allows_shared_stock_openings():
    real = [
        "This is a photograph taken from an elevated perspective, showing a long trail of white clouds at sunset.",
        "This is a photograph taken from space, showing a large body of water meeting a vast desert region.",
        "This is a photograph taken indoors, showing a small Yorkshire Terrier lying on a brown couch.",
    ]
    assert st.batch_degenerate_reason(real) is None


def test_ocr_preloads_dataset_ocr_over_known_text(tmp_path: Path) -> None:
    """Dataset v3 ships real OCR for every image; it must win over known_text and skip re-OCR."""
    ds_dir = tmp_path / "ds"
    work_dir = tmp_path / "work"
    rows = [r for r in _sample_rows(6, 2, 0) if r["kind"] == "rendered"]
    _write_manifest(ds_dir / "manifest.jsonl", rows)
    items = st.load_manifest(ds_dir / "manifest.jsonl")
    with (ds_dir / "ocr.jsonl").open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps({"id": it.id, "ocr_text": "noisy " + it.id, "source": "rapidocr"}) + "\n")
        f.write(json.dumps({"id": "not-in-manifest", "ocr_text": "x", "source": "rapidocr"}) + "\n")
    args = st.build_arg_parser().parse_args(["--stage", "ocr", "--smoke"])
    m = st.load_jsonl_map(st.run_ocr_stage(args, ds_dir, items, work_dir))
    assert set(m) == {it.id for it in items}
    assert all(m[it.id]["ocr_text"] == "noisy " + it.id and m[it.id]["source"] == "rapidocr" for it in items)


def test_seed_work_copies_without_overwrite(tmp_path: Path) -> None:
    seed = tmp_path / "input" / "prev-kernel" / "nested"
    seed.mkdir(parents=True)
    (seed / "desc.jsonl").write_text('{"id": "a"}\n')
    (seed / "targets.npz").write_bytes(b"npz")
    work = tmp_path / "work"
    work.mkdir()
    (work / "targets.npz").write_bytes(b"keep")
    assert st.seed_work_files(tmp_path / "input", work) == ["desc.jsonl"]
    assert (work / "desc.jsonl").read_text() == '{"id": "a"}\n'
    assert (work / "targets.npz").read_bytes() == b"keep"
    assert st.build_arg_parser().parse_args(["--stage", "prep"]).stage == "prep"

    # two sources with desc.jsonl: the larger (finished) one wins regardless of path order
    (tmp_path / "input" / "a-partial").mkdir()
    (tmp_path / "input" / "a-partial" / "desc.jsonl").write_text('{"id": "x"}\n')
    (seed / "desc.jsonl").write_text('{"id": "a"}\n{"id": "b"}\n')
    work2 = tmp_path / "work2"
    work2.mkdir()
    st.seed_work_files(tmp_path / "input", work2)
    assert (work2 / "desc.jsonl").read_text().count("\n") == 2


def test_degenerate_reason_accepts_math_descriptions() -> None:
    # Real Kaggle false positives: descriptions of math tables / study notes with formulas.
    math_desc = ("This is a page from a mathematical text, specifically Table B.5 and Table B.6 which list "
                 "values of f(x) = x^2 + [a_i * b_j] for n <= 10, with |x| < 1 and sums like a_1 + a_2 = 3.")
    assert st.degenerate_reason(math_desc) is None
    note = ("This is a dark-mode smartphone screenshot showing a study note from a mobile app: "
            "“Newton's 2nd law F = m*a” — with v₀ → v at 9.8 m/s² × t.")
    assert st.degenerate_reason(note) is None
    assert st.degenerate_reason(GIBBERISH) is not None
    assert st.degenerate_reason("Some text \\\\ with `` lots of \\ back`slashes\\ and `ticks` in \\it\\ ok") is not None


def test_describe_batch_checked_isolated_bad_item_uses_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    imgs = [Image.new("RGB", (8, 8))] * 4
    prompts = ["p"] * 4
    sane = [f"A sensible description number {w}." for w in ("one", "two", "three", "four")]
    calls = {"n": 0}

    def gen(model, proc, im, pr, max_new_tokens=96):
        if len(im) > 1:
            return [GIBBERISH] + sane[1 : len(im)]
        calls["n"] += 1
        return [GIBBERISH] if calls["n"] == 1 else [sane[calls["n"] - 1]]

    monkeypatch.setattr(st, "_describe_batch_vlm", gen)
    state = st.VlmState("primary", "m1", "p1", torch.device("cpu"), "auto", None)
    out = st.describe_batch_checked(state, imgs, prompts, ["seed text"] * 4)
    assert out == ["seed text"] + sane[1:]
    assert state.model_id == "primary"

    # majority bad still raises even with fallbacks
    monkeypatch.setattr(st, "_describe_batch_vlm", lambda m, p, im, pr, max_new_tokens=96: [GIBBERISH] * len(im))
    with pytest.raises(RuntimeError):
        st.describe_batch_checked(state, imgs, prompts, ["seed text"] * 4)


def test_describe_fallback_text() -> None:
    it = SimpleNamespace(seed_description="", kind="real", tags=("animal", "cat"))
    assert st.describe_fallback_text(it, None) == "A photo showing animal, cat."
    it2 = SimpleNamespace(seed_description="  An app  screen ", kind="app_screen", tags=())
    assert st.describe_fallback_text(it2, "hint") == "An app screen"
