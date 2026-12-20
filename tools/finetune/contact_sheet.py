"""Generate a labeled contact sheet grid from a dataset manifest for visual inspection."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


def load_font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def build_contact_sheet(
    data_dir: Path,
    n: int,
    out_path: Path,
    seed: int = 0,
    cols: int = 8,
    cell_w: int = 240,
    cell_h: int = 340,
) -> Path:
    manifest_path = data_dir / "manifest.jsonl"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    records = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if not records:
        raise RuntimeError(f"Manifest is empty: {manifest_path}")

    rng = random.Random(seed)
    if len(records) > n:
        sample = rng.sample(records, n)
    else:
        sample = list(records)
        rng.shuffle(sample)

    rows = math.ceil(len(sample) / cols)
    pad = 14
    label_h = 56
    sheet_w = cols * cell_w + (cols + 1) * pad
    sheet_h = rows * (cell_h + label_h) + (rows + 1) * pad

    sheet = Image.new("RGB", (sheet_w, sheet_h), color=(24, 27, 34))
    draw = ImageDraw.Draw(sheet)
    font_id = load_font(13)
    font_tags = load_font(12)

    for idx, rec in enumerate(sample):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (cell_w + pad)
        y0 = pad + r * (cell_h + label_h + pad)

        # Card background
        draw.rectangle([x0, y0, x0 + cell_w, y0 + cell_h + label_h], fill=(37, 42, 52), outline=(65, 73, 88))

        img_path = data_dir / rec["path"]
        if img_path.exists():
            try:
                with Image.open(img_path) as im:
                    im = ImageOps.exif_transpose(im).convert("RGB")
                    im.thumbnail((cell_w - 8, cell_h - 8), Image.Resampling.LANCZOS)
                    ix = x0 + (cell_w - im.width) // 2
                    iy = y0 + (cell_h - im.height) // 2
                    sheet.paste(im, (ix, iy))
            except Exception as exc:
                draw.text((x0 + 10, y0 + 20), f"ERR: {exc}", fill=(248, 113, 113), font=font_tags)
        else:
            draw.text((x0 + 10, y0 + 20), "MISSING", fill=(248, 113, 113), font=font_tags)

        # Label block under image
        split = rec.get("split", "?")
        split_color = (96, 165, 250) if split == "train" else ((250, 204, 21) if split == "val" else (244, 114, 182))
        header = f"{rec.get('id', '?')} [{split}] ({rec.get('source', '?')[:10]})"
        tags_str = ", ".join(rec.get("tags", []))
        if len(tags_str) > 32:
            tags_str = tags_str[:29] + "..."

        draw.text((x0 + 6, y0 + cell_h + 6), header[:32], fill=split_color, font=font_id)
        draw.text((x0 + 6, y0 + cell_h + 26), tags_str, fill=(229, 231, 235), font=font_tags)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() in (".jpg", ".jpeg"):
        sheet.save(out_path, format="JPEG", quality=90)
    else:
        sheet.save(out_path, format="PNG")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a contact sheet from a dataset manifest.")
    parser.add_argument("data_dir", type=Path, help="Dataset directory containing manifest.jsonl")
    parser.add_argument("--n", type=int, default=48, help="Number of thumbnails to include")
    parser.add_argument("--out", type=Path, default=Path("sheet.jpg"), help="Output image path")
    parser.add_argument("--seed", type=int, default=0, help="Random sampling seed")
    parser.add_argument("--cols", type=int, default=8, help="Grid columns")
    args = parser.parse_args()

    out = build_contact_sheet(args.data_dir, n=args.n, out_path=args.out, seed=args.seed, cols=args.cols)
    print(f"Wrote contact sheet: {out}")


if __name__ == "__main__":
    main()
