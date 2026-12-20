"""v3 Playwright renderer: phone-native viewports, system font stack via a private fontconfig,
in-memory capture, optional JPEG re-compression / crop post-processing, JPEG q88 output (long side <= 1600)."""

from __future__ import annotations

import io
import os
import random
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape
from PIL import Image
from playwright.sync_api import Browser, BrowserContext, Playwright, sync_playwright

from v3_common import JPEG_QUALITY, MAX_SIDE

HERE = Path(__file__).resolve().parent
FONTS_DIR = HERE / "fonts"

# (css width, css height, device scale factor) -> pixel size
VIEWPORTS: list[tuple[tuple[int, int, float], float]] = [
    ((360, 780, 3.0), 0.40),  # 1080x2340 (19.5:9)
    ((360, 800, 3.0), 0.30),  # 1080x2400 (20:9)
    ((360, 640, 3.0), 0.10),  # 1080x1920 (16:9)
    ((412, 915, 2.625), 0.20),  # 1081x2402 Pixel-like
]


def pick_viewport(rng: random.Random) -> tuple[int, int, float]:
    r = rng.random()
    acc = 0.0
    for vp, w in VIEWPORTS:
        acc += w
        if r < acc:
            return vp
    return VIEWPORTS[0][0]


def _write_fontconfig(dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    cache = dest.parent / "fc-cache"
    dest.write_text(
        '<?xml version="1.0"?>\n<!DOCTYPE fontconfig SYSTEM "fonts.dtd">\n<fontconfig>\n'
        '  <include ignore_missing="yes">/etc/fonts/fonts.conf</include>\n'
        f"  <dir>{FONTS_DIR}</dir>\n  <cachedir>{cache}</cachedir>\n</fontconfig>\n",
        encoding="utf-8",
    )
    return dest


def jpeg_degrade(img: Image.Image, rng: random.Random, quality: int | None = None, scale: float | None = None) -> Image.Image:
    """Simulate a screenshot of a re-shared image: downscale/upscale + low-quality JPEG round trip."""
    q = quality if quality is not None else rng.randint(28, 62)
    s = scale if scale is not None else rng.uniform(0.55, 0.85)
    w, h = img.size
    small = img.resize((max(2, int(w * s)), max(2, int(h * s))), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    small.save(buf, format="JPEG", quality=q)
    buf.seek(0)
    return Image.open(buf).convert("RGB").resize((w, h), Image.Resampling.BILINEAR)


class MobileRendererV3:
    RESTART_EVERY = 150

    def __init__(self, templates_dir: Path, scratch: Path) -> None:
        self.env = Environment(
            loader=FileSystemLoader([str(templates_dir / "v3"), str(templates_dir)]),
            autoescape=select_autoescape(["html", "xml"]),
        )
        self.scratch = scratch
        self._pw: Playwright | None = None
        self._browser: Browser | None = None
        self._contexts: dict[tuple[int, int, float], BrowserContext] = {}
        self._n = 0

    def _launch(self) -> None:
        assert self._pw is not None
        conf = _write_fontconfig(self.scratch / "fonts.conf")
        env = dict(os.environ)
        env["FONTCONFIG_FILE"] = str(conf)
        self._browser = self._pw.chromium.launch(headless=True, env=env)
        self._n = 0

    def __enter__(self) -> "MobileRendererV3":
        self._pw = sync_playwright().start()
        self._launch()
        return self

    def _close_browser(self) -> None:
        for ctx in self._contexts.values():
            try:
                ctx.close()
            except Exception:
                pass
        self._contexts.clear()
        if self._browser is not None:
            try:
                self._browser.close()
            except Exception:
                pass
            self._browser = None

    def __exit__(self, *exc: Any) -> None:
        self._close_browser()
        if self._pw is not None:
            try:
                self._pw.stop()
            except Exception:
                pass
            self._pw = None

    def _ctx(self, vp: tuple[int, int, float]) -> BrowserContext:
        assert self._browser is not None
        if vp not in self._contexts:
            self._contexts[vp] = self._browser.new_context(
                viewport={"width": vp[0], "height": vp[1]}, device_scale_factor=vp[2]
            )
        return self._contexts[vp]

    def render_html(self, template: str, context: dict[str, Any], vp: tuple[int, int, float]) -> Image.Image:
        html = self.env.get_template(template).render(**context)
        if self._n >= self.RESTART_EVERY:
            self._close_browser()
            self._launch()
        last: Exception | None = None
        for _ in range(2):
            page = None
            try:
                page = self._ctx(vp).new_page()
                page.set_content(html, wait_until="load")
                png = page.screenshot(type="png", full_page=False)
                last = None
                break
            except Exception as e:  # restart Chromium and retry once
                last = e
                self._close_browser()
                self._launch()
            finally:
                if page is not None:
                    try:
                        page.close()
                    except Exception:
                        pass
        self._n += 1
        if last is not None:
            raise last
        return Image.open(io.BytesIO(png)).convert("RGB")


def finalize(img: Image.Image, out_path: Path, rng: random.Random, post: dict[str, Any] | None = None) -> tuple[int, int]:
    """Apply optional post-processing (crop / low-quality JPEG round trip), then save JPEG q88 long side <= 1600."""
    post = post or {}
    w, h = img.size
    crop = post.get("crop")
    if crop:  # (top_frac, bottom_frac) of height removed, e.g. cropped screenshot
        t, b = crop
        img = img.crop((0, int(h * t), w, int(h * (1 - b))))
    if post.get("degrade"):
        img = jpeg_degrade(img, rng, quality=post.get("quality"))
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="JPEG", quality=JPEG_QUALITY, optimize=True)
    return img.size
