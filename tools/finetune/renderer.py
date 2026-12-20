"""Playwright headless Chromium renderer for generic mobile UI screenshots."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape
from PIL import Image, ImageOps
from playwright.sync_api import Browser, BrowserContext, Playwright, sync_playwright


def image_to_data_uri(path: Path, max_side: int = 900) -> str:
    """Encode a local verified public image as a compact JPEG data URI."""
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        if max(img.size) > max_side:
            img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=88)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"


class MobileRenderer:
    """Renders Jinja2 HTML templates to realistic mobile PNG screenshots."""

    def __init__(self, templates_dir: Path) -> None:
        self.env = Environment(
            loader=FileSystemLoader(str(templates_dir)),
            autoescape=select_autoescape(["html", "xml"]),
        )
        self._pw: Playwright | None = None
        self._browser: Browser | None = None
        self._contexts: dict[tuple[int, int, float], BrowserContext] = {}
        self._renders_since_restart = 0

    def __enter__(self) -> MobileRenderer:
        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(headless=True)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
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
        if self._pw is not None:
            try:
                self._pw.stop()
            except Exception:
                pass
            self._pw = None

    RESTART_EVERY = 150  # long-lived Chromium sessions eventually fail Page.captureScreenshot

    def _restart_browser(self) -> None:
        """Close all contexts and the browser, then launch a fresh one."""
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
        assert self._pw is not None
        self._browser = self._pw.chromium.launch(headless=True)
        self._renders_since_restart = 0

    def _get_context(self, width: int, height: int, dsf: float) -> BrowserContext:
        assert self._browser is not None, "MobileRenderer must be used as a context manager"
        key = (width, height, dsf)
        if key not in self._contexts:
            self._contexts[key] = self._browser.new_context(
                viewport={"width": width, "height": height},
                device_scale_factor=dsf,
            )
        return self._contexts[key]

    def render_to_file(
        self,
        template_name: str,
        context_data: dict[str, Any],
        out_path: Path,
        viewport: tuple[int, int, float] = (412, 915, 2.625),
    ) -> tuple[int, int]:
        """Render template HTML to PNG at out_path and return actual (width, height)."""
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tpl = self.env.get_template(template_name)
        html = tpl.render(**context_data)
        if self._renders_since_restart >= self.RESTART_EVERY:
            self._restart_browser()
        last_err: Exception | None = None
        for attempt in range(2):
            ctx = self._get_context(*viewport)
            page = None
            try:
                page = ctx.new_page()
                page.set_content(html, wait_until="load")
                page.screenshot(path=str(out_path), type="png", full_page=False)
                last_err = None
                break
            except Exception as e:  # Chromium can fail capture after long sessions; restart and retry once
                last_err = e
                self._restart_browser()
            finally:
                if page is not None:
                    try:
                        page.close()
                    except Exception:
                        pass
        self._renders_since_restart += 1
        if last_err is not None:
            raise last_err

        with Image.open(out_path) as im:
            return im.size
