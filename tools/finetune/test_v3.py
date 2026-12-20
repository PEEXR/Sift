"""Unit tests for the pure v3 helpers. Run: .venv/bin/python -m unittest test_v3 -v (from tools/finetune)."""

from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

from PIL import Image

import build_dataset as bd
import config_v3 as c3
import ocr_v3
import text_pool_v3 as tp
import v3_common as vc


class TagMappingTests(unittest.TestCase):
    def test_settings_needs_literal_mention(self) -> None:
        self.assertNotIn("settings", c3.extract_app_tags_v3("Tools", "toggle display brightness and permissions", "Utility"))
        self.assertNotIn("settings", c3.extract_app_tags_v3("Personalization", "battery volume", None))
        self.assertIn("settings", c3.extract_app_tags_v3(None, "Open the Bluetooth settings page", None))
        self.assertIn("settings", c3.extract_app_tags_v3(None, "", None, "com.android.settings/.Settings"))

    def test_package_and_category(self) -> None:
        tags = c3.extract_app_tags_v3(None, "find directions to the airport", None, "com.google.android.apps.maps/.MapsActivity")
        self.assertIn("map", tags)
        self.assertIn("travel", tags)
        self.assertIn("chat", c3.extract_app_tags_v3("Communication", "", "Some App"))
        self.assertIn("shopping", c3.extract_app_tags_v3("Shopping", "", "Store"))

    def test_tags_are_capped_and_in_vocabulary(self) -> None:
        tags = c3.extract_app_tags_v3("Social", "chat message email map video music travel shopping recipe", "App")
        self.assertLessEqual(len(tags), 4)
        self.assertTrue(all(t in c3.TOPICS_V3 for t in tags))

    def test_package_info_fallback_name(self) -> None:
        self.assertEqual(c3.package_info("com.example.fancyapp/.Main")[1], "Fancyapp")


class ThemeTests(unittest.TestCase):
    def test_dark_mode_share_floor(self) -> None:
        rng = random.Random(0)
        n = 20000
        share = sum(c3.choose_dark_mode(rng) for _ in range(n)) / n
        self.assertGreaterEqual(share, c3.DARK_MODE_MIN_SHARE)
        self.assertLessEqual(share, 0.6)

    def test_dark_mode_share_counts_rendered_only(self) -> None:
        recs = [
            {"kind": "rendered", "theme": "dark"}, {"kind": "rendered", "theme": "light"},
            {"kind": "real"}, {"kind": "app_screen", "theme": "dark"},
        ]
        self.assertEqual(c3.dark_mode_share(recs), (1, 2))


class SplitLeakageTests(unittest.TestCase):
    def test_detects_heldout_in_train_and_shared_photo(self) -> None:
        recs = [
            {"id": "a", "split": "train", "kind": "real", "source_url": "u1", "tags": ["recipe"]},
            {"id": "b", "split": "train", "kind": "rendered", "tags": ["tweet"], "embedded": [{"source_url": "p1"}]},
            {"id": "c", "split": "val", "kind": "rendered", "tags": ["chat"], "embedded": [{"source_url": "p1"}]},
        ]
        leak = c3.split_leakage(recs)
        self.assertEqual(leak["heldout_in_train"], ["a"])
        self.assertEqual(leak["shared_photos"], ["p1"])

    def test_clean_dataset_has_no_leak(self) -> None:
        recs = [
            {"id": "a", "split": "heldout", "kind": "real", "source_url": "u1", "tags": ["space"]},
            {"id": "b", "split": "train", "kind": "rendered", "tags": ["tweet"], "embedded": [{"source_url": "p1"}]},
        ]
        leak = c3.split_leakage(recs)
        self.assertEqual(leak, {"heldout_in_train": [], "shared_photos": []})

    def test_stratified_val_keeps_shared_photo_together_and_heldout_untouched(self) -> None:
        recs = []
        for i in range(200):
            recs.append({"id": f"r{i:06d}", "kind": "real", "split": "train", "source_url": f"u{i}", "tags": ["animal"]})
        for i in range(200):
            recs.append({"id": f"s{i:06d}", "kind": "rendered", "split": "train", "tags": ["tweet"], "embedded": [{"source_url": f"u{i % 100}"}]})
        for i in range(20):
            recs.append({"id": f"h{i:06d}", "kind": "real", "split": "heldout", "source_url": f"h{i}", "tags": ["space"]})
        bd._stratify_val(recs, seed=1)
        self.assertEqual(sum(1 for r in recs if r["split"] == "heldout"), 20)
        self.assertGreater(sum(1 for r in recs if r["split"] == "val"), 0)
        self.assertEqual(c3.split_leakage(recs)["shared_photos"], [])


class CommonHelperTests(unittest.TestCase):
    def test_check_disk_raises_when_below_minimum(self) -> None:
        with self.assertRaises(vc.LowDiskError):
            vc.check_disk("/", minimum=10**18)
        vc.check_disk("/", minimum=1)

    def test_save_profile(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "x.jpg"
            w, h = vc.save_v3_jpeg(Image.new("RGB", (2400, 5200), (120, 30, 200)), out)
            self.assertEqual(max(w, h), 1600)
            self.assertLess(abs(w / h - 2400 / 5200), 0.01)
            with Image.open(out) as im:
                self.assertEqual(im.format, "JPEG")

    def test_dhash_near_duplicates(self) -> None:
        a = Image.effect_noise((64, 64), 40).convert("RGB")
        b = a.copy()
        idx = vc.HashIndex(threshold=4)
        idx.add(vc.dhash64(a))
        self.assertTrue(idx.is_dup(vc.dhash64(b)))
        self.assertFalse(idx.is_dup(vc.dhash64(Image.effect_noise((64, 64), 40).convert("RGB").rotate(90))))


class OcrOrderTests(unittest.TestCase):
    def test_top_to_bottom_left_to_right(self) -> None:
        def box(x, y, w=40, h=10):
            return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]

        items = [(box(100, 52), "right", 0.9), (box(5, 100), "second row", 0.9), (box(5, 50), "left", 0.9), (box(5, 10), "title", 0.9)]
        self.assertEqual(ocr_v3.reading_order(items), "title\nleft\nright\nsecond row")
        self.assertEqual(ocr_v3.reading_order([]), "")


class TextPoolTests(unittest.TestCase):
    def test_pools_are_diverse(self) -> None:
        rng = random.Random(3)
        texts = {tp.tweet_text(rng)["text"] for _ in range(400)}
        self.assertGreater(len(texts), 120)
        names = {tp.person(rng)[0] for _ in range(300)}
        self.assertGreater(len(names), 100)

    def test_hindi_chat_is_devanagari(self) -> None:
        _, lines = tp.pick_chat(random.Random(0), "hindi")
        self.assertTrue(any("ऀ" <= ch <= "ॿ" for _, t in lines for ch in t))


if __name__ == "__main__":
    unittest.main()
