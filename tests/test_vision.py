import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from vision import TemplateStore, classify_characters


ROOT = Path(__file__).resolve().parents[1]


class VisionTests(unittest.TestCase):
    def test_template_detection_and_character_mapping(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rng = np.random.default_rng(42)
            template = rng.integers(0, 256, size=(24, 31, 3), dtype=np.uint8)
            cv2.imwrite(str(root / "eris.png"), template)
            screen = np.zeros((120, 200, 3), dtype=np.uint8)
            screen[50:74, 80:111] = template
            store = TemplateStore(
                root,
                {"character_eris": {"path": "eris.png", "threshold": 0.95}},
                (200, 120),
            )
            match = store.find("character_eris", screen)
            self.assertIsNotNone(match)
            self.assertEqual(match.center, (95, 62))
            found = classify_characters(
                screen, store, {"eris": ["character_eris"], "sara": []}
            )
            self.assertEqual(set(found), {"eris"})
            self.assertGreater(found["eris"], 0.99)

    def test_roi_excludes_match(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rng = np.random.default_rng(3)
            template = rng.integers(0, 256, size=(10, 10, 3), dtype=np.uint8)
            cv2.imwrite(str(root / "item.png"), template)
            screen = np.zeros((100, 100, 3), dtype=np.uint8)
            screen[80:90, 80:90] = template
            store = TemplateStore(
                root,
                {"item": {"path": "item.png", "threshold": 0.9, "roi": [0, 0, 0.5, 0.5]}},
                (100, 100),
            )
            self.assertIsNone(store.find("item", screen))

    def test_local_multiscale_detection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rng = np.random.default_rng(9)
            template = rng.integers(0, 256, size=(20, 24, 3), dtype=np.uint8)
            enlarged = cv2.resize(template, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
            cv2.imwrite(str(root / "face.png"), template)
            screen = np.zeros((100, 140, 3), dtype=np.uint8)
            height, width = enlarged.shape[:2]
            screen[30 : 30 + height, 50 : 50 + width] = enlarged
            store = TemplateStore(
                root,
                {
                    "face": {
                        "path": "face.png",
                        "threshold": 0.95,
                        "scales": [1.0, 1.5],
                    }
                },
                (140, 100),
            )
            match = store.find("face", screen)
            self.assertIsNotNone(match)
            self.assertGreater(match.score, 0.95)

    def test_edge_mode_ignores_background_color(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            template = np.zeros((30, 50, 3), dtype=np.uint8)
            cv2.putText(template, "TAP", (2, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.imwrite(str(root / "tap.png"), template)
            screen = np.full((100, 160, 3), (170, 80, 30), dtype=np.uint8)
            screen[40:70, 60:110] = np.full((30, 50, 3), (170, 80, 30), dtype=np.uint8)
            cv2.putText(screen, "TAP", (62, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            store = TemplateStore(
                root,
                {"tap": {"path": "tap.png", "threshold": 0.75, "mode": "edges"}},
                (160, 100),
            )
            self.assertIsNotNone(store.find("tap", screen))

    def test_shipped_character_templates_detect_scaled_card_art(self):
        names = (
            "eris",
            "ghislaine",
            "sara",
            "talhand",
            "rudeus",
            "elinalise",
            "swimsuit_sylphiette",
        )
        specs = {
            f"character_{name}": {
                "path": f"assets/characters/{name}.png",
                "threshold": 0.82,
                "scales": [1.6],
            }
            for name in names
        }
        store = TemplateStore(ROOT, specs, (2520, 1080))
        characters = {name: [f"character_{name}"] for name in names}

        for name in names:
            source = cv2.imread(str(ROOT / f"assets/characters/{name}.png"))
            self.assertIsNotNone(source)
            scaled = cv2.resize(source, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_AREA)
            screen = np.zeros((1080, 2520, 3), dtype=np.uint8)
            height, width = scaled.shape[:2]
            screen[300 : 300 + height, 900 : 900 + width] = scaled
            found = classify_characters(screen, store, characters)
            self.assertIn(name, found)


if __name__ == "__main__":
    unittest.main()
