"""Print raw character-template scores for captured gacha result screens."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vision import TemplateStore  # noqa: E402


NAMES = (
    "eris",
    "talhand",
    "rudeus",
    "ghislaine",
    "elinalise",
    "sara",
    "swimsuit_sylphiette",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="+")
    args = parser.parse_args()
    specs = {
        name: {
            "path": f"assets/characters/{name}.png",
            "threshold": -1,
            "scales": [0.8, 1.0, 1.2, 1.4, 1.6, 1.8],
            "roi": [0.10, 0.10, 0.90, 0.82],
        }
        for name in NAMES
    }
    store = TemplateStore(ROOT, specs, (2520, 1080))
    print("file\t" + "\t".join(NAMES))
    for value in args.images:
        path = Path(value)
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(path)
        image = cv2.resize(image, (1260, 540), interpolation=cv2.INTER_AREA)
        scores = [store.find(name, image, threshold=-1).score for name in NAMES]
        print(path.name + "\t" + "\t".join(f"{score:.3f}" for score in scores), flush=True)


if __name__ == "__main__":
    main()
