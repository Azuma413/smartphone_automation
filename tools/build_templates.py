"""Build small recognition templates from locally captured calibration screens.

Run this only when the game's UI assets change.  The generated files in
``assets`` are what the bot uses at runtime; the full screenshots are not needed.
"""

from __future__ import annotations

from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[1]
CAPTURES = ROOT / "artifacts"
ASSETS = ROOT / "assets"


# Coordinates use the native 2520 x 1080 landscape screenshots.  Crops avoid
# card borders, rarity stars and type badges, which vary between UI screens.
CHARACTER_CROPS = {
    "eris": ("lineup-up-12.png", (390, 180, 535, 330)),
    "talhand": ("lineup-up-12.png", (390, 460, 535, 620)),
    "rudeus": ("lineup-up-11.png", (390, 625, 535, 785)),
    "ghislaine": ("lineup-up-10.png", (390, 500, 535, 665)),
    "elinalise": ("lineup-up-10.png", (390, 790, 535, 950)),
    "sara": ("lineup-up-09.png", (390, 665, 535, 825)),
    "swimsuit_sylphiette": ("lineup-up-13.png", (390, 580, 535, 740)),
}

UI_CROPS = {
    "title_start": ("back-title-confirm.png", (850, 800, 1670, 930)),
    "home_anchor": ("home-back-key.png", (2050, 900, 2310, 1060)),
    "result_anchor": ("gacha-normal-results-01.png", (1050, 20, 1480, 110)),
}


def crop(source_name: str, bounds: tuple[int, int, int, int]):
    source = cv2.imread(str(CAPTURES / source_name), cv2.IMREAD_COLOR)
    if source is None:
        raise FileNotFoundError(CAPTURES / source_name)
    x1, y1, x2, y2 = bounds
    return source[y1:y2, x1:x2]


def main() -> None:
    destination = ASSETS / "characters"
    destination.mkdir(parents=True, exist_ok=True)
    for name, (source, bounds) in CHARACTER_CROPS.items():
        output = destination / f"{name}.png"
        if not cv2.imwrite(str(output), crop(source, bounds)):
            raise RuntimeError(f"Could not write {output}")
        print(output.relative_to(ROOT))
    ui_destination = ASSETS / "ui"
    ui_destination.mkdir(parents=True, exist_ok=True)
    for name, (source, bounds) in UI_CROPS.items():
        output = ui_destination / f"{name}.png"
        if not cv2.imwrite(str(output), crop(source, bounds)):
            raise RuntimeError(f"Could not write {output}")
        print(output.relative_to(ROOT))


if __name__ == "__main__":
    main()
