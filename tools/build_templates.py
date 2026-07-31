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
    "talhand_result": (
        "attempt-00001-normal-10-1-20260801-045246-923750.png",
        (1165, 195, 1370, 385),
    ),
    "eris_reveal": ("after-card-enter.png", (1120, 500, 1870, 1040)),
}

UI_CROPS = {
    "title_start": ("device-title-stuck.png", (1040, 800, 1490, 910)),
    "terms_anchor": ("device-reset-after-timeout.png", (1000, 125, 1520, 220)),
    "tutorial_skip_prompt_anchor": (
        "failure-prepare-action-6.png",
        (905, 485, 1615, 575),
    ),
    "tutorial_skip_ok_anchor": (
        "failure-prepare-action-6.png",
        (1330, 650, 1655, 750),
    ),
    "name_input_anchor": ("e2e-name-input-stuck.png", (900, 285, 1620, 380)),
    "name_ok_anchor": ("name-stuck-current.png", (1340, 670, 1595, 755)),
    "home_anchor": ("device-home-current-2.png", (2330, 270, 2490, 380)),
    "result_anchor": ("gacha-normal-results-01.png", (1050, 20, 1480, 110)),
    "normal_gacha_anchor": ("gacha-normal.png", (1635, 125, 2385, 285)),
    "limited_gacha_anchor": ("after-close-menu.png", (1510, 105, 2375, 300)),
    "normal_gacha_confirm_anchor": (
        "gacha-normal-confirm.png",
        (895, 130, 1640, 220),
    ),
    "gacha_confirm_ok_anchor": (
        "gacha-normal-confirm.png",
        (1390, 810, 1705, 915),
    ),
    "gacha_skip_anchor": ("after-confirm-abort.png", (2375, 50, 2485, 130)),
    "mission_anchor": ("mission.png", (1050, 125, 1470, 220)),
    "mission_cumulative_anchor": (
        "mission-cumulative-unclaimed.png",
        (1080, 235, 1335, 300),
    ),
    "mission_all_receive_anchor": (
        "mission-cumulative-unclaimed.png",
        (1760, 855, 2055, 940),
    ),
    "reward_popup_close_anchor": (
        "failure-collect_rewards-action-9.png",
        (1110, 825, 1415, 910),
    ),
    "mailbox_anchor": ("mailbox.png", (950, 125, 1570, 220)),
    "mailbox_reward_anchor": ("mailbox.png", (455, 535, 920, 635)),
    "mailbox_all_receive_anchor": ("mailbox.png", (1780, 845, 2075, 930)),
    "ticket_reward_anchor": ("lower-left-reward.png", (380, 75, 740, 170)),
    "ticket_all_receive_anchor": (
        "lower-left-reward.png",
        (1820, 930, 2140, 1015),
    ),
    "generic_close": ("device-home-after-events.png", (2340, 15, 2495, 160)),
    "guided_menu_anchor": ("device-optimized-run-30s.png", (2260, 0, 2520, 155)),
    "guided_open_menu_anchor": (
        "prepare-stuck-live-now.png",
        (420, 190, 770, 280),
    ),
    "guided_formation_anchor": (
        "prepare-stuck-after-free10.png",
        (1420, 850, 1685, 1065),
    ),
    "post_gacha_menu_anchor": (
        "full-prepare-stuck-third.png",
        (2340, 0, 2515, 145),
    ),
    "formation_skip_confirm_anchor": (
        "formation-skip-confirm-live.png",
        (895, 485, 1640, 575),
    ),
    "guided_gacha_anchor": ("device-wrong-tap-stuck.png", (2020, 835, 2390, 1080)),
    "open_menu_anchor": ("reset-stuck-now.png", (1080, 105, 1435, 205)),
    "menu_title_anchor": ("reset-stuck-now.png", (1600, 365, 1915, 475)),
    "overlay_menu_title_anchor": (
        "reset-second-stuck-now.png",
        (1280, 595, 1660, 685),
    ),
    "tutorial_gacha_anchor": (
        "prepare-stuck-after-gacha-fix.png",
        (45, 170, 410, 330),
    ),
    "tutorial_carousel_left_anchor": (
        "prepare-after-name-stuck.png",
        (70, 930, 365, 1080),
    ),
    "tutorial_gacha_confirm_anchor": (
        "device-guided-second-pull-confirm.png",
        (780, 105, 1740, 315),
    ),
    "quest_select_anchor": ("after-quest-skip-limit-now.png", (65, 20, 430, 110)),
    # Reset is deliberately guarded by these screen-specific anchors.  The bot
    # will not advance to the next confirmation when a UI update moves a dialog.
    "title_menu_anchor": ("title-menu.png", (1040, 135, 1480, 230)),
    "player_delete_anchor": ("delete-data-confirm.png", (900, 255, 1620, 370)),
    "delete_prompt_anchor": ("delete-data-enabled.png", (1040, 135, 1480, 230)),
    "delete_enabled_anchor": ("delete-data-enabled.png", (905, 595, 1035, 710)),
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
