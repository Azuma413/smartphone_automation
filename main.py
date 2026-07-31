from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import cv2

from automation import BotConfig, RerollBot
from conditions import evaluate
from utils import AdbClient, DEFAULT_ADB_PATH
from vision import TemplateStore, classify_characters


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="クロエコのリセマラ自動化")
    parser.add_argument("--config", default="config.json", help="設定 JSON のパス")
    parser.add_argument("--adb", default=str(DEFAULT_ADB_PATH), help="adb 実行ファイル")
    parser.add_argument("--serial", help="複数端末接続時のシリアル")
    parser.add_argument("--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="成功までリセマラを継続")
    run.add_argument(
        "--confirm-data-delete",
        action="store_true",
        help="失敗時に対象ゲームのプレイヤーデータを削除することを明示確認",
    )
    sub.add_parser("once", help="1 回だけ実行して条件を判定")
    sub.add_parser("validate", help="設定とテンプレートを検査")
    screen = sub.add_parser("screenshot", help="現在画面を PNG 保存")
    screen.add_argument("output", nargs="?", default="artifacts/screenshot.png")
    probe = sub.add_parser("probe-results", help="現在画面のキャラ判定だけ実行")
    probe.add_argument("image", nargs="?", help="省略時は端末画面を使用")
    condition = sub.add_parser("check-condition", help="取得キャラ ID の終了条件を確認")
    condition.add_argument("characters", nargs="+")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    adb = AdbClient(args.adb, args.serial)
    if args.command == "screenshot":
        adb.require_device()
        image = adb.capture_screen()
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(destination), image):
            raise RuntimeError(f"Could not write {destination}")
        print(destination.resolve())
        return 0

    if args.command == "check-condition":
        print(json.dumps(evaluate(args.characters).__dict__, ensure_ascii=False, indent=2))
        return 0

    config = BotConfig.load(args.config)
    bot = RerollBot(config, adb)
    if args.command == "validate":
        problems = bot.validate()
        if problems:
            print("\n".join(f"ERROR: {problem}" for problem in problems))
            return 1
        print("OK")
        return 0
    if args.command == "probe-results":
        image = cv2.imread(args.image) if args.image else adb.capture_screen()
        if image is None:
            raise RuntimeError("Could not read the result image")
        height, width = image.shape[:2]
        image = cv2.resize(
            image,
            (max(1, width // 2), max(1, height // 2)),
            interpolation=cv2.INTER_AREA,
        )
        store = TemplateStore(config.root, config.raw["templates"], config.reference_resolution)
        found = classify_characters(image, store, config.raw["characters"])
        payload = {"detected": found, "condition": evaluate(found).__dict__}
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    result = bot.run(
        once=args.command == "once",
        allow_reset=getattr(args, "confirm_data_delete", False),
    )
    print(json.dumps(result.__dict__, ensure_ascii=False, indent=2))
    return 0 if result.success else 2


if __name__ == "__main__":
    raise SystemExit(main())
