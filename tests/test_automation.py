import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np

from automation import ActionRunner, AutomationError, BotConfig, RerollBot
from vision import StoneOcrError, TemplateStore


ROOT = Path(__file__).resolve().parents[1]


class NeverCalledAdb:
    def require_device(self):
        raise AssertionError("ADB must not be contacted before reset confirmation")


class CountingAdb:
    def __init__(self):
        self.keys = []

    def capture_screen(self):
        return np.zeros((1080, 2520, 3), dtype=np.uint8)

    def keyevent(self, key):
        self.keys.append(key)


class AutomationSafetyTests(unittest.TestCase):
    def test_continuous_run_requires_explicit_delete_confirmation(self):
        bot = RerollBot(BotConfig.load(ROOT / "config.json"), NeverCalledAdb())
        with self.assertRaisesRegex(AutomationError, "confirm-data-delete"):
            bot.run()

    def test_portrait_screen_is_rejected_before_tapping(self):
        config = BotConfig.load(ROOT / "config.json")
        store = TemplateStore(ROOT, config.raw["templates"], config.reference_resolution)
        runner = ActionRunner(NeverCalledAdb(), store, config, ROOT / "artifacts")
        with self.assertRaisesRegex(AutomationError, "landscape"):
            runner._check_screen_geometry(np.zeros((1080, 720, 3), dtype=np.uint8))

    def test_shipped_configuration_has_all_reset_guards(self):
        bot = RerollBot(BotConfig.load(ROOT / "config.json"), NeverCalledAdb())
        self.assertEqual(bot.validate(), [])

    def test_mailbox_star4_eris_is_not_marked_as_target_star5(self):
        config = BotConfig.load(ROOT / "config.json")
        marked = [
            character
            for action in config.phases["collect_rewards"]
            if action.get("type") == "mark_characters"
            for character in action.get("characters", [])
        ]
        self.assertNotIn("eris", marked)

    @patch("automation.read_stone_balance", side_effect=[700, 400, 200])
    def test_repeat_while_stones_stops_below_cost(self, _read_balance):
        config = BotConfig.load(ROOT / "config.json")
        adb = CountingAdb()
        runner = ActionRunner(adb, object(), config, ROOT / "artifacts")
        runner.run_action(
            {
                "type": "repeat_while_stones",
                "cost": 300,
                "max": 6,
                "actions": [{"type": "keyevent", "key": "BACK", "after": 0}],
            },
            1,
        )
        self.assertEqual(adb.keys, ["BACK", "BACK"])

    @patch(
        "automation.read_stone_balance",
        side_effect=StoneOcrError("no consensus", [200]),
    )
    def test_ambiguous_below_cost_balance_stops_without_tapping(self, _read_balance):
        config = BotConfig.load(ROOT / "config.json")
        adb = CountingAdb()
        runner = ActionRunner(adb, object(), config, ROOT / "artifacts")
        runner.run_action(
            {
                "type": "repeat_while_stones",
                "cost": 300,
                "max": 6,
                "actions": [{"type": "keyevent", "key": "BACK", "after": 0}],
            },
            1,
        )
        self.assertEqual(adb.keys, [])


if __name__ == "__main__":
    unittest.main()
