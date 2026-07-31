"""Config-driven reroll state machine."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping

import cv2

from conditions import Evaluation, evaluate
from savedata import map_character_ids, read_new_character_ids
from utils import AdbClient
from vision import StoneOcrError, TemplateStore, classify_characters, read_stone_balance


LOG = logging.getLogger("reroll")


class AutomationError(RuntimeError):
    pass


@dataclass
class BotConfig:
    path: Path
    raw: dict[str, Any]
    package: str
    reference_resolution: tuple[int, int]
    poll_seconds: float
    action_delay: float
    delay_scale: float
    max_attempts: int | None
    max_consecutive_errors: int

    @classmethod
    def load(cls, path: str | Path) -> "BotConfig":
        config_path = Path(path).resolve()
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        runtime = raw.get("runtime", {})
        resolution = raw.get("reference_resolution", [2520, 1080])
        if len(resolution) != 2:
            raise ValueError("reference_resolution must be [width, height]")
        return cls(
            path=config_path,
            raw=raw,
            package=str(raw.get("package", "jp.gree_ent.mushoku")),
            reference_resolution=(int(resolution[0]), int(resolution[1])),
            poll_seconds=float(runtime.get("poll_seconds", 0.7)),
            action_delay=float(runtime.get("action_delay", 0.8)),
            delay_scale=float(runtime.get("delay_scale", 1.0)),
            max_attempts=(
                int(runtime["max_attempts"])
                if runtime.get("max_attempts") is not None
                else None
            ),
            max_consecutive_errors=int(runtime.get("max_consecutive_errors", 8)),
        )

    @property
    def root(self) -> Path:
        return self.path.parent

    @property
    def phases(self) -> Mapping[str, list[dict[str, Any]]]:
        return self.raw.get("phases", {})


class ActionRunner:
    def __init__(
        self,
        adb: AdbClient,
        vision: TemplateStore,
        config: BotConfig,
        artifacts: Path,
    ):
        self.adb = adb
        self.vision = vision
        self.config = config
        self.artifacts = artifacts
        self.obtained: dict[str, float] = {}

    def _check_screen_geometry(self, screen) -> None:
        """Abort before tapping when the device is not in the calibrated orientation."""
        height, width = screen.shape[:2]
        ref_width, ref_height = self.config.reference_resolution
        if width <= height:
            raise AutomationError(
                f"Expected a landscape screen, got {width}x{height}; no tap was sent"
            )
        aspect_error = abs(width / height - ref_width / ref_height) / (ref_width / ref_height)
        if aspect_error > 0.03:
            raise AutomationError(
                f"Screen aspect ratio {width}x{height} differs from calibration "
                f"{ref_width}x{ref_height}; no tap was sent"
            )

    def capture_screen(self):
        screen = self.adb.capture_screen()
        self._check_screen_geometry(screen)
        return screen

    def _sleep(self, action: Mapping[str, Any]) -> None:
        seconds = float(action.get("after", self.config.action_delay))
        time.sleep(max(0.0, seconds * self.config.delay_scale))

    def wait_template(self, name: str, timeout: float, *, gone: bool = False):
        deadline = time.monotonic() + timeout
        best = 0.0
        while time.monotonic() < deadline:
            screen = self.capture_screen()
            match = self.vision.find(name, screen)
            if (match is None) == gone:
                return match, screen
            if match:
                best = max(best, match.score)
            time.sleep(self.config.poll_seconds)
        state = "disappear" if gone else "appear"
        raise AutomationError(
            f"Timed out waiting for template {name!r} to {state} (best={best:.3f})"
        )

    def _tap_template(self, action: Mapping[str, Any], required: bool) -> None:
        name = str(action["template"])
        timeout = float(action.get("timeout", 20 if required else 0))
        if required:
            match, _ = self.wait_template(name, timeout)
        else:
            screen = self.capture_screen()
            match = self.vision.find(name, screen)
        if match:
            self.adb.tap(*match.center)
            self._sleep(action)

    def _tap_first(self, action: Mapping[str, Any]) -> None:
        names = [str(name) for name in action["templates"]]
        deadline = time.monotonic() + float(action.get("timeout", 20))
        while time.monotonic() < deadline:
            screen = self.capture_screen()
            for name in names:
                if match := self.vision.find(name, screen):
                    self.adb.tap(*match.center)
                    self._sleep(action)
                    return
            time.sleep(self.config.poll_seconds)
        raise AutomationError(f"None of these templates appeared: {', '.join(names)}")

    def _wait_first(self, action: Mapping[str, Any]) -> None:
        names = [str(name) for name in action["templates"]]
        deadline = time.monotonic() + float(action.get("timeout", 20))
        while time.monotonic() < deadline:
            screen = self.capture_screen()
            if any(self.vision.find(name, screen) for name in names):
                return
            time.sleep(self.config.poll_seconds)
        raise AutomationError(f"None of these templates appeared: {', '.join(names)}")

    def _tap_until_template(self, action: Mapping[str, Any], attempt: int) -> None:
        template = str(action["template"])
        abort_templates = [str(name) for name in action.get("abort_if", [])]
        point = action["point"]
        deadline = time.monotonic() + float(action.get("timeout", 180))
        interval = float(action.get("interval", 0.45))
        maximum = int(action.get("max_taps", 40))
        taps = 0
        while time.monotonic() < deadline:
            screen = self.capture_screen()
            if self.vision.find(template, screen):
                return
            for abort_template in abort_templates:
                if self.vision.find(abort_template, screen):
                    raise AutomationError(
                        f"Refused to tap: unexpected screen {abort_template!r} appeared "
                        f"before {template!r}"
                    )
            for character, reveal_template in action.get("remember", {}).items():
                if match := self.vision.find(str(reveal_template), screen):
                    character = str(character)
                    self.obtained[character] = max(
                        self.obtained.get(character, 0.0), match.score
                    )
                    LOG.info("Recognized full-screen reveal: %s", character)
            if taps >= maximum:
                guard = action.get("recover_if_stuck_on")
                recovery = action.get("on_stuck", [])
                if guard and recovery and self.vision.find(str(guard), screen):
                    LOG.warning(
                        "Gacha reveal remained after %d taps; applying guarded recovery",
                        maximum,
                    )
                    for nested in recovery:
                        self.run_action(nested, attempt)
                    return
                raise AutomationError(
                    f"Stopped after {maximum} taps without seeing template {template!r}"
                )
            self.adb.tap_normalized(float(point[0]), float(point[1]), screen.shape)
            taps += 1
            time.sleep(interval)
        raise AutomationError(f"Timed out tapping until template {template!r} appeared")

    def _tap_points_until_template(self, action: Mapping[str, Any]) -> None:
        template = str(action["template"])
        points = action["points"]
        if not points:
            raise ValueError("tap_points_until_template requires at least one point")
        deadline = time.monotonic() + float(action.get("timeout", 180))
        interval = float(action.get("interval", 0.65))
        index = 0
        while time.monotonic() < deadline:
            screen = self.capture_screen()
            if self.vision.find(template, screen):
                return
            point = points[index % len(points)]
            self.adb.tap_normalized(float(point[0]), float(point[1]), screen.shape)
            index += 1
            time.sleep(interval)
        raise AutomationError(f"Timed out tapping points until template {template!r} appeared")

    def _close_result(self, action: Mapping[str, Any]) -> None:
        template = str(action.get("template", "result_anchor"))
        points = action.get("points", [[0.410, 0.898], [0.500, 0.898]])
        interval = float(action.get("interval", 0.35))
        for point in points:
            screen = self.capture_screen()
            if not self.vision.find(template, screen):
                self._sleep(action)
                return
            self.adb.tap_normalized(float(point[0]), float(point[1]), screen.shape)
            time.sleep(interval)
        screen = self.capture_screen()
        if self.vision.find(template, screen):
            raise AutomationError("Gacha result remained after all configured close points")
        self._sleep(action)

    def _tap_while_present(self, action: Mapping[str, Any]) -> None:
        name = str(action["template"])
        maximum = int(action.get("max", 20))
        for _ in range(maximum):
            screen = self.capture_screen()
            match = self.vision.find(name, screen)
            if not match:
                return
            self.adb.tap(*match.center)
            self._sleep(action)
        raise AutomationError(f"Template {name!r} remained after {maximum} taps")

    def _classify(self, action: Mapping[str, Any], attempt: int) -> None:
        screen = self.capture_screen()
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        label = str(action.get("label", "gacha"))
        destination = self.artifacts / f"attempt-{attempt:05d}-{label}-{timestamp}.png"
        cv2.imwrite(str(destination), screen)
        characters = self.config.raw.get("characters", {})
        height, width = screen.shape[:2]
        recognition_screen = cv2.resize(
            screen,
            (max(1, width // 2), max(1, height // 2)),
            interpolation=cv2.INTER_AREA,
        )
        found = classify_characters(recognition_screen, self.vision, characters)
        savedata_path = self.config.raw.get("savedata_path")
        configured_ids = self.config.raw.get("character_ids", {})
        if savedata_path and configured_ids:
            ids = read_new_character_ids(self.adb.read_file(str(savedata_path)))
            found_by_id = map_character_ids(ids, configured_ids)
            found.update({character: 1.0 for character in found_by_id})
            configured_values = {
                int(value) for values in configured_ids.values() for value in values
            }
            unknown_ids = sorted(ids - configured_values)
            LOG.info("Local character ids: %s; unmapped=%s", sorted(ids), unknown_ids)
        self.obtained.update(found)
        LOG.info("Recognized %s: %s", label, found or "no configured target")

    def run_action(self, action: Mapping[str, Any], attempt: int) -> None:
        kind = str(action["type"])
        if kind == "launch":
            if action.get("force_stop", True):
                self.adb.force_stop(self.config.package)
            self.adb.launch(self.config.package)
            self._sleep(action)
        elif kind == "sleep":
            time.sleep(float(action["seconds"]))
        elif kind == "wait":
            self.wait_template(str(action["template"]), float(action.get("timeout", 60)))
        elif kind == "wait_gone":
            self.wait_template(
                str(action["template"]), float(action.get("timeout", 60)), gone=True
            )
        elif kind == "tap_template":
            self._tap_template(action, required=True)
        elif kind == "tap_if_present":
            self._tap_template(action, required=False)
        elif kind == "tap_while_present":
            self._tap_while_present(action)
        elif kind == "tap_first":
            self._tap_first(action)
        elif kind == "wait_first":
            self._wait_first(action)
        elif kind == "tap_until_template":
            self._tap_until_template(action, attempt)
        elif kind == "tap_points_until_template":
            self._tap_points_until_template(action)
        elif kind == "close_result":
            self._close_result(action)
        elif kind == "tap":
            screen = self.capture_screen()
            point = action["point"]
            self.adb.tap_normalized(float(point[0]), float(point[1]), screen.shape)
            self._sleep(action)
        elif kind == "swipe":
            screen = self.capture_screen()
            height, width = screen.shape[:2]
            start, end = action["start"], action["end"]
            self.adb.swipe(
                (round(float(start[0]) * width), round(float(start[1]) * height)),
                (round(float(end[0]) * width), round(float(end[1]) * height)),
                int(action.get("duration_ms", 400)),
            )
            self._sleep(action)
        elif kind == "keyevent":
            self.adb.keyevent(str(action["key"]))
            self._sleep(action)
        elif kind == "classify_results":
            self._classify(action, attempt)
        elif kind == "mark_characters":
            for character in action["characters"]:
                self.obtained[str(character)] = 1.0
            LOG.info("Known rewards acquired: %s", action["characters"])
        elif kind == "repeat":
            for _ in range(int(action["count"])):
                for nested in action["actions"]:
                    self.run_action(nested, attempt)
        elif kind == "repeat_while_stones":
            cost = int(action.get("cost", 300))
            for _ in range(int(action.get("max", 1))):
                screen = self.capture_screen()
                try:
                    balance = read_stone_balance(
                        screen,
                        str(self.config.raw.get("tesseract_executable", "tesseract")),
                    )
                except StoneOcrError as error:
                    if error.readings and max(error.readings) < cost:
                        LOG.warning(
                            "Stone OCR had no consensus, but every candidate is below "
                            "the %d-stone cost; stopping without tapping: %s",
                            cost,
                            error.readings,
                        )
                        break
                    raise
                LOG.info("Stone balance before single pull: %d", balance)
                if balance < cost:
                    break
                for nested in action["actions"]:
                    self.run_action(nested, attempt)
        else:
            raise ValueError(f"Unknown action type: {kind}")

    def run_phase(self, name: str, attempt: int, *, optional: bool = False) -> None:
        actions = self.config.phases.get(name)
        if actions is None:
            if optional:
                return
            raise ValueError(f"Missing phase in config: {name}")
        LOG.info("Phase: %s", name)
        for index, action in enumerate(actions, start=1):
            try:
                self.run_action(action, attempt)
            except Exception as error:
                failure_path = self.artifacts / f"failure-{name}-action-{index}.png"
                try:
                    cv2.imwrite(str(failure_path), self.capture_screen())
                    location = f"; screen={failure_path}"
                except Exception:
                    location = ""
                raise AutomationError(
                    f"Phase {name}, action {index}: {error}{location}"
                ) from error


class RerollBot:
    REQUIRED_PHASES = ("prepare", "collect_rewards", "normal_gacha", "limited_gacha", "reset")

    def __init__(self, config: BotConfig, adb: AdbClient):
        self.config = config
        self.adb = adb
        self.artifacts = config.root / str(config.raw.get("artifacts_dir", "artifacts"))
        self.artifacts.mkdir(parents=True, exist_ok=True)
        self.vision = TemplateStore(
            config.root,
            config.raw.get("templates", {}),
            config.reference_resolution,
        )
        self.runner = ActionRunner(adb, self.vision, config, self.artifacts)

    def validate(self) -> list[str]:
        problems: list[str] = []
        missing_files = self.vision.validate_files()
        if missing_files:
            problems.append("Missing template files: " + ", ".join(missing_files))
        for phase in self.REQUIRED_PHASES:
            if phase not in self.config.phases:
                problems.append(f"Missing phase: {phase}")
        configured_templates = set(self.config.raw.get("templates", {}))
        for character, names in self.config.raw.get("characters", {}).items():
            for name in names:
                if name not in configured_templates:
                    problems.append(f"Character {character} refers to unknown template {name}")
        for phase_name, actions in self.config.phases.items():
            self._validate_actions(phase_name, actions, configured_templates, problems)

        reset_waits = [
            str(action.get("template"))
            for action in self.config.phases.get("reset", [])
            if action.get("type") == "wait"
        ]
        required_guards = [
            "title_start",
            "title_menu_anchor",
            "player_delete_anchor",
            "delete_prompt_anchor",
            "delete_enabled_anchor",
        ]
        position = 0
        for guard in reset_waits:
            if position < len(required_guards) and guard == required_guards[position]:
                position += 1
        if position != len(required_guards):
            problems.append(
                "Reset phase is missing ordered screen guards: "
                + " -> ".join(required_guards)
            )
        return problems

    def _validate_actions(
        self,
        phase_name: str,
        actions: Iterable[Mapping[str, Any]],
        configured_templates: set[str],
        problems: list[str],
        prefix: str = "",
    ) -> None:
        known = {
            "launch",
            "sleep",
            "wait",
            "wait_gone",
            "tap_template",
            "tap_if_present",
            "tap_while_present",
            "tap_first",
            "wait_first",
            "tap_until_template",
            "tap_points_until_template",
            "close_result",
            "tap",
            "swipe",
            "keyevent",
            "classify_results",
            "mark_characters",
            "repeat",
            "repeat_while_stones",
        }
        for index, action in enumerate(actions, start=1):
            label = f"{phase_name} action {prefix}{index}"
            kind = str(action.get("type", ""))
            if kind not in known:
                problems.append(f"{label} has unknown type {kind!r}")
                continue
            for field in ("template",):
                if field in action and str(action[field]) not in configured_templates:
                    problems.append(f"{label} refers to unknown template {action[field]}")
            if kind in {"tap_first", "wait_first"}:
                for template in action.get("templates", []):
                    if str(template) not in configured_templates:
                        problems.append(f"{label} refers to unknown template {template}")
            for template in action.get("remember", {}).values():
                if str(template) not in configured_templates:
                    problems.append(f"{label} refers to unknown template {template}")
            guard = action.get("recover_if_stuck_on")
            if guard and str(guard) not in configured_templates:
                problems.append(f"{label} refers to unknown template {guard}")
            for template in action.get("abort_if", []):
                if str(template) not in configured_templates:
                    problems.append(f"{label} refers to unknown template {template}")
            if kind in {"tap", "tap_until_template"}:
                point = action.get("point", [])
                if len(point) != 2 or any(not 0 <= float(value) <= 1 for value in point):
                    problems.append(f"{label} point must contain two values from 0 to 1")
            if kind == "tap_points_until_template":
                points = action.get("points", [])
                if not points:
                    problems.append(f"{label} must contain at least one point")
                for point in points:
                    if len(point) != 2 or any(not 0 <= float(value) <= 1 for value in point):
                        problems.append(f"{label} points must contain values from 0 to 1")
            if kind == "close_result":
                for point in action.get("points", [[0.410, 0.898], [0.500, 0.898]]):
                    if len(point) != 2 or any(not 0 <= float(value) <= 1 for value in point):
                        problems.append(f"{label} points must contain values from 0 to 1")
            if kind == "swipe":
                for field in ("start", "end"):
                    point = action.get(field, [])
                    if len(point) != 2 or any(not 0 <= float(value) <= 1 for value in point):
                        problems.append(f"{label} {field} must contain two values from 0 to 1")
            if kind in {"repeat", "repeat_while_stones"}:
                self._validate_actions(
                    phase_name,
                    action.get("actions", []),
                    configured_templates,
                    problems,
                    prefix=f"{index}.",
                )
            if kind == "tap_until_template" and action.get("on_stuck"):
                self._validate_actions(
                    phase_name,
                    action.get("on_stuck", []),
                    configured_templates,
                    problems,
                    prefix=f"{index}.stuck.",
                )

    def _write_report(self, attempt: int, result: Evaluation) -> Path:
        report = {
            "finished_at": datetime.now().astimezone().isoformat(),
            "attempt": attempt,
            "success": result.success,
            "route": result.route,
            "obtained": sorted(self.runner.obtained),
            "scores": self.runner.obtained,
            "missing": list(result.missing),
        }
        destination = self.artifacts / "latest-result.json"
        destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return destination

    def run(self, *, once: bool = False, allow_reset: bool = False) -> Evaluation:
        problems = self.validate()
        if problems:
            raise AutomationError("Configuration is not runnable:\n- " + "\n- ".join(problems))
        if not once and not allow_reset:
            raise AutomationError(
                "Continuous mode deletes player data after a failed attempt. "
                "Restart with --confirm-data-delete only after testing `once`."
            )
        self.adb.require_device()

        attempt = 1
        consecutive_errors = 0
        while self.config.max_attempts is None or attempt <= self.config.max_attempts:
            self.runner.obtained = {}
            try:
                LOG.info("===== Attempt %d =====", attempt)
                for phase in ("prepare", "collect_rewards", "normal_gacha", "limited_gacha"):
                    self.runner.run_phase(phase, attempt)
                result = evaluate(self.runner.obtained)
                report = self._write_report(attempt, result)
                LOG.info("Result: %s; missing=%s; report=%s", result, result.missing, report)
                if result.success or once:
                    return result
                self.runner.run_phase("reset", attempt)
                consecutive_errors = 0
                attempt += 1
            except Exception:
                consecutive_errors += 1
                screen = self.runner.capture_screen()
                cv2.imwrite(str(self.artifacts / f"error-attempt-{attempt:05d}.png"), screen)
                LOG.exception(
                    "Attempt %d failed (%d/%d consecutive errors)",
                    attempt,
                    consecutive_errors,
                    self.config.max_consecutive_errors,
                )
                # A one-shot verification must expose the first failing state.
                # Relaunching here previously hid name-entry failures and made
                # the app appear to restart by itself.
                if once:
                    raise
                if consecutive_errors >= self.config.max_consecutive_errors:
                    raise
                self.runner.run_phase("recover", attempt, optional=True)
        raise AutomationError("Maximum number of attempts reached without satisfying the condition")
