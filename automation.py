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
from vision import TemplateStore, classify_characters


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

    def _sleep(self, action: Mapping[str, Any]) -> None:
        time.sleep(float(action.get("after", self.config.action_delay)))

    def wait_template(self, name: str, timeout: float, *, gone: bool = False):
        deadline = time.monotonic() + timeout
        best = 0.0
        while time.monotonic() < deadline:
            screen = self.adb.capture_screen()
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
            screen = self.adb.capture_screen()
            match = self.vision.find(name, screen)
        if match:
            self.adb.tap(*match.center)
            self._sleep(action)

    def _tap_first(self, action: Mapping[str, Any]) -> None:
        names = [str(name) for name in action["templates"]]
        deadline = time.monotonic() + float(action.get("timeout", 20))
        while time.monotonic() < deadline:
            screen = self.adb.capture_screen()
            for name in names:
                if match := self.vision.find(name, screen):
                    self.adb.tap(*match.center)
                    self._sleep(action)
                    return
            time.sleep(self.config.poll_seconds)
        raise AutomationError(f"None of these templates appeared: {', '.join(names)}")

    def _tap_while_present(self, action: Mapping[str, Any]) -> None:
        name = str(action["template"])
        maximum = int(action.get("max", 20))
        for _ in range(maximum):
            screen = self.adb.capture_screen()
            match = self.vision.find(name, screen)
            if not match:
                return
            self.adb.tap(*match.center)
            self._sleep(action)
        raise AutomationError(f"Template {name!r} remained after {maximum} taps")

    def _classify(self, action: Mapping[str, Any], attempt: int) -> None:
        screen = self.adb.capture_screen()
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        label = str(action.get("label", "gacha"))
        destination = self.artifacts / f"attempt-{attempt:05d}-{label}-{timestamp}.png"
        cv2.imwrite(str(destination), screen)
        characters = self.config.raw.get("characters", {})
        found = classify_characters(screen, self.vision, characters)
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
        elif kind == "keep_awake":
            self.adb.keep_awake()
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
        elif kind == "tap":
            screen = self.adb.capture_screen()
            point = action["point"]
            self.adb.tap_normalized(float(point[0]), float(point[1]), screen.shape)
            self._sleep(action)
        elif kind == "swipe":
            screen = self.adb.capture_screen()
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
                raise AutomationError(f"Phase {name}, action {index}: {error}") from error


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
        return problems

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

    def run(self, *, once: bool = False) -> Evaluation:
        self.adb.require_device()
        problems = self.validate()
        if problems:
            raise AutomationError("Configuration is not runnable:\n- " + "\n- ".join(problems))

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
                screen = self.adb.capture_screen()
                cv2.imwrite(str(self.artifacts / f"error-attempt-{attempt:05d}.png"), screen)
                LOG.exception(
                    "Attempt %d failed (%d/%d consecutive errors)",
                    attempt,
                    consecutive_errors,
                    self.config.max_consecutive_errors,
                )
                if consecutive_errors >= self.config.max_consecutive_errors:
                    raise
                self.runner.run_phase("recover", attempt, optional=True)
        raise AutomationError("Maximum number of attempts reached without satisfying the condition")
