"""ADB primitives used by the reroll automation.

The module intentionally has no game-specific coordinates.  All screen positions
live in ``config.json`` and are expressed as normalized (0.0 .. 1.0) values.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
DEFAULT_ADB_PATH = ROOT / "scrcpy" / "adb.exe"


class AdbError(RuntimeError):
    pass


@dataclass(frozen=True)
class DeviceInfo:
    serial: str
    state: str


class AdbClient:
    def __init__(self, adb_path: str | Path = DEFAULT_ADB_PATH, serial: str | None = None):
        self.adb_path = str(Path(adb_path))
        self.serial = serial

    def _base(self) -> list[str]:
        command = [self.adb_path]
        if self.serial:
            command += ["-s", self.serial]
        return command

    def run(
        self,
        args: Sequence[str],
        *,
        binary: bool = False,
        timeout: float = 30,
        check: bool = True,
    ) -> bytes | str:
        completed = subprocess.run(
            [*self._base(), *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
        if check and completed.returncode:
            error = completed.stderr.decode("utf-8", errors="replace").strip()
            raise AdbError(error or f"adb exited with {completed.returncode}")
        if binary:
            return completed.stdout
        return completed.stdout.decode("utf-8", errors="replace")

    def devices(self) -> list[DeviceInfo]:
        output = str(self.run(["devices"]))
        devices: list[DeviceInfo] = []
        for line in output.splitlines()[1:]:
            fields = line.split()
            if len(fields) >= 2:
                devices.append(DeviceInfo(fields[0], fields[1]))
        return devices

    def require_device(self) -> str:
        devices = [device for device in self.devices() if device.state == "device"]
        if self.serial:
            if not any(device.serial == self.serial for device in devices):
                raise AdbError(f"ADB device {self.serial!r} is not ready")
            return self.serial
        if len(devices) != 1:
            found = ", ".join(f"{d.serial}({d.state})" for d in self.devices()) or "none"
            raise AdbError(f"Expected exactly one authorized device; found: {found}")
        self.serial = devices[0].serial
        return self.serial

    def capture_screen(self) -> np.ndarray:
        raw = self.run(["exec-out", "screencap", "-p"], binary=True, timeout=30)
        assert isinstance(raw, bytes)
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise AdbError("Could not decode the device screenshot")
        return image

    def read_file(self, remote_path: str) -> bytes:
        raw = self.run(["exec-out", "cat", remote_path], binary=True, timeout=30)
        assert isinstance(raw, bytes)
        return raw

    def shell(self, *args: str, timeout: float = 30) -> str:
        return str(self.run(["shell", *args], timeout=timeout))

    def tap(self, x: int, y: int) -> None:
        self.shell("input", "tap", str(int(x)), str(int(y)))

    def tap_normalized(self, x: float, y: float, shape: tuple[int, ...]) -> None:
        height, width = shape[:2]
        self.tap(round(x * width), round(y * height))

    def tap_multi(self, coordinates: Iterable[tuple[int, int]]) -> None:
        # Send separate argument-safe commands.  ADB shell command concatenation is
        # faster but makes validation and error reporting much less reliable.
        for x, y in coordinates:
            self.tap(x, y)

    def swipe(self, start: tuple[int, int], end: tuple[int, int], duration_ms: int = 400) -> None:
        self.shell(
            "input",
            "swipe",
            str(start[0]),
            str(start[1]),
            str(end[0]),
            str(end[1]),
            str(duration_ms),
        )

    def keyevent(self, key: str) -> None:
        self.shell("input", "keyevent", key)

    def keep_awake(self) -> None:
        self.shell("svc", "power", "stayon", "usb")
        self.keyevent("KEYCODE_WAKEUP")

    def launch(self, package: str) -> None:
        self.shell("monkey", "-p", package, "-c", "android.intent.category.LAUNCHER", "1")

    def force_stop(self, package: str) -> None:
        self.shell("am", "force-stop", package)


_default_client = AdbClient()


def capture_screen() -> np.ndarray:
    """Backward-compatible helper for the original notebook."""
    return _default_client.capture_screen()


def tap(x: int, y: int) -> None:
    _default_client.tap(x, y)


def tap_multi(coordinates: Iterable[tuple[int, int]]) -> None:
    _default_client.tap_multi(coordinates)
