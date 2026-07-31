"""OpenCV based, deterministic UI and gacha-result recognition."""

from __future__ import annotations

from dataclasses import dataclass
from collections import Counter
from pathlib import Path
import re
import subprocess
from typing import Mapping

import cv2
import numpy as np


@dataclass(frozen=True)
class Match:
    name: str
    score: float
    center: tuple[int, int]
    bounds: tuple[int, int, int, int]


class StoneOcrError(RuntimeError):
    def __init__(self, message: str, readings: list[int] | None = None):
        super().__init__(message)
        self.readings = readings or []


@dataclass(frozen=True)
class TemplateSpec:
    path: Path
    threshold: float = 0.87
    roi: tuple[float, float, float, float] | None = None
    scales: tuple[float, ...] = (1.0,)
    mode: str = "color"


class TemplateStore:
    def __init__(
        self,
        root: Path,
        specs: Mapping[str, Mapping[str, object]],
        reference_resolution: tuple[int, int],
    ):
        self.root = root
        self.reference_resolution = reference_resolution
        self.specs: dict[str, TemplateSpec] = {}
        self._cache: dict[tuple[str, int, int, float], np.ndarray] = {}
        for name, value in specs.items():
            roi = value.get("roi")
            self.specs[name] = TemplateSpec(
                path=root / str(value["path"]),
                threshold=float(value.get("threshold", 0.87)),
                roi=tuple(float(v) for v in roi) if roi else None,  # type: ignore[arg-type]
                scales=tuple(float(v) for v in value.get("scales", [1.0])),
                mode=str(value.get("mode", "color")),
            )

    def validate_files(self) -> list[str]:
        return [name for name, spec in self.specs.items() if not spec.path.is_file()]

    def _load_scaled(self, name: str, screen: np.ndarray, local_scale: float) -> np.ndarray:
        height, width = screen.shape[:2]
        key = (name, width, height, local_scale)
        if key in self._cache:
            return self._cache[key]
        spec = self.specs[name]
        template = cv2.imread(str(spec.path), cv2.IMREAD_COLOR)
        if template is None:
            raise FileNotFoundError(f"Template is missing or invalid: {spec.path}")
        ref_width, ref_height = self.reference_resolution
        scale_x = width / ref_width * local_scale
        scale_y = height / ref_height * local_scale
        if abs(scale_x - 1) > 0.001 or abs(scale_y - 1) > 0.001:
            template = cv2.resize(template, None, fx=scale_x, fy=scale_y, interpolation=cv2.INTER_AREA)
        if spec.mode == "edges":
            template = self._edges(template)
        elif spec.mode != "color":
            raise ValueError(f"Unsupported template mode for {name}: {spec.mode}")
        self._cache[key] = template
        return template

    @staticmethod
    def _edges(image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return cv2.Canny(gray, 70, 170)

    def _prepare_search(self, spec: TemplateSpec, search: np.ndarray) -> np.ndarray:
        return self._edges(search) if spec.mode == "edges" else search

    @staticmethod
    def _roi_bounds(
        roi: tuple[float, float, float, float] | None, shape: tuple[int, ...]
    ) -> tuple[int, int, int, int]:
        height, width = shape[:2]
        if roi is None:
            return 0, 0, width, height
        x1, y1, x2, y2 = roi
        return round(x1 * width), round(y1 * height), round(x2 * width), round(y2 * height)

    def find(self, name: str, screen: np.ndarray, threshold: float | None = None) -> Match | None:
        if name not in self.specs:
            raise KeyError(f"Unknown template: {name}")
        spec = self.specs[name]
        x1, y1, x2, y2 = self._roi_bounds(spec.roi, screen.shape)
        search = self._prepare_search(spec, screen[y1:y2, x1:x2])
        best: Match | None = None
        for local_scale in spec.scales:
            template = self._load_scaled(name, screen, local_scale)
            th, tw = template.shape[:2]
            if search.shape[0] < th or search.shape[1] < tw:
                continue
            scores = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
            _, score, _, location = cv2.minMaxLoc(scores)
            left, top = location[0] + x1, location[1] + y1
            candidate = Match(
                name=name,
                score=float(score),
                center=(left + tw // 2, top + th // 2),
                bounds=(left, top, left + tw, top + th),
            )
            if best is None or candidate.score > best.score:
                best = candidate
        required = spec.threshold if threshold is None else threshold
        if best is None or best.score < required:
            return None
        return best

    def find_all(self, name: str, screen: np.ndarray, threshold: float | None = None) -> list[Match]:
        spec = self.specs[name]
        x1, y1, x2, y2 = self._roi_bounds(spec.roi, screen.shape)
        search = self._prepare_search(spec, screen[y1:y2, x1:x2])
        required = spec.threshold if threshold is None else threshold
        matches: list[Match] = []
        for local_scale in spec.scales:
            template = self._load_scaled(name, screen, local_scale)
            th, tw = template.shape[:2]
            if search.shape[0] < th or search.shape[1] < tw:
                continue
            scores = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
            work = scores.copy()
            while True:
                _, score, _, location = cv2.minMaxLoc(work)
                if score < required:
                    break
                left, top = location
                global_left, global_top = left + x1, top + y1
                candidate = Match(
                    name,
                    float(score),
                    (global_left + tw // 2, global_top + th // 2),
                    (global_left, global_top, global_left + tw, global_top + th),
                )
                # Suppress candidates that overlap a match found at another scale.
                if not any(_intersection_over_union(candidate.bounds, m.bounds) > 0.35 for m in matches):
                    matches.append(candidate)
                suppress_x1, suppress_y1 = max(0, left - tw // 2), max(0, top - th // 2)
                suppress_x2 = min(work.shape[1], left + tw)
                suppress_y2 = min(work.shape[0], top + th)
                work[suppress_y1:suppress_y2, suppress_x1:suppress_x2] = -1
        return matches


def _intersection_over_union(
    first: tuple[int, int, int, int], second: tuple[int, int, int, int]
) -> float:
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    if not intersection:
        return 0.0
    first_area = (first[2] - first[0]) * (first[3] - first[1])
    second_area = (second[2] - second[0]) * (second[3] - second[1])
    return intersection / (first_area + second_area - intersection)


def classify_characters(
    screen: np.ndarray,
    store: TemplateStore,
    characters: Mapping[str, list[str]],
) -> dict[str, float]:
    """Return detected character ids and their best template scores."""
    result: dict[str, float] = {}
    for character, template_names in characters.items():
        scores = [match.score for name in template_names if (match := store.find(name, screen))]
        if scores:
            result[character] = max(scores)
    return result


def read_stone_balance(screen: np.ndarray, executable: str = "tesseract") -> int:
    """Read the free-stone balance; fail closed when OCR results disagree."""
    height, width = screen.shape[:2]
    # The gem icon immediately to the left of the balance is bright enough for
    # Tesseract to mistake it for a leading ``1`` (for example 1,600 became
    # 11,600 on the device).  Crop the right-aligned number only.
    roi = screen[
        round(height * 0.025) : round(height * 0.105),
        round(width * 0.84) : round(width * 0.93),
    ]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=5, fy=5, interpolation=cv2.INTER_CUBIC)
    variants = [gray]
    for threshold in (100, 130, 160, 190, 220):
        binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)[1]
        variants.extend((binary, cv2.bitwise_not(binary)))
    readings: list[int] = []
    for image in variants:
        encoded_ok, encoded = cv2.imencode(".png", image)
        if not encoded_ok:
            continue
        for page_mode in (7, 8):
            try:
                completed = subprocess.run(
                    [
                        executable,
                        "stdin",
                        "stdout",
                        "--psm",
                        str(page_mode),
                        "-c",
                        "tessedit_char_whitelist=0123456789,",
                    ],
                    input=encoded.tobytes(),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    timeout=10,
                    check=False,
                )
            except (FileNotFoundError, subprocess.TimeoutExpired) as error:
                raise StoneOcrError(f"Stone OCR is unavailable: {error}") from error
            digits = re.sub(
                r"\D", "", completed.stdout.decode("utf-8", errors="replace")
            )
            if not digits:
                continue
            value = int(digits)
            if 0 <= value <= 999_900 and value % 100 == 0:
                readings.append(value)
    counts = Counter(readings)
    if not counts:
        raise StoneOcrError("Could not read the stone balance")
    value, votes = counts.most_common(1)[0]
    if votes < 2:
        raise StoneOcrError(f"Stone OCR did not reach consensus: {readings}", readings)
    return value
