"""Pure reroll completion rules, kept separate so they are easy to test."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class Evaluation:
    success: bool
    route: str | None
    missing: tuple[str, ...]


def evaluate(obtained: Iterable[str]) -> Evaluation:
    have = set(obtained)
    swimsuit = "swimsuit_sylphiette"

    eris_missing = [name for name in (swimsuit,) if name not in have]
    if "eris" not in have:
        eris_missing.insert(0, "eris")
    if not ({"talhand", "rudeus"} & have):
        eris_missing.append("talhand_or_rudeus")
    if not eris_missing:
        return Evaluation(True, "eris", ())

    warrior_missing = [name for name in ("elinalise", swimsuit) if name not in have]
    if not ({"ghislaine", "sara"} & have):
        warrior_missing.insert(0, "ghislaine_or_sara")
    if not warrior_missing:
        route = "ghislaine" if "ghislaine" in have else "sara"
        return Evaluation(True, route, ())

    # Report the closer route to make logs useful while tuning probabilities.
    missing = eris_missing if len(eris_missing) <= len(warrior_missing) else warrior_missing
    return Evaluation(False, None, tuple(missing))
