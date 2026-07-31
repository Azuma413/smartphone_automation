"""Read exact character ids from the game's local new-acquisition cache."""

from __future__ import annotations

import json
from typing import Iterable, Mapping


SAVE_KEY = "CharaNewGetListSaveData"


def read_new_character_ids(payload: bytes | str) -> set[int]:
    if isinstance(payload, bytes):
        text = payload.decode("utf-8-sig")
    else:
        text = payload.lstrip("\ufeff")
    document = json.loads(text)
    values = dict(zip(document.get("keys", []), document.get("values", [])))
    raw = values.get(SAVE_KEY)
    if not raw:
        return set()
    entry = json.loads(raw)
    return {int(value) for value in entry.get("newGetList", [])}


def map_character_ids(
    ids: Iterable[int], character_ids: Mapping[str, Iterable[int]]
) -> set[str]:
    obtained = set(ids)
    return {
        character
        for character, configured_ids in character_ids.items()
        if obtained.intersection(int(value) for value in configured_ids)
    }
