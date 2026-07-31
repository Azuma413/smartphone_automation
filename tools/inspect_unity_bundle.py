"""Small UnityPy helper used only while calibrating game master data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import UnityPy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle")
    parser.add_argument("--contains", action="append", default=[])
    parser.add_argument("--dump", type=int)
    parser.add_argument("--export-text")
    parser.add_argument("--output")
    args = parser.parse_args()
    needles = tuple(value.lower() for value in args.contains)
    environment = UnityPy.load(args.bundle)
    for obj in environment.objects:
        if args.dump is not None and obj.path_id == args.dump:
            print(json.dumps(obj.read_typetree(), ensure_ascii=False, indent=2, default=str))
            return
        if obj.type.name not in {"TextAsset", "MonoBehaviour", "Texture2D", "Sprite"}:
            continue
        try:
            data = obj.read()
            name = str(getattr(data, "m_Name", ""))
        except Exception:
            continue
        if args.export_text == name:
            if not args.output:
                raise SystemExit("--export-text requires --output")
            payload = data.m_Script
            if isinstance(payload, str):
                payload = payload.encode("utf-8", errors="surrogateescape")
            Path(args.output).write_bytes(bytes(payload))
            print(args.output)
            return
        if args.export_text:
            continue
        if needles and not any(needle in name.lower() for needle in needles):
            continue
        print(obj.path_id, obj.type.name, name)


if __name__ == "__main__":
    main()
