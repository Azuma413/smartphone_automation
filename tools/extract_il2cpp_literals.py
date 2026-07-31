"""Inspect IL2CPP string literals while calibrating encrypted game master data."""

from __future__ import annotations

import argparse
import re
import struct
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("metadata")
    parser.add_argument("--contains", action="append", default=[])
    parser.add_argument("--keys", action="store_true")
    args = parser.parse_args()
    content = Path(args.metadata).read_bytes()
    if struct.unpack_from("<I", content)[0] != 0xFAB11BAF:
        raise ValueError("Not an IL2CPP global-metadata file")
    table_offset, table_size, data_offset, _ = struct.unpack_from("<4I", content, 8)
    needles = tuple(value.lower() for value in args.contains)
    for position in range(table_offset, table_offset + table_size, 8):
        length, relative_offset = struct.unpack_from("<II", content, position)
        raw = content[data_offset + relative_offset : data_offset + relative_offset + length]
        try:
            value = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if needles and not any(needle in value.lower() for needle in needles):
            continue
        if args.keys and not (
            len(value) in {16, 24, 32, 44, 48, 64}
            and re.fullmatch(r"[A-Za-z0-9+/=_-]+", value)
        ):
            continue
        print(repr(value))


if __name__ == "__main__":
    main()
