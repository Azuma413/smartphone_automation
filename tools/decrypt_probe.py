"""Probe AES parameters for locally extracted master-data calibration files."""

from __future__ import annotations

import hashlib
from pathlib import Path

from Crypto.Cipher import AES


def valid_padding(value: bytes) -> bool:
    return bool(value) and 1 <= value[-1] <= 16 and value.endswith(bytes([value[-1]]) * value[-1])


def main() -> None:
    ciphertexts = {
        name: Path(f"artifacts/{name}.bin").read_bytes() for name in ("m_chara", "constant")
    }
    production = Path("artifacts/Production.dat").read_bytes()
    hex_literals = (
        "0d58e99045904672b3ef34b8797d23cb",
        "53546641df1347bc8aa315278a603586",
        "548716b2534a45369ab0c9323fc8b4a8",
        "b9fe706dfc854d7ca109a5e38d7db730",
        "e5e299b2d9e44255b8990bb71af8922d",
        "fccfec2b7369466d88502a9dd38505f4",
        "fcd9651ded40425995dfa6aeb78f1f1c",
    )
    candidates = {
        "production": production,
        "md5-production": hashlib.md5(production).digest(),
        "sha256-production": hashlib.sha256(production).digest(),
        "zero-128": bytes(16),
        "zero-256": bytes(32),
        "metadata-number": b"00000000000000000400000000000000",
        **{f"literal-raw-{value[:4]}": value.encode() for value in hex_literals},
        **{f"literal-hex-{value[:4]}": bytes.fromhex(value) for value in hex_literals},
    }
    iv_candidates = {"zero": bytes(16), "production": production}
    iv_candidates.update({value[:4]: bytes.fromhex(value) for value in hex_literals})
    for name, encrypted in ciphertexts.items():
        clear = AES.new(production, AES.MODE_CBC, bytes(16)).decrypt(encrypted)
        printable = sum(32 <= value < 127 for value in clear) / len(clear)
        print(
            "production-summary",
            name,
            f"printable={printable:.3f}",
            f"tail={clear[-32:].hex()}",
        )
    for key_name, key in candidates.items():
        modes = [("ecb", None), ("cbc-key", key[:16]), ("cbc-prefix", None)]
        modes.extend((f"cbc-{name}", iv) for name, iv in iv_candidates.items())
        for mode_name, fixed_iv in modes:
            results = []
            for name, encrypted in ciphertexts.items():
                payload = encrypted
                if mode_name == "ecb":
                    cipher = AES.new(key, AES.MODE_ECB)
                else:
                    if mode_name == "cbc-key":
                        iv = key[:16]
                    elif mode_name == "cbc-prefix":
                        iv, payload = encrypted[:16], encrypted[16:]
                    else:
                        assert fixed_iv is not None
                        iv = fixed_iv
                    cipher = AES.new(key, AES.MODE_CBC, iv)
                clear = cipher.decrypt(payload)
                results.append((name, valid_padding(clear), clear[:12].hex()))
            if any(valid for _, valid, _ in results):
                print(key_name, mode_name, results)


if __name__ == "__main__":
    main()
