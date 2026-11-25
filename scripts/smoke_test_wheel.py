"""Smoke test the built wheel in an isolated environment.

Usage: python scripts/smoke_test_wheel.py <version>

Run inside a fresh virtual environment with only the built wheel
installed, so the test proves the wheel is self-contained and importable.
"""

from __future__ import annotations

import sys
from typing import Annotated

import binal
from binal import BinaryModel, Prefixed, UInt8, UInt16


class Packet(BinaryModel, byte_order="big"):
    version: UInt8
    payload: Annotated[bytes, Prefixed(UInt16)]


def main(version: str) -> None:
    if binal.__version__ != version:
        print(
            f"smoke_test_wheel: FAIL: binal.__version__ is {binal.__version__!r}, "
            f"expected {version!r}",
            file=sys.stderr,
        )
        sys.exit(1)
    packet = Packet(version=1, payload=b"Hello")
    encoded = packet.encode()
    if encoded != b"\x01\x00\x05Hello":
        print(
            f"smoke_test_wheel: FAIL: unexpected encoding {encoded!r}", file=sys.stderr
        )
        sys.exit(1)
    decoded = Packet.decode(encoded)
    if decoded != packet:
        print(
            f"smoke_test_wheel: FAIL: round-trip mismatch {decoded!r} != {packet!r}",
            file=sys.stderr,
        )
        sys.exit(1)
    print(
        f"smoke_test_wheel: OK: binal {version} imports and round-trips from the wheel"
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: python scripts/smoke_test_wheel.py <version>", file=sys.stderr)
        sys.exit(2)
    main(sys.argv[1])
