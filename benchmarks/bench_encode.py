"""Simple encode/decode benchmark.

Run with: uv run python benchmarks/bench_encode.py
"""

import time
from typing import Annotated

from binal import BinaryModel, Prefixed, UInt8, UInt16


class Packet(BinaryModel, byte_order="big"):
    version: UInt8
    payload: Annotated[bytes, Prefixed(UInt16)]


def main() -> None:
    packet = Packet(version=1, payload=b"Hello" * 20)
    data = packet.encode()
    iterations = 20_000

    start = time.perf_counter()
    for _ in range(iterations):
        packet.encode()
    encode_elapsed = time.perf_counter() - start

    start = time.perf_counter()
    for _ in range(iterations):
        Packet.decode(data)
    decode_elapsed = time.perf_counter() - start

    print(f"encode: {iterations / encode_elapsed:,.0f} ops/s")
    print(f"decode: {iterations / decode_elapsed:,.0f} ops/s")


if __name__ == "__main__":
    main()
