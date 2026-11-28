"""Construction, encode, and decode benchmark over representative models.

Run with: uv run python benchmarks/bench_encode.py [--repeat N]

Each scenario is timed separately for construction, encoding, and
decoding. A measurement is the best of ``--repeat`` runs (each run
loops long enough to take about 0.2 s), reported in operations per
second, so results are comparable across runs on the same machine.
"""

from __future__ import annotations

import argparse
import time
import uuid
from collections.abc import Callable
from dataclasses import field
from enum import IntEnum
from functools import partial
from typing import Annotated, Any

from binal import (
    UUID,
    Array,
    BinaryModel,
    BitModel,
    Bits,
    Bool1,
    CountOf,
    Float32,
    Int16,
    Int64,
    LengthOf,
    Prefixed,
    Range,
    Sized,
    UInt8,
    UInt16,
    UInt32,
    When,
)


class Packet(BinaryModel, byte_order="big"):
    version: UInt8
    payload: Annotated[bytes, Prefixed(UInt16)]


class Flat(BinaryModel, byte_order="little"):
    a: UInt8
    b: UInt16
    c: UInt32
    d: Int64
    e: Int16
    f: Float32
    g: Annotated[UInt8, Range(0, 100)]


class Kind(IntEnum):
    DATA = 1
    PING = 2


class Point(BinaryModel, byte_order="big"):
    x: Int16
    y: Int16


class Flags(BitModel):
    ready: Bool1
    error: Bool1
    level: Annotated[int, Bits(6)]


class Message(BinaryModel, byte_order="big"):
    kind: Annotated[Kind, UInt8]
    flags: Flags
    ident: UUID
    count: Annotated[UInt8, CountOf("points")] = field(init=False)
    points: Annotated[list[Point], Array("count")]
    size: Annotated[UInt16, LengthOf("name")] = field(init=False)
    name: Annotated[str, Sized("size")]
    extra: Annotated[UInt32 | None, When("kind", equals=Kind.DATA)] = None


class Samples(BinaryModel, byte_order="little"):
    values: Annotated[list[UInt16], Array(count_prefix=UInt16)]


SCENARIOS: dict[str, Callable[[], BinaryModel]] = {
    "packet": lambda: Packet(version=1, payload=b"Hello" * 20),
    "flat": lambda: Flat(a=1, b=2, c=3, d=-4, e=-5, f=0.5, g=50),
    "message": lambda: Message(
        kind=Kind.DATA,
        flags=Flags(ready=True, error=False, level=9),
        ident=uuid.UUID(int=7),
        points=[Point(x=i, y=-i) for i in range(16)],
        name="sensor",
        extra=42,
    ),
    "samples": lambda: Samples(values=list(range(256))),
}


def _rate(fn: Callable[[], Any], repeat: int) -> float:
    loops = 1
    while True:
        start = time.perf_counter()
        for _ in range(loops):
            fn()
        if time.perf_counter() - start >= 0.2:
            break
        loops *= 2
    best = float("inf")
    for _ in range(repeat):
        start = time.perf_counter()
        for _ in range(loops):
            fn()
        best = min(best, time.perf_counter() - start)
    return loops / best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    print(f"{'scenario':<10}{'construct':>14}{'encode':>14}{'decode':>14}  ops/s")
    for name, make in SCENARIOS.items():
        instance = make()
        cls = type(instance)
        data = instance.encode()
        assert cls.decode(data) == instance
        rates = [
            _rate(make, args.repeat),
            _rate(instance.encode, args.repeat),
            _rate(partial(cls.decode, data), args.repeat),
        ]
        print(f"{name:<10}" + "".join(f"{r:>14,.0f}" for r in rates))


if __name__ == "__main__":
    main()
