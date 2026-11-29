"""Binal against ``struct`` and Construct on equivalent formats.

Run with:

    uv run --with construct python benchmarks/bench_compare.py [--repeat N]

Each scenario is implemented three ways -- hand-written ``struct``
code, a Construct declaration, and a Binal model -- and the three must
produce identical bytes and decode to equal values before anything is
timed. ``struct`` is the floor: code written for one format, with no
validation, no error paths, and no declaration to interpret. Construct
is the declarative library Binal is most often compared with.

A measurement is the best of ``--repeat`` runs, each long enough to
take about 0.2 s, reported in operations per second.
"""

from __future__ import annotations

import argparse
import struct
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Annotated, Any

import construct as c

from binal import (
    Array,
    BinaryModel,
    CountOf,
    Float32,
    Int16,
    Int64,
    Prefixed,
    UInt8,
    UInt16,
    UInt32,
)

# -- packet: a version byte and a length-prefixed payload ------------------


class Packet(BinaryModel, byte_order="big"):
    version: UInt8
    payload: Annotated[bytes, Prefixed(UInt16)]


PacketC = c.Struct(
    "version" / c.Int8ub, "payload" / c.Prefixed(c.Int16ub, c.GreedyBytes)
)


def packet_pack(version: int, payload: bytes) -> bytes:
    return struct.pack(">BH", version, len(payload)) + payload


def packet_unpack(data: bytes) -> tuple[int, bytes]:
    version, n = struct.unpack_from(">BH", data)
    return version, data[3 : 3 + n]


# -- flat: seven fixed-width scalars --------------------------------------


class Flat(BinaryModel, byte_order="little"):
    a: UInt8
    b: UInt16
    c: UInt32
    d: Int64
    e: Int16
    f: Float32
    g: UInt8


FlatC = c.Struct(
    "a" / c.Int8ul,
    "b" / c.Int16ul,
    "c" / c.Int32ul,
    "d" / c.Int64sl,
    "e" / c.Int16sl,
    "f" / c.Float32l,
    "g" / c.Int8ul,
)
FLAT = struct.Struct("<BHIqhfB")

# -- points: a counted array of structs -----------------------------------


class Point(BinaryModel, byte_order="big"):
    x: Int16
    y: Int16


class Points(BinaryModel, byte_order="big"):
    count: Annotated[UInt8, CountOf("points")] = field(init=False)
    points: Annotated[list[Point], Array("count")]


PointsC = c.PrefixedArray(c.Int8ub, c.Struct("x" / c.Int16sb, "y" / c.Int16sb))
POINT = struct.Struct(">hh")


def points_pack(points: list[tuple[int, int]]) -> bytes:
    return bytes([len(points)]) + b"".join(POINT.pack(x, y) for x, y in points)


def points_unpack(data: bytes) -> list[tuple[int, int]]:
    return [POINT.unpack_from(data, 1 + 4 * i) for i in range(data[0])]


# -- samples: 256 little-endian u16 ----------------------------------------


class Samples(BinaryModel, byte_order="little"):
    values: Annotated[list[UInt16], Array(count_prefix=UInt16)]


SamplesC = c.PrefixedArray(c.Int16ul, c.Int16ul)


def samples_pack(values: list[int]) -> bytes:
    return struct.pack(f"<H{len(values)}H", len(values), *values)


def samples_unpack(data: bytes) -> list[int]:
    (n,) = struct.unpack_from("<H", data)
    return list(struct.unpack_from(f"<{n}H", data, 2))


# -- scenarios -------------------------------------------------------------


@dataclass
class Impl:
    encode: Callable[[], bytes]
    decode: Callable[[bytes], Any]
    #: The decoded value in a form all three share, for the equality check.
    plain: Callable[[Any], Any]


def scenarios() -> dict[str, dict[str, Impl]]:
    payload = b"Hello" * 20
    flat = (1, 2, 3, -4, -5, 0.5, 50)
    pts = [(i, -i) for i in range(16)]
    vals = list(range(256))
    flat_names = "abcdefg"
    return {
        "packet": {
            "struct": Impl(
                lambda: packet_pack(1, payload), packet_unpack, lambda v: (v[0], v[1])
            ),
            "construct": Impl(
                lambda: PacketC.build({"version": 1, "payload": payload}),
                PacketC.parse,
                lambda v: (v.version, v.payload),
            ),
            "binal": Impl(
                Packet(version=1, payload=payload).encode,
                Packet.decode,
                lambda v: (v.version, v.payload),
            ),
        },
        "flat": {
            "struct": Impl(lambda: FLAT.pack(*flat), FLAT.unpack, tuple),
            "construct": Impl(
                lambda: FlatC.build(dict(zip(flat_names, flat, strict=True))),
                FlatC.parse,
                lambda v: tuple(v[k] for k in flat_names),
            ),
            "binal": Impl(
                Flat(**dict(zip(flat_names, flat, strict=True))).encode,
                Flat.decode,
                lambda v: tuple(getattr(v, k) for k in flat_names),
            ),
        },
        "points": {
            "struct": Impl(lambda: points_pack(pts), points_unpack, list),
            "construct": Impl(
                lambda: PointsC.build([{"x": x, "y": y} for x, y in pts]),
                PointsC.parse,
                lambda v: [(p.x, p.y) for p in v],
            ),
            "binal": Impl(
                Points(points=[Point(x=x, y=y) for x, y in pts]).encode,
                Points.decode,
                lambda v: [(p.x, p.y) for p in v.points],
            ),
        },
        "samples": {
            "struct": Impl(lambda: samples_pack(vals), samples_unpack, list),
            "construct": Impl(lambda: SamplesC.build(vals), SamplesC.parse, list),
            "binal": Impl(
                Samples(values=vals).encode, Samples.decode, lambda v: v.values
            ),
        },
    }


def rate(fn: Callable[[], Any], repeat: int) -> float:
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
    libs = ("struct", "construct", "binal")
    print(
        f"{'scenario':<10}{'op':<8}"
        + "".join(f"{lib:>12}" for lib in libs)
        + "   ops/s"
    )
    for name, impls in scenarios().items():
        # The three agree before anything is timed.
        data = {lib: impl.encode() for lib, impl in impls.items()}
        assert len(set(data.values())) == 1, (name, data)
        values = {
            lib: impl.plain(impl.decode(data[lib])) for lib, impl in impls.items()
        }
        assert len({repr(v) for v in values.values()}) == 1, (name, values)
        encoded = data["binal"]
        for op in ("encode", "decode"):
            rates = []
            for lib in libs:
                impl = impls[lib]
                fn = (
                    impl.encode
                    if op == "encode"
                    else (lambda i=impl, d=encoded: i.decode(d))
                )
                rates.append(rate(fn, args.repeat))
            print(f"{name:<10}{op:<8}" + "".join(f"{r:>12,.0f}" for r in rates))


if __name__ == "__main__":
    main()
