"""Telemetry frames received in arbitrary chunks, as from a socket.

Each frame has a sync word, a status byte, a timestamp, fixed-point
readings, and a CRC-32. The receiver feeds whatever arrives, and gets
the frames that are complete.
"""

from dataclasses import field
from datetime import UTC, datetime, timedelta
from enum import IntEnum
from typing import Annotated

from binal import (
    CRC32,
    Array,
    BinaryModel,
    BitModel,
    Bits,
    Checksum,
    Const,
    CountOf,
    FixedPoint,
    Range,
    Timestamp,
    UInt8,
    UInt16,
    UInt32,
    UInt64,
)


class Mode(IntEnum):
    IDLE = 0
    RUNNING = 1
    FAULT = 2


class Status(BitModel, bit_order="msb"):
    mode: Annotated[Mode, Bits(2)]
    calibrated: Annotated[bool, Bits(1)]
    battery: Annotated[int, Bits(5)]


class Reading(BinaryModel, byte_order="little"):
    sensor: UInt8
    celsius: Annotated[float, FixedPoint(16, 8), Range(-40.0, 125.0)]


class Frame(BinaryModel, byte_order="little"):
    sync: Annotated[UInt16, Const(0xA55A)] = field(init=False)
    device: UInt32
    time: Annotated[datetime, Timestamp(UInt64, "ms")]
    status: Status
    count: Annotated[UInt8, CountOf("readings")] = field(init=False)
    readings: Annotated[list[Reading], Array("count")]
    crc: Annotated[
        UInt32,
        Checksum(
            CRC32, fields=("sync", "device", "time", "status", "count", "readings")
        ),
    ] = field(init=False)


def frames(count: int) -> list[Frame]:
    start = datetime(2026, 1, 1, 8, 0, tzinfo=UTC)
    return [
        Frame(
            device=0x1F00A3,
            time=start + timedelta(seconds=i),
            status=Status(mode=Mode.RUNNING, calibrated=True, battery=28),
            readings=[Reading(1, 21.5 + i / 4), Reading(2, -3.25)],
        )
        for i in range(count)
    ]


def main() -> None:
    sent = frames(3)
    wire = Frame.encode_many(sent)
    print(f"{len(sent)} frames, {len(wire)} bytes")

    parser = Frame.incremental_parser()
    received: list[Frame] = []
    for start in range(0, len(wire), 20):
        received += parser.feed(wire[start : start + 20])
    parser.close()
    assert received == sent

    for frame in received:
        values = ", ".join(f"{r.sensor}: {r.celsius:.2f} C" for r in frame.readings)
        print(f"{frame.time:%H:%M:%S}  {frame.status.mode.name}  {values}")


if __name__ == "__main__":
    main()
