from datetime import UTC, datetime
from typing import Annotated

from binal import (
    SLEB128,
    ULEB128,
    BinaryModel,
    Codec,
    EvalScope,
    UInt32,
    UInt64,
    ZigZag32,
)


def test_varint_round_trip():
    class V(BinaryModel, byte_order="big"):
        a: ULEB128
        b: SLEB128
        c: ZigZag32

    v = V(a=300, b=-42, c=-10)
    assert V.decode(v.encode()) == v
    assert V(a=300, b=-42, c=-10).encode() == bytes([0xAC, 0x02, 0x56, 0x13])


def test_custom_codec():
    class TimestampCodec(Codec[datetime, int]):
        storage = UInt64

        def encode(self, value: datetime, scope: EvalScope, /) -> int:
            return int(value.timestamp())

        def decode(self, value: int, scope: EvalScope, /) -> datetime:
            return datetime.fromtimestamp(value, tz=UTC)

    Timestamp = Annotated[datetime, TimestampCodec()]

    class Event(BinaryModel, byte_order="big"):
        id: UInt32
        timestamp: Timestamp

    event = Event(id=1, timestamp=datetime(2026, 1, 1, tzinfo=UTC))
    assert Event.decode(event.encode()) == event
