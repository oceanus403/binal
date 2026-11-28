"""Every built-in binary data type: golden bytes, round trips, rejections."""

from __future__ import annotations

import enum
import ipaddress
import math
import uuid
from dataclasses import field
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from fractions import Fraction
from typing import Annotated, Any

import pytest

from binal import (
    BCD,
    CRC8,
    CRC16,
    CRC32,
    CRC32C,
    CRC64,
    GUID,
    MAC,
    UUID,
    VLQ,
    Array,
    BFloat16,
    BinaryModel,
    BitModel,
    Bits,
    Bool1,
    Complex64,
    Complex128,
    CRC16Modbus,
    Date,
    DateTime,
    Decimal32BID,
    Decimal32DPD,
    Decimal64BID,
    Decimal64DPD,
    Decimal128BID,
    Decimal128DPD,
    DecimalFixed,
    DecodeError,
    Duration,
    EncodeError,
    FixedPoint,
    Float8E4M3,
    Float8E5M2,
    Float80,
    Float128,
    Greedy,
    Int48,
    Int128,
    IPv4,
    IPv6,
    LengthOf,
    NullTerminated,
    Prefixed,
    Q,
    Rational,
    SchemaError,
    Sized,
    Terminated,
    Time,
    Timestamp,
    UInt8,
    UInt16,
    UInt48,
    UInt128,
    ValidationError,
    VarInt,
    ZigZag,
)

CHECK = b"123456789"
# A value a codec rejects fails at encode: EncodeError from the codec,
# or ValidationError when the storage value is out of range.
REJECTED = (EncodeError, ValidationError)


def one(annotation: Any) -> type[BinaryModel]:
    """A model with a single field ``v`` of the given type."""
    return type("One", (BinaryModel,), {"__annotations__": {"v": annotation}})


def round_trip(annotation: Any, value: Any) -> bytes:
    model = one(annotation)
    raw = model(value).encode()
    assert model.decode(raw).v == value
    return raw


# -- Checksums ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("algorithm", "check"),
    [
        (CRC8, 0xF4),
        (CRC16, 0x29B1),
        (CRC16Modbus, 0x4B37),
        (CRC32, 0xCBF43926),
        (CRC32C, 0xE3069283),
        (CRC64, 0x995DC9BBDF1939FA),
    ],
)
def test_crc_catalogue_check_values(algorithm: Any, check: int) -> None:
    assert algorithm(CHECK) == check


# -- Integers and varints ---------------------------------------------------------


def test_wide_integers() -> None:
    assert round_trip(UInt48, 2**48 - 1) == b"\xff" * 6
    assert round_trip(Int48, -1) == b"\xff" * 6
    assert round_trip(UInt128, 1) == b"\x00" * 15 + b"\x01"
    assert round_trip(Int128, -(2**127)) == b"\x80" + b"\x00" * 15
    with pytest.raises(ValidationError):
        one(UInt48)(2**48)


@pytest.mark.parametrize(
    ("value", "raw"),
    [
        (0, b"\x00"),
        (0x7F, b"\x7f"),
        (0x80, b"\x81\x00"),
        (0x3FFF, b"\xff\x7f"),
        (0x4000, b"\x81\x80\x00"),
    ],
)
def test_vlq_is_most_significant_group_first(value: int, raw: bytes) -> None:
    assert round_trip(VLQ, value) == raw


def test_arbitrary_zigzag() -> None:
    assert round_trip(ZigZag, -1) == b"\x01"
    assert round_trip(ZigZag, 1) == b"\x02"
    big = -(2**100)
    assert one(ZigZag).decode(one(ZigZag)(big).encode()).v == big


def test_varint_marker_rejects_bad_combinations() -> None:
    with pytest.raises(SchemaError):
        VarInt("sleb128", zigzag=True)
    with pytest.raises(SchemaError):
        VarInt("uleb128", bits=32)


# -- Binary floating point -----------------------------------------------------------


def test_bfloat16_and_float8() -> None:
    assert round_trip(BFloat16, 1.0) == b"\x3f\x80"
    assert round_trip(Float8E4M3, 448.0) == b"\x7e"
    assert round_trip(Float8E5M2, 57344.0) == b"\x7b"
    assert round_trip(Float8E5M2, math.inf) == b"\x7c"
    with pytest.raises(ValidationError):
        one(Float8E4M3)(math.inf)
    with pytest.raises(ValidationError):
        one(Float8E4M3)(1000.0)


@pytest.mark.parametrize(
    "value",
    [
        0.0,
        -0.0,
        1.0,
        -2.5,
        1e-300,
        5e-324,
        1.7976931348623157e308,
        math.pi,
        math.inf,
        -math.inf,
    ],
)
def test_wide_floats_hold_every_float_exactly(value: float) -> None:
    for annotation in (Float80, Float128):
        model = one(annotation)
        decoded = model.decode(model(value).encode()).v
        assert decoded == value
        assert math.copysign(1.0, decoded) == math.copysign(1.0, value)


def test_float80_and_float128_golden_bytes() -> None:
    assert one(Float80)(1.0).encode() == bytes.fromhex("3fff8000000000000000")
    assert one(Float128)(1.0).encode() == bytes.fromhex("3fff" + "00" * 14)
    assert math.isnan(one(Float80).decode(one(Float80)(math.nan).encode()).v)
    # A value beyond the float range decodes to infinity.
    assert one(Float128).decode(bytes.fromhex("7ffe" + "ff" * 14)).v == math.inf


# -- Decimal floating point ------------------------------------------------------------


@pytest.mark.parametrize(
    ("annotation", "value", "hex_bytes"),
    [
        (Decimal32BID, "1", "32800001"),
        (Decimal32DPD, "1", "22500001"),
        (Decimal32BID, "9999999", "6cb8967f"),
        (Decimal32DPD, "9999999", "6e53fcff"),
        (Decimal64BID, "1", "31c0000000000001"),
        (Decimal64DPD, "-7.50", "a2300000000003d0"),
        (Decimal128BID, "1", "3040" + "00" * 13 + "01"),
        (Decimal128DPD, "1", "2208" + "00" * 13 + "01"),
    ],
)
def test_decimal_float_golden_bytes(
    annotation: Any, value: str, hex_bytes: str
) -> None:
    raw = round_trip(annotation, Decimal(value))
    assert raw.hex() == hex_bytes


def test_decimal_float_specials_and_exactness() -> None:
    for annotation in (Decimal64BID, Decimal64DPD):
        model = one(annotation)
        assert model.decode(model(Decimal("-Infinity")).encode()).v == Decimal(
            "-Infinity"
        )
        assert model.decode(model(Decimal("NaN7")).encode()).v.is_nan()
        with pytest.raises(EncodeError):
            model(Decimal("1.2345678901234567")).encode()  # 17 digits
        with pytest.raises(ValidationError):
            model(1.5)  # floats are inexact


# -- Fixed point, BCD -------------------------------------------------------------------


def test_binary_fixed_point() -> None:
    q8_8 = Annotated[float, FixedPoint(16, 8)]
    assert round_trip(q8_8, 1.5) == b"\x01\x80"
    assert round_trip(q8_8, -0.25) == b"\xff\xc0"
    assert one(q8_8)(0.001953125).encode() == b"\x00\x00"  # ties to even
    with pytest.raises(REJECTED):
        one(q8_8)(128.0).encode()
    unsigned = Annotated[float, FixedPoint(8, 4, signed=False)]
    assert round_trip(unsigned, 15.9375) == b"\xff"


def test_q_format() -> None:
    q15_16 = Annotated[float, Q(15, 16)]
    assert round_trip(q15_16, -1.0) == b"\xff\xff\x00\x00"
    assert Q(15, 16).storage.__metadata__[0].bits == 32
    assert Q(7, 8, signed=False).storage.__metadata__[0].bits == 15


def test_decimal_fixed_point() -> None:
    cents = Annotated[Decimal, DecimalFixed(32, 2)]
    assert round_trip(cents, Decimal("-12.34")) == (-1234).to_bytes(
        4, "big", signed=True
    )
    with pytest.raises(REJECTED):
        one(cents)(Decimal("1.234")).encode()
    unsigned = Annotated[Decimal, DecimalFixed(8, 1, signed=False)]
    with pytest.raises(REJECTED):
        one(unsigned)(Decimal("-0.1")).encode()


@pytest.mark.parametrize(
    ("codec", "value", "raw"),
    [
        (BCD(4), 1234, b"\x12\x34"),
        (BCD(3), 123, b"\x01\x23"),
        (BCD(3, signed=True), -123, b"\x12\x3d"),
        (BCD(4, signed=True), 1234, b"\x01\x23\x4c"),
        (BCD(3, packed=False), 42, b"\x00\x04\x02"),
        (BCD(2, packed=False, signed=True), -7, b"\x00\xd7"),
    ],
)
def test_bcd(codec: BCD, value: int, raw: bytes) -> None:
    assert round_trip(Annotated[int, codec], value) == raw


def test_bcd_rejects_invalid_digits_and_values() -> None:
    model = one(Annotated[int, BCD(2)])
    with pytest.raises(DecodeError):
        model.decode(b"\x1a")
    with pytest.raises(REJECTED):
        model(123).encode()
    with pytest.raises(REJECTED):
        model(-1).encode()


# -- Bits, sequences, collections ------------------------------------------------------


class Perm(enum.Flag):
    R = 4
    W = 2
    X = 1


def test_bits_bools_and_masks() -> None:
    class Header(BitModel):
        flag: Bool1
        mask: Annotated[Perm, Bits(3)]
        level: Annotated[int, Bits(4, signed=True)]
        seq: Annotated[list[Bool1], Array(8)]

    h = Header(True, Perm.R | Perm.X, -3, [True, False] * 4)
    raw = h.encode()
    assert raw == bytes([0b1101_1101, 0b1010_1010])
    assert Header.decode(raw) == h


def test_null_and_delimiter_terminated_bytes() -> None:
    assert round_trip(Annotated[bytes, NullTerminated()], b"ab") == b"ab\x00"
    assert round_trip(Annotated[bytes, Terminated(b"\r\n")], b"a\rb") == b"a\rb\r\n"
    assert round_trip(Annotated[str, Terminated(";")], "x") == b"x;"
    with pytest.raises(ValidationError):
        one(Annotated[bytes, Terminated(b"\r\n")])(b"a\r\nb").encode()
    with pytest.raises(DecodeError):
        one(Annotated[bytes, NullTerminated()]).decode(b"ab")


def test_utf16_delimiter_is_unit_aligned() -> None:
    model = one(Annotated[str, Terminated("\n", encoding="utf-16-le")])
    raw = model("਀x").encode()  # first char's bytes are 00 0a
    assert model.decode(raw).v == "਀x"


def test_greedy_string() -> None:
    assert round_trip(Annotated[str, Greedy()], "héllo") == "héllo".encode()


def test_tuple() -> None:
    class Pair(BinaryModel, byte_order="little"):
        p: tuple[UInt16, UInt8]

    assert Pair((1, 2)).encode() == b"\x01\x00\x02"
    assert Pair.decode(b"\x01\x00\x02").p == (1, 2)
    with pytest.raises(EncodeError):
        Pair((1,)).encode()


def test_length_bounded_array() -> None:
    class Packet(BinaryModel):
        size: Annotated[UInt8, LengthOf("items")] = field(init=False)
        items: Annotated[list[UInt16], Sized("size")]
        tail: Annotated[list[UInt8], Prefixed(UInt8)]

    p = Packet([1, 2], [9])
    assert p.encode() == b"\x04\x00\x01\x00\x02\x01\x09"
    assert Packet.decode(p.encode()) == p
    with pytest.raises(DecodeError):
        Packet.decode(b"\x03\x00\x01\x00\x00")


# -- Composite types ------------------------------------------------------------------------


class Ping(BinaryModel):
    magic: Annotated[bytes, Sized(1)]


class Data(BinaryModel):
    length: UInt8
    payload: Annotated[bytes, Sized("length")]


def test_untagged_union_tries_members_in_order() -> None:
    class Frame(BinaryModel):
        body: Data | Ping

    assert Frame.decode(b"\x02ab").body == Data(2, b"ab")
    assert Frame.decode(b"\x05").body == Ping(b"\x05")
    assert Frame(Ping(b"\x07")).encode() == b"\x07"
    with pytest.raises(DecodeError):
        Frame.decode(b"")


def test_recursive_structure_in_a_function_body() -> None:
    class Node(BinaryModel):
        value: UInt8
        children: Annotated[list[Node], Array(count_prefix=UInt8)]

    tree = Node(1, [Node(2, []), Node(3, [Node(4, [])])])
    assert Node.decode(tree.encode()) == tree


# -- Semantic codecs ------------------------------------------------------------------------


def test_uuid_and_guid() -> None:
    value = uuid.UUID("00112233-4455-6677-8899-aabbccddeeff")
    assert round_trip(UUID, value) == value.bytes
    assert round_trip(GUID, value) == bytes.fromhex("33221100554477668899aabbccddeeff")


def test_addresses() -> None:
    assert round_trip(IPv4, ipaddress.IPv4Address("10.0.0.1")) == b"\x0a\x00\x00\x01"
    assert round_trip(IPv6, ipaddress.IPv6Address("::1")) == b"\x00" * 15 + b"\x01"
    assert round_trip(MAC, "aa:bb:cc:00:11:22") == bytes.fromhex("aabbcc001122")
    assert (
        one(MAC).decode(one(MAC)("AA-BB-CC-00-11-22").encode()).v == "aa:bb:cc:00:11:22"
    )


def test_dates_and_times() -> None:
    stamp = Annotated[datetime, Timestamp(unit="ms")]
    when = datetime(2024, 2, 29, 12, 0, 0, 125000, tzinfo=UTC)
    assert round_trip(stamp, when) == (1709208000125).to_bytes(8, "big", signed=True)
    with pytest.raises(REJECTED):
        one(stamp)(datetime(2024, 1, 1)).encode()  # naive
    with pytest.raises(REJECTED):
        one(Annotated[datetime, Timestamp()])(when).encode()  # not a whole second
    naive = Annotated[datetime, DateTime()]
    assert round_trip(naive, datetime(1970, 1, 2)) == (86400).to_bytes(8, "big")
    assert (
        round_trip(Annotated[date, Date()], date(1969, 12, 31)) == b"\xff\xff\xff\xff"
    )
    assert round_trip(Annotated[time, Time()], time(0, 0, 1)) == (1000).to_bytes(
        4, "big"
    )
    with pytest.raises(DecodeError):
        one(Annotated[time, Time()]).decode((86_400_000).to_bytes(4, "big"))
    assert round_trip(
        Annotated[timedelta, Duration(unit="us")], timedelta(seconds=-1)
    ) == (-1_000_000).to_bytes(8, "big", signed=True)


def test_complex_and_rational() -> None:
    assert round_trip(Complex64, 1.5 - 2j) == bytes.fromhex("3fc00000c0000000")
    assert round_trip(Complex128, 1j) == bytes(8) + bytes.fromhex("3ff0000000000000")
    rational = Annotated[Fraction, Rational()]
    assert round_trip(rational, Fraction(-3, 4)) == bytes.fromhex("fffffffd00000004")
    with pytest.raises(DecodeError):
        one(rational).decode(bytes.fromhex("0000000100000000"))
