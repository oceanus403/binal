"""Computed field dependencies (§5): expressions over EvalScope.

A size, count, offset, bit width, or alignment may be a literal, a
field name (the terse common case), or a plain Python callable
receiving the evaluation scope (earlier fields + context). The same
expression evaluates identically on encode and decode, and the
computed value is validated before anything acts on it.
"""

from __future__ import annotations

from dataclasses import field
from typing import Annotated

import pytest

from binal import (
    Align,
    Array,
    BinaryModel,
    Bits,
    DecodeError,
    LengthOf,
    Limits,
    Offset,
    Padded,
    Prefixed,
    SchemaError,
    Sized,
    UInt8,
    UInt16,
    UInt32,
    ValidationError,
    When,
)

# --- The task's §5 illustrations, verbatim in shape -----------------------


def test_computed_count_from_mask_sum() -> None:
    """Array(count=lambda values: sum(values["mask"]))."""

    class Packet(BinaryModel):
        mask: Annotated[list[UInt8], Array(count=4)]
        items: Annotated[list[UInt8], Array(count=lambda values: sum(values["mask"]))]

    packet = Packet(mask=[1, 0, 1, 1], items=[10, 20, 30])
    assert packet.encode() == b"\x01\x00\x01\x01\x0a\x14\x1e"
    assert Packet.decode(b"\x01\x00\x01\x01\x0a\x14\x1e") == packet


def test_computed_count_from_flag_bits() -> None:
    """The same shape over flag bits: the count is the popcount."""

    class Packet(BinaryModel):
        mask: Annotated[list[Annotated[bool, Bits(1)]], Array(count=8)]
        items: Annotated[list[UInt8], Array(count=lambda values: sum(values["mask"]))]

    packet = Packet(
        mask=[True, False, True, False, False, False, False, False],
        items=[7, 8],
    )
    assert packet.encode() == b"\xa0\x07\x08"
    assert Packet.decode(b"\xa0\x07\x08") == packet


def test_computed_sized() -> None:
    """Sized(lambda values: values["length"] - 4)."""

    class Msg(BinaryModel):
        length: UInt16
        kind: UInt16
        payload: Annotated[bytes, Sized(lambda values: values["length"] - 4)]

    msg = Msg(length=9, kind=1, payload=b"Hello")
    assert msg.encode() == b"\x00\x09\x00\x01Hello"
    assert Msg.decode(b"\x00\x09\x00\x01Hello") == msg


def test_computed_offset() -> None:
    """A computed offset: the payload's position from an earlier field."""

    class Blob(BinaryModel):
        name: Annotated[bytes, Prefixed(UInt8)]
        offset: Annotated[UInt32, Offset(lambda scope: len(scope["name"]) + 5)] = field(
            init=False
        )
        payload: Annotated[bytes, Prefixed(UInt8)]

    blob = Blob(name=b"abc", payload=b"data")
    assert blob.encode() == b"\x03abc\x00\x00\x00\x08\x04data"
    assert Blob.decode(b"\x03abc\x00\x00\x00\x08\x04data") == blob
    # The value on the wire must agree with the computed position.
    with pytest.raises(DecodeError):
        Blob.decode(b"\x03abc\x00\x00\x00\x07\x04data")


def test_computed_offset_fixed_position() -> None:
    """Offset(7): a fixed byte position, pointing at the next field."""

    class Blob(BinaryModel):
        tag: UInt8
        version: UInt16
        offset: Annotated[UInt32, Offset(7)] = field(init=False)
        payload: Annotated[bytes, Prefixed(UInt8)]

    blob = Blob(tag=1, version=2, payload=b"xy")
    assert blob.encode() == b"\x01\x00\x02\x00\x00\x00\x07\x02xy"
    assert Blob.decode(b"\x01\x00\x02\x00\x00\x00\x07\x02xy") == blob


def test_computed_offset_positions_the_next_field() -> None:
    """A computed offset is where the next field goes: it is honoured,
    with the gap before it zero, and read back from there."""

    class Blob(BinaryModel):
        name: Annotated[bytes, Prefixed(UInt8)]
        offset: Annotated[UInt32, Offset(lambda scope: len(scope["name"]) + 99)] = (
            field(init=False)
        )
        payload: Annotated[bytes, Prefixed(UInt8)]

    blob = Blob(name=b"abc", payload=b"data")
    data = blob.encode()
    assert len(data) == 102 + 5
    assert data[102:] == b"\x04data"
    assert data[8:102] == bytes(94)
    assert Blob.decode(data) == blob


# --- Computed lengths, widths, alignments ----------------------------------


def test_computed_exact_length() -> None:
    class Record(BinaryModel):
        n: UInt8
        data: Annotated[bytes, Sized(lambda scope: scope["n"])]

    record = Record(n=3, data=b"abc")
    assert record.encode() == b"\x03abc"
    assert Record.decode(b"\x03abc") == record
    with pytest.raises(ValidationError):
        Record(n=2, data=b"abc").encode()


def test_computed_exact_length_from_field_name() -> None:
    class Record(BinaryModel):
        n: UInt8
        data: Annotated[bytes, Sized("n")]

    assert Record(n=2, data=b"ab").encode() == b"\x02ab"
    assert Record.decode(b"\x02ab") == Record(n=2, data=b"ab")


def test_computed_padded_length() -> None:
    class Record(BinaryModel):
        n: UInt8
        data: Annotated[bytes, Padded(lambda scope: scope["n"] + 1)]

    assert Record(n=2, data=b"ab").encode() == b"\x02ab\x00"
    assert Record.decode(b"\x02ab\x00") == Record(n=2, data=b"ab")


def test_computed_bit_width() -> None:
    class Record(BinaryModel):
        width: UInt8
        value: Annotated[int, Bits(lambda scope: scope["width"])]

    record = Record(width=5, value=17)
    assert record.encode() == b"\x05\x88"
    assert Record.decode(b"\x05\x88") == record


def test_computed_bit_width_from_field_name() -> None:
    class Record(BinaryModel):
        width: UInt8
        value: Annotated[int, Bits("width")]

    assert Record(width=3, value=5).encode() == b"\x03\xa0"
    assert Record.decode(b"\x03\xa0") == Record(width=3, value=5)


def test_computed_align() -> None:
    class Record(BinaryModel):
        tag: UInt8
        align: UInt8
        value: Annotated[UInt16, Align(lambda scope: scope["align"])]

    record = Record(tag=1, align=4, value=0x1234)
    assert record.encode() == b"\x01\x04\x00\x00\x12\x34"
    assert Record.decode(b"\x01\x04\x00\x00\x12\x34") == record


def test_computed_align_from_field_name() -> None:
    class Record(BinaryModel):
        tag: UInt8
        align: UInt8
        value: Annotated[UInt16, Align("align")]

    assert Record(tag=1, align=2, value=0x1234).encode() == b"\x01\x02\x12\x34"
    assert Record.decode(b"\x01\x02\x12\x34") == Record(tag=1, align=2, value=0x1234)


# --- String references still work ------------------------------------------


def test_string_reference_regression() -> None:
    class Packet(BinaryModel):
        n: UInt8
        data: Annotated[bytes, Sized("n")]
        items: Annotated[list[UInt8], Array(count="n")]

    packet = Packet(n=2, data=b"ab", items=[1, 2])
    assert packet.encode() == b"\x02ab\x01\x02"
    assert Packet.decode(b"\x02ab\x01\x02") == packet


# --- Validation before allocation ------------------------------------------


def test_computed_count_negative() -> None:
    class Packet(BinaryModel):
        items: Annotated[list[UInt8], Array(count=lambda scope: -1)]

    with pytest.raises(DecodeError):
        Packet.decode(b"\x01\x02")
    with pytest.raises(ValidationError):
        Packet(items=[1]).encode()


def test_computed_count_non_integer() -> None:
    class Packet(BinaryModel):
        items: Annotated[list[UInt8], Array(count=lambda scope: 1.5)]

    with pytest.raises(DecodeError):
        Packet.decode(b"\x01")
    with pytest.raises(ValidationError):
        Packet(items=[1]).encode()


def test_computed_count_bool_rejected() -> None:
    class Packet(BinaryModel):
        items: Annotated[list[UInt8], Array(count=lambda scope: True)]

    with pytest.raises(DecodeError):
        Packet.decode(b"\x01")
    with pytest.raises(ValidationError):
        Packet(items=[1]).encode()


def test_computed_count_exceeds_limits_before_allocation() -> None:
    class Packet(BinaryModel, limits=Limits(max_collection_size=10)):
        items: Annotated[list[UInt8], Array(count=lambda scope: 10**9)]

    # Ten billion elements must fail on the limit, not on allocation.
    with pytest.raises(DecodeError):
        Packet.decode(b"")
    with pytest.raises(ValidationError):
        Packet(items=[]).encode()


def test_computed_length_exceeds_limits() -> None:
    class Packet(BinaryModel, limits=Limits(max_field_length=4)):
        data: Annotated[bytes, Sized(lambda scope: 100)]

    with pytest.raises(DecodeError):
        Packet.decode(b"")
    with pytest.raises(ValidationError):
        Packet(data=b"x").encode()


def test_computed_sized_negative_and_non_integer() -> None:
    class Negative(BinaryModel):
        data: Annotated[bytes, Sized(lambda scope: -3)]

    with pytest.raises(DecodeError):
        Negative.decode(b"abc")

    class Text(BinaryModel):
        data: Annotated[bytes, Sized(lambda scope: "x")]

    with pytest.raises(DecodeError):
        Text.decode(b"abc")


def test_computed_count_encode_mismatch() -> None:
    class Packet(BinaryModel):
        mask: Annotated[list[UInt8], Array(count=2)]
        items: Annotated[list[UInt8], Array(count=lambda values: sum(values["mask"]))]

    # The computed count (1) disagrees with the list (2 items).
    with pytest.raises(ValidationError):
        Packet(mask=[1, 0], items=[1, 2]).encode()


# --- Dependency graph: ordering, hints, cycles ------------------------------


def test_callable_reading_later_field_is_structured_error() -> None:
    """Without a depends_on hint, a callable reading a later field
    fails at runtime -- with a structured error, never KeyError."""

    class Packet(BinaryModel):
        items: Annotated[list[UInt8], Array(count=lambda values: values["n"])]
        n: UInt8

    with pytest.raises(DecodeError) as excinfo:
        Packet.decode(b"\x01\x02\x03")
    assert "n" in str(excinfo.value)
    # On encode the scope is the instance's full values, so reading
    # a later field works there -- only decode is order-constrained.
    assert Packet(items=[1], n=1).encode() == b"\x01\x01"


def _count_one(values: dict[str, object]) -> int:
    return 1


_count_one.depends_on = ("nope",)  # type: ignore[attr-defined]


def _count_n(values: dict[str, object]) -> int:
    return int(values["n"])


_count_n.depends_on = ("n",)  # type: ignore[attr-defined]


def _size_one(values: dict[str, object]) -> int:
    return 1


_size_one.depends_on = ("data",)  # type: ignore[attr-defined]


def _pred_flag(values: dict[str, object]) -> bool:
    return bool(values["flag"])


_pred_flag.depends_on = ("flag",)  # type: ignore[attr-defined]


class _InnerComputed(BinaryModel):
    n: UInt8
    data: Annotated[bytes, Sized(lambda values: values["n"])]


class _OuterComputed(BinaryModel):
    inner: _InnerComputed
    tail: UInt8


def test_depends_on_unknown_field() -> None:
    with pytest.raises(SchemaError):

        class Packet(BinaryModel):
            items: Annotated[list[UInt8], Array(count=_count_one)]


def test_depends_on_later_field() -> None:
    with pytest.raises(SchemaError):

        class Packet(BinaryModel):
            items: Annotated[list[UInt8], Array(count=_count_n)]
            n: UInt8


def test_depends_on_self() -> None:
    with pytest.raises(SchemaError):

        class Packet(BinaryModel):
            data: Annotated[bytes, Sized(_size_one)]


def test_depends_on_earlier_field_ok() -> None:
    class Packet(BinaryModel):
        n: UInt8
        items: Annotated[list[UInt8], Array(count=_count_n)]

    assert Packet(n=2, items=[1, 2]).encode() == b"\x02\x01\x02"
    assert Packet.decode(b"\x02\x01\x02") == Packet(n=2, items=[1, 2])


def test_circular_length_of_dependency() -> None:
    with pytest.raises(SchemaError) as excinfo:

        class Circular(BinaryModel):
            a: Annotated[UInt8, LengthOf("b")] = field(init=False)
            b: Annotated[UInt8, LengthOf("a")] = field(init=False)

    assert "Circular field dependency" in str(excinfo.value)


def test_circular_offset_length_dependency() -> None:
    """An offset whose target derives from the offset field is a cycle."""
    with pytest.raises(SchemaError) as excinfo:

        class Circular(BinaryModel):
            off: Annotated[UInt32, Offset("n")] = field(init=False)
            n: Annotated[UInt16, LengthOf("off")] = field(init=False)

    assert "Circular field dependency" in str(excinfo.value)
    assert "off -> n -> off" in str(excinfo.value)


def test_when_predicate_missing_key_is_structured_error() -> None:
    class Packet(BinaryModel):
        a: UInt8
        b: Annotated[UInt8 | None, When(lambda values: values["missing"] == 1)]

    with pytest.raises(DecodeError) as excinfo:
        Packet.decode(b"\x01\x02")
    assert "missing" in str(excinfo.value)


def test_when_predicate_with_depends_on_later_field() -> None:
    with pytest.raises(SchemaError):

        class Packet(BinaryModel):
            x: Annotated[UInt8 | None, When(_pred_flag)]
            flag: UInt8


# --- Encode/decode equivalence and fixed sizes ------------------------------


def test_encode_decode_equivalence() -> None:
    class Packet(BinaryModel):
        length: UInt16
        kind: UInt16
        payload: Annotated[bytes, Sized(lambda values: values["length"] - 4)]
        items: Annotated[
            list[UInt8], Array(count=lambda values: len(values["payload"]))
        ]

    packet = Packet(length=9, kind=1, payload=b"Hello", items=[1, 2, 3, 4, 5])
    encoded = packet.encode()
    assert encoded == b"\x00\x09\x00\x01Hello\x01\x02\x03\x04\x05"
    assert Packet.decode(encoded) == packet
    assert Packet.decode(encoded).encode() == encoded


def test_fixed_size_none_with_computed_expressions() -> None:
    class Computed(BinaryModel):
        n: UInt8
        data: Annotated[bytes, Sized(lambda values: values["n"])]

    assert Computed.fixed_size() is None

    class ComputedWidth(BinaryModel):
        width: UInt8
        value: Annotated[int, Bits(lambda scope: scope["width"])]

    assert ComputedWidth.fixed_size() is None

    class Literal(BinaryModel):
        n: UInt8
        data: Annotated[bytes, Sized(3)]

    assert Literal.fixed_size() == 4


def test_computed_expression_in_nested_model() -> None:
    outer = _OuterComputed(inner=_InnerComputed(n=2, data=b"ab"), tail=9)
    assert outer.encode() == b"\x02ab\x09"
    assert _OuterComputed.decode(b"\x02ab\x09") == outer


def test_computed_expression_in_list_element() -> None:
    class Packet(BinaryModel):
        n: UInt8
        items: Annotated[
            list[Annotated[bytes, Sized(lambda values: values["n"])]],
            Array(count=2),
        ]

    packet = Packet(n=2, items=[b"ab", b"cd"])
    assert packet.encode() == b"\x02abcd"
    assert Packet.decode(b"\x02abcd") == packet
