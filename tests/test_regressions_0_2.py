"""Regression tests for the 0.2.0 audit findings (F1-F7, C1-C6, M1-M18, A-1-A-8).

Each test is named for the finding it pins, so a future regression is
traceable to the audit report in /tmp/binal-audit/.
"""

import enum
import zlib
from dataclasses import field
from typing import Annotated

import pytest

from binal import (
    CRC32,
    ULEB128,
    Align,
    Array,
    BinaryModel,
    BitModel,
    Bits,
    Bool8,
    Checksum,
    Const,
    CountOf,
    EnumField,
    EvalScope,
    Float16,
    Float32,
    Greedy,
    Int8,
    Int16,
    LengthOf,
    Padded,
    Padding,
    Prefixed,
    Range,
    Sized,
    TaggedUnion,
    UInt8,
    UInt16,
    UInt32,
    When,
    ZigZag32,
    ZigZag64,
)
from binal.codecs import Codec
from binal.errors import (
    BinalError,
    DecodeError,
    EncodeError,
    SchemaError,
    ValidationError,
)

# -- F1: checksum after bit fields ------------------------------------------


class BitCk2(BitModel):
    a: Annotated[int, Bits(12)]
    cks: Annotated[UInt32, Checksum(CRC32, fields=("a",))] = field(init=False)


def test_f1_checksum_after_bit_fields_round_trips():
    encoded = BitCk2(a=0xABC).encode()
    assert BitCk2.decode(encoded).a == 0xABC
    bad = bytearray(encoded)
    bad[0] ^= 0xFF
    with pytest.raises(DecodeError):
        BitCk2.decode(bytes(bad))


class BitCk(BitModel):
    a: Annotated[int, Bits(4)]
    b: Annotated[int, Bits(4)]
    cks: Annotated[UInt32, Checksum(CRC32, fields=("a", "b"))] = field(init=False)


def test_f1_checksum_after_aligned_bits_round_trips():
    assert BitCk.decode(BitCk(a=0xA, b=0xB).encode()) == BitCk(a=0xA, b=0xB)


# -- F2: ZigZag32 and ZigZag64 are distinct widths --------------------------


def test_f2_zigzag_widths_distinct():
    assert ZigZag32 != ZigZag64

    class Z32(BinaryModel):
        v: ZigZag32

    class Z64(BinaryModel):
        v: ZigZag64

    for cls, limit in ((Z32, 2**31 - 1), (Z64, 2**63 - 1)):
        assert cls.decode(cls(v=limit).encode()).v == limit
        assert cls.decode(cls(v=-limit - 1).encode()).v == -limit - 1
        with pytest.raises(ValidationError):
            cls(v=limit + 1)
        with pytest.raises(ValidationError):
            cls(v=-limit - 2)


# -- F3 / C1: negative lengths and counts -----------------------------------


def test_f3_negative_length_rejected():
    class MNeg(BinaryModel):
        data: Annotated[bytes, Prefixed(Int16)]

    with pytest.raises(DecodeError):
        MNeg.decode(b"\xff\xffA")


def test_f3_negative_sized_length_rejected():
    class MSized(BinaryModel):
        length: Int8
        payload: Annotated[bytes, Sized("length")]

    with pytest.raises(DecodeError):
        MSized.decode(b"\xffABC")


def test_f3_negative_count_rejected():
    class MArrNeg(BinaryModel):
        items: Annotated[list[UInt8], Array(count_prefix=Int16)]

    with pytest.raises(DecodeError):
        MArrNeg.decode(b"\xff\xff\x01\x02\x03")


def test_f3_negative_exact_padding_schema_error():
    with pytest.raises(SchemaError):

        class Bad(BinaryModel):
            data: Annotated[bytes, Sized(-1)]

    with pytest.raises(SchemaError):

        class BadPad(BinaryModel):
            pad: Annotated[bytes, Padding(-1)] = field(init=False)


# -- F4: huge count of zero-size elements is bounded -------------------------


def test_f4_huge_zero_size_collection_bounded():
    class Empty(BinaryModel):
        pass

    class MEmptyList(BinaryModel):
        items: Annotated[list[Empty], Array(count_prefix=UInt32)]

    with pytest.raises(DecodeError):
        MEmptyList.decode((2_000_000).to_bytes(4, "big"))
    # A moderate count still works.
    assert len(MEmptyList.decode((3).to_bytes(4, "big")).items) == 3


# -- F5: nesting depth -------------------------------------------------------
# The recursive model must live at module level: the forward reference
# "Node" resolves against the module namespace at class definition.


class Node(BinaryModel):
    value: UInt8
    has_child: Bool8
    child: Annotated["Node | None", When("has_child", equals=True)]


def _node_bytes(depth: int) -> bytes:
    # depth levels each with a child, then a leaf: value + has_child
    # per level, values 0x07 throughout.
    return b"\x07\x01" * depth + b"\x07\x00"


def test_f5_deep_nesting_rejected_as_decode_error():
    with pytest.raises(DecodeError):
        Node.decode(_node_bytes(1500))


def test_f5_moderate_nesting_works():
    node = Node.decode(_node_bytes(200))
    assert node.value == 7
    assert node.child is not None
    assert node.child.value == 7


# -- F6 / C5: bit fields are range-checked, not masked -----------------------


def test_f6_bit_value_range_checked():
    class M3(BitModel):
        x: Annotated[int, Bits(3)]

    assert M3.decode(M3(x=7).encode()).x == 7
    with pytest.raises(ValidationError):
        M3(x=8)
    with pytest.raises(ValidationError):
        M3(x=-1)


def test_f6_signed_bits_range_checked():
    class MS3(BitModel):
        x: Annotated[int, Bits(3, signed=True)]

    assert MS3.decode(MS3(x=-4).encode()).x == -4
    assert MS3.decode(MS3(x=3).encode()).x == 3
    with pytest.raises(ValidationError):
        MS3(x=4)
    with pytest.raises(ValidationError):
        MS3(x=-5)


# -- F7: fixed bytes round-trip ----------------------------------------------


def test_f7_padded_bytes_round_trip():
    class FixB(BinaryModel):
        data: Annotated[bytes, Padded(4)]

    assert FixB.decode(FixB(data=b"ab").encode()).data == b"ab"
    assert FixB.decode(FixB(data=b"abcd").encode()).data == b"abcd"


# -- M1: no silent coercions --------------------------------------------------


def test_m1_encode_rejects_coercions():
    class MInt(BinaryModel):
        x: UInt8

    for bad in (1.5, "5", True, 2.9):
        with pytest.raises(ValidationError):
            MInt(x=bad)  # type: ignore[arg-type]

    class MBool(BinaryModel):
        b: Bool8

    for bad in (2, "x"):
        with pytest.raises(ValidationError):
            MBool(b=bad)  # type: ignore[arg-type]

    class MStr(BinaryModel):
        s: Annotated[str, Padded(4)]

    with pytest.raises(ValidationError):
        MStr(s=123)  # type: ignore[arg-type]

    class MFloat(BinaryModel):
        f: Float32

    with pytest.raises(ValidationError):
        MFloat(f="1.5")  # type: ignore[arg-type]


# -- M2: one error taxonomy ----------------------------------------------------


def test_m2_float_overflow_is_validation_error():
    class M16(BinaryModel):
        f: Float16

    with pytest.raises(ValidationError):
        M16(f=65520.0)

    class M32(BinaryModel):
        f: Float32

    with pytest.raises(ValidationError):
        M32(f=3.5e38)


def test_m2_negative_varint_is_validation_error():
    class MU(BinaryModel):
        v: ULEB128

    with pytest.raises(ValidationError):
        MU(v=-1)


def test_m2_prefix_length_overflow_is_validation_error():
    class MP(BinaryModel):
        data: Annotated[bytes, Prefixed(UInt8)]

    # The length does not fit the UInt8 prefix; encode must refuse
    # rather than truncate it.
    with pytest.raises(ValidationError):
        MP(data=b"x" * 300).encode()


def test_m2_invalid_utf8_is_decode_error():
    class PStr(BinaryModel):
        s: Annotated[str, Prefixed(UInt16)]

    with pytest.raises(DecodeError):
        PStr.decode(b"\x00\x02\xff\xfe")


def test_m2_degenerate_widths_are_schema_errors():
    with pytest.raises(SchemaError):

        class BadAlign(BinaryModel):
            x: Annotated[int, Align(0)]


# -- M3 / C3 / C4: checksum schema validation ---------------------------------


def test_m3_checksum_over_absent_conditional_is_schema_error():
    with pytest.raises(SchemaError):

        class Bad(BinaryModel):
            flag: Bool8
            v: Annotated[UInt8 | None, When("flag", equals=True)]
            cks: Annotated[UInt32, Checksum(CRC32, fields=("v",))] = field(init=False)


def test_m3_checksum_over_checksum_is_schema_error():
    with pytest.raises(SchemaError):

        class Bad(BinaryModel):
            data: Annotated[bytes, Prefixed(UInt16)]
            c1: Annotated[UInt32, Checksum(CRC32, fields=("data",))] = field(init=False)
            c2: Annotated[UInt32, Checksum(CRC32, fields=("c1",))] = field(init=False)


def test_m3_checksum_over_later_field_is_schema_error():
    with pytest.raises(SchemaError):

        class Bad(BinaryModel):
            cks: Annotated[UInt32, Checksum(CRC32, fields=("data",))] = field(
                init=False
            )
            data: Annotated[bytes, Prefixed(UInt16)]


# -- M4: conditional LengthOf / CountOf ---------------------------------------


def test_m4_sized_over_conditional_needs_same_when():
    # Without the length field there is no size, so a field sized by a
    # conditional field must share its When condition.
    with pytest.raises(SchemaError):

        class Bad(BinaryModel):
            flag: Bool8
            length: Annotated[UInt16 | None, When("flag", equals=True)]
            payload: Annotated[bytes, Sized("length")]


def test_m4_length_or_rest_is_two_fields():
    class MCondLen(BinaryModel):
        flag: Bool8
        length: Annotated[UInt16 | None, When("flag", equals=True)] = None
        sized: Annotated[bytes | None, Sized("length"), When("flag", equals=True)] = (
            None
        )
        rest: Annotated[bytes | None, When("flag", equals=False)] = None

    assert MCondLen.decode(b"\x00Hello").rest == b"Hello"
    assert MCondLen.decode(b"\x01\x00\x05Hello").sized == b"Hello"
    assert (
        MCondLen(flag=True, length=5, sized=b"Hello").encode() == b"\x01\x00\x05Hello"
    )
    assert MCondLen(flag=False, rest=b"Hello").encode() == b"\x00Hello"


def test_m4_sized_over_conditional_sharing_when_works():
    class MCondLenShared(BinaryModel):
        flag: Bool8
        length: Annotated[UInt16 | None, When("flag", equals=True)]
        payload: Annotated[bytes | None, Sized("length"), When("flag", equals=True)]

    assert MCondLenShared.decode(b"\x00").payload is None
    assert MCondLenShared.decode(b"\x01\x00\x05Hello").payload == b"Hello"


def test_m4_conditional_count_of_shares_when():
    class MCondCount(BinaryModel):
        flag: Bool8
        count: Annotated[UInt16, CountOf("items"), When("flag", equals=True)] = field(
            init=False
        )
        items: Annotated[
            list[UInt8] | None, Array(count="count"), When("flag", equals=True)
        ] = None

    assert MCondCount.decode(b"\x00").items is None
    assert MCondCount.decode(b"\x01\x00\x03\x01\x02\x03").items == [1, 2, 3]
    assert MCondCount(flag=True, items=[1, 2, 3]).encode() == (
        b"\x01\x00\x03\x01\x02\x03"
    )
    assert MCondCount(flag=False).encode() == b"\x00"


def test_m4_greedy_bit_array_stops_at_padding_bits():
    # Ten 3-bit elements occupy 30 bits; the last byte holds 2 padding
    # bits, which must not be read as an eleventh element.
    class MBits(BinaryModel):
        items: Annotated[list[Annotated[int, Bits(3)]], Greedy()]

    model = MBits.decode(bytes([0b10101010] * 3) + b"\xaa")
    assert len(model.items) == 10


# -- M5: union validation ------------------------------------------------------


class Shape(BinaryModel):
    pass


class Circle(Shape):
    radius: UInt8


class Square(Shape):
    side: UInt8


class UModel(BinaryModel):
    kind: UInt8
    shape: Annotated[Circle | Square, TaggedUnion("kind", {1: Circle, 2: Square})]


def test_m5_union_wrong_variant_rejected():
    with pytest.raises(EncodeError):
        UModel(kind=1, shape=Square(side=3)).encode()


def test_m5_union_foreign_body_rejected():
    class Other(BinaryModel):
        x: UInt8

    with pytest.raises(EncodeError):
        UModel(kind=1, shape=Other(x=1)).encode()  # type: ignore[arg-type]


def test_m5_union_none_body_rejected():
    with pytest.raises(ValidationError):
        UModel(kind=1, shape=None)  # type: ignore[arg-type]


def test_m5_tagged_union_on_non_union_is_schema_error():
    with pytest.raises(SchemaError):

        class Bad(BinaryModel):
            kind: UInt8
            shape: Annotated[Circle, TaggedUnion("kind", {1: Circle})]


def test_m5_untagged_union_of_non_models_is_schema_error():
    with pytest.raises(SchemaError):

        class Bad(BinaryModel):
            value: UInt8 | Float32


# -- M6: collection elements match top-level semantics ------------------------


def test_m6_bool_element_validated():
    class MB(BinaryModel):
        items: Annotated[list[Bool8], Array(count_prefix=UInt8)]

    with pytest.raises(DecodeError):
        MB.decode(b"\x01\x02")


class Color(enum.IntEnum):
    RED = 1
    GREEN = 2


def test_m6_enum_element_on_unknown_keep():
    class ME(BinaryModel):
        items: Annotated[
            list[Annotated[Color, EnumField(UInt8, on_unknown="keep")]],
            Array(count_prefix=UInt8),
        ]

    model = ME.decode(b"\x02\x01\x09")
    assert model.items == [Color.RED, 9]


def test_m6_enum_element_width_preserved():
    class ME16(BinaryModel):
        items: Annotated[
            list[Annotated[Color, EnumField(UInt16)]],
            Array(count_prefix=UInt8),
        ]

    assert ME16.decode(b"\x01\x00\x01").items == [Color.RED]
    assert len(ME16(items=[Color.GREEN]).encode()) == 3


def test_m6_unframed_list_of_bytes_is_schema_error():
    with pytest.raises(SchemaError):

        class Bad(BinaryModel):
            items: Annotated[list[bytes], Array(count_prefix=UInt8)]


def test_m6_nested_lists_are_schema_error():
    with pytest.raises(SchemaError):

        class Bad(BinaryModel):
            items: Annotated[list[list[UInt8]], Array(count_prefix=UInt8)]


def test_m6_bit_array_elements_round_trip():
    class MBits(BinaryModel):
        items: Annotated[list[Annotated[int, Bits(3)]], Array(count_prefix=UInt8)]

    assert MBits.decode(MBits(items=[1, 2, 3]).encode()).items == [1, 2, 3]


# -- M7: fixed size and layout -------------------------------------------------


def test_m7_fixed_size_with_align_and_fixed_arrays():
    class MAlign3(BinaryModel):
        a: UInt8
        b: Annotated[UInt32, Align(3)]

    # 1 byte + 2 pad bytes (align to 3) + 4 bytes.
    assert MAlign3.fixed_size() == 7
    assert MAlign3(a=1, b=2).encode() == bytes.fromhex("01000000000002")
    assert MAlign3.schema().field("b").offset == 3

    class MFixedArr(BinaryModel):
        items: Annotated[list[UInt8], Array(count=4)]

    assert MFixedArr.fixed_size() == 4


# -- M8: None and Optional ------------------------------------------------------


def test_m8_none_on_present_field_rejected():
    class MN(BinaryModel):
        x: UInt8

    with pytest.raises(ValidationError):
        MN(x=None)  # type: ignore[arg-type]


def test_m8_optional_without_when_is_schema_error():
    with pytest.raises(SchemaError):

        class Bad(BinaryModel):
            x: UInt8 | None


# -- M10: codecs -----------------------------------------------------------------


class UpperCodec(Codec[str, bytes]):
    storage = bytes

    def encode(self, value: str, scope: EvalScope, /) -> bytes:
        return value.upper().encode()

    def decode(self, data: bytes, scope: EvalScope, /) -> str:
        return data.decode().lower()


def test_m10_bytes_storage_codec_round_trips():
    class MC(BinaryModel):
        s: Annotated[str, UpperCodec(), Prefixed(UInt8)]

    assert MC.decode(MC(s="abc").encode()).s == "abc"
    assert MC(s="abc").encode() == b"\x03ABC"


class RaisingCodec(Codec[int, int]):
    storage = int

    def encode(self, value: int, scope: EvalScope, /) -> int:
        raise ValueError("boom")

    def decode(self, data: int, scope: EvalScope, /) -> int:
        raise ValueError("boom")


def test_m10_raising_codec_wrapped():
    class MC(BinaryModel):
        # The int storage width comes from the field's UInt8.
        x: Annotated[int, RaisingCodec(), UInt8]

    with pytest.raises(EncodeError) as exc_info:
        MC(x=1).encode()
    assert isinstance(exc_info.value.__cause__, ValueError)
    with pytest.raises(DecodeError) as exc_info2:
        MC.decode(b"\x01")
    assert isinstance(exc_info2.value.__cause__, ValueError)


# -- M11 / C2: forward references -----------------------------------------------


def test_m11_when_on_later_field_is_schema_error():
    with pytest.raises(SchemaError):

        class Bad(BinaryModel):
            x: Annotated[UInt8 | None, When("later", equals=True)]
            later: Bool8


def test_m11_sized_on_later_field_is_schema_error():
    with pytest.raises(SchemaError):

        class Bad(BinaryModel):
            payload: Annotated[bytes, Sized("length")]
            length: UInt16


def test_m11_discriminator_after_union_is_schema_error():
    with pytest.raises(SchemaError):

        class Bad(BinaryModel):
            shape: Annotated[
                Circle | Square, TaggedUnion("kind", {1: Circle, 2: Square})
            ]
            kind: UInt8


# -- M12: error messages carry the offending value ------------------------------


def test_m12_bool_byte_message_shows_received_value():
    class MBool(BinaryModel):
        b: Bool8

    with pytest.raises(DecodeError) as exc_info:
        MBool.decode(b"\x02")
    assert "Received: 2" in str(exc_info.value)
    assert "Available:" not in str(exc_info.value)


def test_m12_checksum_mismatch_shows_received_value():
    class Pck(BinaryModel):
        data: Annotated[bytes, Prefixed(UInt16)]
        cks: Annotated[UInt32, Checksum(CRC32, fields=("data",))] = field(init=False)

    good = bytearray(Pck(data=b"Hello").encode())
    good[-1] ^= 0xFF
    with pytest.raises(DecodeError) as exc_info:
        Pck.decode(bytes(good))
    assert "Received:" in str(exc_info.value)


# -- M13: an absent conditional field holds None --------------------------------


def test_m13_absent_conditional_field_rejects_a_value():
    class MCondV(BinaryModel):
        flag: Bool8
        v: Annotated[UInt8 | None, When("flag", equals=True)] = None

    assert MCondV(flag=False).v is None
    # A value the encoder would silently drop is an error.
    with pytest.raises(ValidationError):
        MCondV(flag=False, v=3)
    with pytest.raises(ValidationError):
        MCondV(flag=True, v=300)


# -- M14 / C6: encode does not mutate --------------------------------------------


def test_m14_checksum_reads_the_current_value():
    class Pck(BinaryModel):
        data: Annotated[bytes, Prefixed(UInt16)]
        cks: Annotated[UInt32, Checksum(CRC32, fields=("data",))] = field(init=False)

    p = Pck(data=b"Hello")
    assert p.cks == zlib.crc32(b"\x00\x05Hello")
    p.data = b"Bye"
    assert p.cks == zlib.crc32(b"\x00\x03Bye")
    assert p == Pck(data=b"Bye")
    with pytest.raises(AttributeError):
        p.cks = 1  # type: ignore[misc]


def test_m14_failed_encode_leaves_instance_unchanged():
    class M(BinaryModel):
        length: Annotated[UInt8, LengthOf("data")] = field(init=False)
        data: Annotated[bytes, Prefixed(UInt16)]

    m = M(data=b"x" * 300)
    before = m.length
    with pytest.raises(ValidationError):
        m.encode()
    assert m.length == before


# -- M15: conflicting array markers ----------------------------------------------


def test_m15_array_count_and_count_prefix_conflict():
    with pytest.raises(SchemaError):

        class Bad(BinaryModel):
            items: Annotated[list[UInt8], Array(count=2, count_prefix=UInt8)]


# -- M16: varint prefixes ---------------------------------------------------------


def test_m16_varint_prefix_round_trips():
    class MP(BinaryModel):
        data: Annotated[bytes, Prefixed(ULEB128)]

    assert MP.decode(MP(data=b"abc").encode()).data == b"abc"
    assert MP(data=b"abc").encode() == b"\x03abc"


def test_m16_bare_int_prefix_is_schema_error():
    with pytest.raises(SchemaError):

        class Bad(BinaryModel):
            data: Annotated[bytes, Prefixed(8)]


# -- M17: derived fields need integer storage ---------------------------------------


def test_m17_length_of_on_bytes_is_schema_error():
    with pytest.raises(SchemaError):

        class Bad(BinaryModel):
            data: Annotated[bytes, Prefixed(UInt16)]
            length: Annotated[bytes, LengthOf("data")] = field(init=False)


def test_m17_checksum_on_bytes_is_schema_error():
    with pytest.raises(SchemaError):

        class Bad(BinaryModel):
            data: Annotated[bytes, Prefixed(UInt16)]
            cks: Annotated[bytes, Checksum(CRC32, fields=("data",))] = field(init=False)


# -- m7: varint length cap ----------------------------------------------------------


def test_m7_overlong_varint_rejected():
    class MU(BinaryModel):
        v: ULEB128

    with pytest.raises(DecodeError):
        MU.decode(b"\x80" * 2000 + b"\x01")


# -- m9: greedy bytes must be last ---------------------------------------------------


def test_m9_greedy_bytes_not_last_is_schema_error():
    with pytest.raises(SchemaError):

        class Bad(BinaryModel):
            data: bytes
            tail: UInt8


# -- m13: fixed str with non-zero bytes after NUL -------------------------------------


def test_m13_fixed_str_nonzero_after_nul_rejected():
    class MS(BinaryModel):
        s: Annotated[str, Padded(4)]

    with pytest.raises(DecodeError):
        MS.decode(b"ab\x00c")


# -- A-8 / m1: top-level exports -------------------------------------------------------


def test_a8_exports():
    import binal

    for name in (
        "ChecksumAlgorithm",
        "Limits",
        "AsyncReader",
        "AsyncWriter",
        "Integer",
    ):
        assert hasattr(binal, name), name

    # Removed names: the bool representation object is internal,
    # the old codec-class names are gone, and so are the
    # varint/signedness aliases.
    for name in (
        "Exact",
        "layout_of",
        "BoolCodec",
        "FloatCodec",
        "VarIntCodec",
        "VarUInt",
        "Signed",
        "Unsigned",
    ):
        assert not hasattr(binal, name), name
        with pytest.raises(ImportError):
            # The test asserts the import fails; exec is the direct
            # way to spell a dynamic from-import.
            exec(f"from binal import {name}")  # noqa: S102


# -- m3: Range.describe -----------------------------------------------------------------


def test_m3_range_describe():
    assert "between" in Range(0, 10).describe()


# -- m2: schema errors fail at class definition ------------------------------------------


def test_m2_bad_schema_fails_at_definition():
    with pytest.raises(SchemaError):

        class Bad(BinaryModel):
            x: Annotated[int, Const(1), Padding(1)] = field(init=False)


# -- errors: only BinalError escapes -----------------------------------------------------


def test_only_binal_errors_escape():
    models = [
        Node,
        BitCk2,
        UModel,
    ]
    bad_inputs = [b"", b"\x00", b"\xff" * 20, b"\x01\x02\x03\x04\x05"]
    for model in models:
        for data in bad_inputs:
            try:
                model.decode(data)
            except BinalError:
                pass
            except Exception as exc:  # noqa: BLE001 - the test asserts this never happens
                pytest.fail(
                    f"{model.__name__}.decode({data!r}) raised {type(exc).__name__}"
                )
