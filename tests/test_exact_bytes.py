"""Sized-length data (§7): ``Sized`` vs ``Padded``.

``Fixed`` (0.3.0) conflated the two: it padded with NULs on encode
and stripped them on decode, so a bytes value with meaningful
trailing zeros did not survive a round-trip. 0.4.0 splits it:

- ``Sized(n)``: the value is always exactly ``n`` bytes -- decode
  returns them as-is, encode requires ``len(value) == n``.
- ``Padded(n, pad=b"\\x00", strip=True)``: the old ``Fixed``
  behaviour, made explicit -- encode pads, decode strips trailing
  pad bytes when ``strip`` is True and preserves them otherwise.

``Fixed`` itself is removed (the 0.3.0 precedent removed ``Magic``
in favour of ``Const``): reusing the name with new semantics would
have silently changed existing users' wire values.
"""

from dataclasses import field
from typing import Annotated

import pytest

from binal import (
    Array,
    BinaryModel,
    Const,
    Padded,
    Prefixed,
    Sized,
    UInt8,
)
from binal.errors import DecodeError, SchemaError, ValidationError


class ExactBytes(BinaryModel):
    payload: Annotated[bytes, Sized(4)]


def test_exact_bytes_invariant_verbatim():
    # The task invariant, verbatim.
    data = b"\x01\x02\x00\x00"
    assert ExactBytes.decode(data).payload == data
    assert ExactBytes.decode(data).encode() == data


def test_exact_bytes_all_zeros():
    data = b"\x00\x00\x00\x00"
    assert ExactBytes.decode(data).payload == data
    assert ExactBytes.decode(data).encode() == data
    assert ExactBytes(payload=b"\x00\x00\x00\x00").encode() == data


def test_exact_bytes_encode_rejects_short_and_long():
    with pytest.raises(ValidationError):
        ExactBytes(payload=b"\x01\x02").encode()
    with pytest.raises(ValidationError):
        ExactBytes(payload=b"\x01\x02\x03\x04\x05").encode()
    # Construction stores the value; the length is enforced at encode.
    assert ExactBytes(payload=b"\x01\x02\x03\x04").encode() == b"\x01\x02\x03\x04"


def test_exact_bytes_decode_short_input():
    with pytest.raises(DecodeError, match="Unexpected end of input"):
        ExactBytes.decode(b"\x01\x02")


class PaddedBytes(BinaryModel):
    payload: Annotated[bytes, Padded(4)]


def test_padded_bytes_strips_like_old_fixed():
    # Padded: short values pad on encode and
    # strip on decode.
    assert PaddedBytes(payload=b"\x01\x02").encode() == b"\x01\x02\x00\x00"
    assert PaddedBytes.decode(b"\x01\x02\x00\x00").payload == b"\x01\x02"
    assert PaddedBytes.decode(b"\x01\x02\x00\x00").encode() == b"\x01\x02\x00\x00"
    assert PaddedBytes(payload=b"\x01\x02\x03\x04").encode() == b"\x01\x02\x03\x04"


def test_padded_bytes_encode_rejects_long():
    with pytest.raises(ValidationError):
        PaddedBytes(payload=b"\x01\x02\x03\x04\x05").encode()


def test_padded_bytes_strip_false_preserves():
    class Keep(BinaryModel):
        payload: Annotated[bytes, Padded(4, strip=False)]

    assert Keep.decode(b"\x01\x02\x00\x00").payload == b"\x01\x02\x00\x00"
    assert Keep(payload=b"\x01\x02").encode() == b"\x01\x02\x00\x00"
    assert (
        Keep.decode(Keep(payload=b"\x01\x02").encode()).payload == b"\x01\x02\x00\x00"
    )


def test_padded_bytes_custom_pad():
    class Spaced(BinaryModel):
        payload: Annotated[bytes, Padded(4, pad=b" ")]

    assert Spaced(payload=b"ab").encode() == b"ab  "
    assert Spaced.decode(b"ab  ").payload == b"ab"

    class SpacedKeep(BinaryModel):
        payload: Annotated[bytes, Padded(4, pad=b" ", strip=False)]

    assert SpacedKeep.decode(b"ab  ").payload == b"ab  "


def test_const_with_trailing_nuls_round_trips():
    # D2: Const infers Sized, so a constant ending in NUL bytes
    # round-trips instead of failing its own decode.
    class CB(BinaryModel):
        magic: Annotated[bytes, Const(b"\x01\x00")] = field(init=False)

    assert CB().encode() == b"\x01\x00"
    assert CB.decode(b"\x01\x00") == CB()
    assert CB.decode(b"\x01\x00").magic == b"\x01\x00"


def test_const_with_explicit_padded_frame():
    class CB(BinaryModel):
        tag: Annotated[bytes, Const(b"AB"), Padded(4)] = field(init=False)

    assert CB().encode() == b"AB\x00\x00"
    assert CB.decode(b"AB\x00\x00").tag == b"AB"


class ExactStr(BinaryModel):
    name: Annotated[str, Sized(4, encoding="utf-8")]


def test_exact_str_no_nul_splitting():
    # A NUL byte is data, not a terminator, under Sized.
    assert ExactStr(name="ab\x00c").encode() == b"ab\x00c"
    assert ExactStr.decode(b"ab\x00c").name == "ab\x00c"
    assert ExactStr.decode(ExactStr(name="ab\x00c").encode()).name == "ab\x00c"


def test_exact_str_encode_rejects_wrong_encoded_length():
    with pytest.raises(ValidationError):
        ExactStr(name="ab").encode()
    with pytest.raises(ValidationError):
        ExactStr(name="abcde").encode()


class PaddedStr(BinaryModel):
    name: Annotated[str, Padded(4, encoding="utf-8")]


def test_padded_str_keeps_nul_terminated_rule():
    assert PaddedStr(name="ab").encode() == b"ab\x00\x00"
    assert PaddedStr.decode(b"ab\x00\x00").name == "ab"
    # Non-zero bytes after the first NUL are a Padded-specific
    # validation, not an Sized one: Sized decodes them as data.
    with pytest.raises(DecodeError):
        PaddedStr.decode(b"ab\x00c")
    assert ExactStr.decode(b"ab\x00c").name == "ab\x00c"


def test_exact_str_utf16_trailing_nul_is_part_of_a_character():
    # "a\x00" in UTF-16-LE is b"a\x00\x00\x00": the trailing NUL bytes
    # belong to the final NUL character, which Sized preserves and
    # Padded strips.
    class Exact16(BinaryModel):
        name: Annotated[str, Sized(4, encoding="utf-16-le")]

    class Padded16(BinaryModel):
        name: Annotated[str, Padded(4, encoding="utf-16-le")]

    assert Exact16(name="a\x00").encode() == b"a\x00\x00\x00"
    assert Exact16.decode(b"a\x00\x00\x00").name == "a\x00"
    assert Padded16.decode(b"a\x00\x00\x00").name == "a"

    # A character whose second UTF-16 byte is NUL (U+0100 in BE is
    # b"\x01\x00") survives Sized exactly.
    class Exact16BE(BinaryModel):
        name: Annotated[str, Sized(2, encoding="utf-16-be")]

    assert Exact16BE.decode(b"\x01\x00").name == "\u0100"
    assert Exact16BE(name="\u0100").encode() == b"\x01\x00"


def test_exact_bytes_list_elements():
    class M(BinaryModel):
        items: Annotated[list[Annotated[bytes, Sized(2)]], Array(count=2)]

    m = M(items=[b"\x01\x00", b"\x00\x00"])
    assert M.decode(m.encode()) == m
    assert M.decode(m.encode()).items == [b"\x01\x00", b"\x00\x00"]


def test_exact_and_padded_are_consistent_across_positions():
    # The same marker means the same thing as a field, an element,
    # and a codec storage: Sized preserves trailing zeros everywhere.
    class WithPrefix(BinaryModel):
        n: UInt8
        payload: Annotated[bytes, Sized(4)]
        rest: Annotated[bytes, Prefixed(UInt8)]

    m = WithPrefix(n=1, payload=b"\x01\x02\x00\x00", rest=b"z")
    assert WithPrefix.decode(m.encode()) == m


def test_negative_lengths_are_schema_errors():
    with pytest.raises(SchemaError):

        class BadExact(BinaryModel):
            data: Annotated[bytes, Sized(-1)]

    with pytest.raises(SchemaError):

        class BadPadded(BinaryModel):
            data: Annotated[bytes, Padded(-1)]


def test_conflicting_length_markers_are_schema_errors():
    with pytest.raises(SchemaError):

        class Bad(BinaryModel):
            data: Annotated[bytes, Sized(2), Padded(2)]

    with pytest.raises(SchemaError):

        class Bad2(BinaryModel):
            data: Annotated[bytes, Sized(2), Prefixed(UInt8)]


def test_fixed_is_removed():
    import binal

    assert not hasattr(binal, "Fixed")
    with pytest.raises(ImportError):
        from binal import Fixed  # noqa: F401
