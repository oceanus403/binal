from typing import Annotated

import pytest

from binal import (
    BinaryModel,
    DecodeError,
    Limits,
    NullTerminated,
    Padded,
    Prefixed,
    UInt16,
)


def test_strings():
    class Record(BinaryModel, byte_order="big"):
        name: Annotated[str, Padded(32, encoding="utf-8")]
        description: Annotated[str, Prefixed(UInt16, encoding="utf-8")]
        identifier: Annotated[str, NullTerminated(encoding="ascii")]

    record = Record(name="test", description="hi", identifier="id1")
    assert Record.decode(record.encode()) == record
    assert len(record.encode()) == 32 + 2 + 2 + 4


def test_fixed_string_padding():
    class Record(BinaryModel, byte_order="big"):
        name: Annotated[str, Padded(4, encoding="utf-8")]

    assert Record(name="ab").encode() == b"ab\x00\x00"
    assert Record.decode(b"ab\x00\x00").name == "ab"


def test_null_terminated_string_checks_field_length_incrementally():
    class Record(BinaryModel, limits=Limits(max_field_length=3)):
        name: Annotated[str, NullTerminated()]

    with pytest.raises(DecodeError):
        Record.decode(b"abcd\x00")
