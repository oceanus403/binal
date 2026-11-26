from typing import Annotated

from binal import BinaryModel, NullTerminated, Padded, Prefixed, UInt16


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
