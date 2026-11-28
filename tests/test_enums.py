from enum import IntEnum
from typing import Annotated

import pytest

from binal import BinaryModel, EnumField, UInt8
from binal.errors import DecodeError


class MessageType(IntEnum):
    TEXT = 1
    POSITION = 2


def test_enum_field():
    class Header(BinaryModel, byte_order="big"):
        kind: Annotated[MessageType, EnumField(UInt8)]

    assert Header(kind=MessageType.TEXT).encode() == b"\x01"
    assert Header.decode(b"\x02").kind is MessageType.POSITION


def test_enum_unknown_raises():
    class Header(BinaryModel, byte_order="big"):
        kind: Annotated[MessageType, EnumField(UInt8)]

    with pytest.raises(DecodeError):
        Header.decode(b"\x09")


def test_enum_unknown_keep():
    class Header(BinaryModel, byte_order="big"):
        kind: Annotated[MessageType | int, EnumField(UInt8, on_unknown="keep")]

    assert Header.decode(b"\x09").kind == 9
