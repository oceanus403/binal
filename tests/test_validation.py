from typing import Annotated

import pytest

from binal import BinaryModel, MaxLength, Prefixed, Range, UInt16
from binal.errors import ValidationError


def test_range_validation():
    class Packet(BinaryModel, byte_order="big"):
        port: Annotated[UInt16, Range(1, 65535)]

    with pytest.raises(ValidationError) as excinfo:
        Packet(port=70000)
    assert "Packet.port" in str(excinfo.value)
    assert "70000" in str(excinfo.value)


def test_max_length_validation():
    class Packet(BinaryModel, byte_order="big"):
        payload: Annotated[bytes, Prefixed(UInt16), MaxLength(4)]

    with pytest.raises(ValidationError):
        Packet(payload=b"Hello")


def test_valid_values_pass():
    class Packet(BinaryModel, byte_order="big"):
        port: Annotated[UInt16, Range(1, 65535)]
        payload: Annotated[bytes, Prefixed(UInt16), MaxLength(4096)]

    packet = Packet(port=80, payload=b"Hello")
    assert Packet.decode(packet.encode()) == packet
