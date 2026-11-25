from typing import Annotated

from binal import BitModel, Bits


def test_flags_msb():
    class Flags(BitModel, bit_order="msb"):
        version: Annotated[int, Bits(3)]
        encrypted: Annotated[bool, Bits(1)]
        priority: Annotated[int, Bits(4)]

    flags = Flags(version=3, encrypted=True, priority=7)
    assert flags.encode() == b"\x77"
    assert Flags.decode(b"\x77") == flags


def test_flags_lsb_round_trip():
    class Flags(BitModel, bit_order="lsb"):
        version: Annotated[int, Bits(3)]
        encrypted: Annotated[bool, Bits(1)]
        priority: Annotated[int, Bits(4)]

    flags = Flags(version=3, encrypted=True, priority=7)
    assert Flags.decode(flags.encode()) == flags


def test_bit_model_multi_byte():
    class Header(BitModel, bit_order="msb"):
        a: Annotated[int, Bits(4)]
        b: Annotated[int, Bits(4)]
        c: Annotated[int, Bits(8)]

    h = Header(a=0xA, b=0xB, c=0x12)
    assert h.encode() == b"\xab\x12"
    assert Header.decode(b"\xab\x12") == h
