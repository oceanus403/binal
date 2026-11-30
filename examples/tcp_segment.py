"""TCP segment header (RFC 9293): bit fields, flags, and options.

The header's length is stored in 32-bit words, and decides how many
bytes of options come before the payload.
"""

from dataclasses import field
from enum import IntFlag
from typing import Annotated

from binal import BinaryModel, BitModel, Bits, Const, Greedy, Sized, UInt16, UInt32


class Flag(IntFlag):
    FIN = 0x01
    SYN = 0x02
    RST = 0x04
    PSH = 0x08
    ACK = 0x10
    URG = 0x20
    ECE = 0x40
    CWR = 0x80


class Control(BitModel, storage=UInt16, byte_order="big", bit_order="msb"):
    words: Annotated[int, Bits(4)]
    reserved: Annotated[int, Bits(4), Const(0)] = field(init=False)
    flags: Annotated[Flag, Bits(8)]


class Segment(BinaryModel, byte_order="big"):
    source: UInt16
    destination: UInt16
    sequence: UInt32
    acknowledgment: UInt32
    control: Control
    window: UInt16
    checksum: UInt16
    urgent: UInt16
    options: Annotated[bytes, Sized(lambda v: v["control"].words * 4 - 20)]
    payload: Annotated[bytes, Greedy()]


SYN = bytes.fromhex("c3500050 1d2f3a4b 00000000 7002fff0 8e3a0000 020405b4 01030308")


def main() -> None:
    segment = Segment.decode(SYN)
    assert segment.encode() == SYN
    print(f"{segment.source} -> {segment.destination}: {segment.control.flags!r}")
    print("options:", segment.options.hex(" "))

    for item in segment.layout().fields:
        print(f"{item.byte_offset:3}  {item.byte_size:3}  {item.name}")


if __name__ == "__main__":
    main()
