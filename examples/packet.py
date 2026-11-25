"""Packet example: define, encode, and decode a length-prefixed packet."""

from typing import Annotated

from binal import BinaryModel, Prefixed, UInt8, UInt16


class Packet(BinaryModel, byte_order="big"):
    version: UInt8
    payload: Annotated[bytes, Prefixed(UInt16)]


def main() -> None:
    packet = Packet(version=1, payload=b"Hello")
    data = packet.encode()
    print(data)  # b'\x01\x00\x05Hello'
    print(Packet.decode(data))  # Packet(version=1, payload=b'Hello')


if __name__ == "__main__":
    main()
