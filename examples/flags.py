"""Bit flags example."""

from typing import Annotated

from binal import BitModel, Bits


class Flags(BitModel, bit_order="msb"):
    version: Annotated[int, Bits(3)]
    encrypted: Annotated[bool, Bits(1)]
    priority: Annotated[int, Bits(4)]


def main() -> None:
    flags = Flags(version=3, encrypted=True, priority=7)
    print(flags.encode())  # b'\x77'
    print(Flags.decode(b"\x77"))


if __name__ == "__main__":
    main()
