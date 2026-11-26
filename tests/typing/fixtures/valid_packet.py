"""Valid consumer code: construction, decoding, incremental parsing.

Uses only the public API (``binal``). Checked by Pyright; the
``reveal_type`` calls pin the inferred types.
"""

from typing import Annotated, reveal_type

from binal import BinaryModel, IncrementalParser, Prefixed, UInt8, UInt16


class Packet(BinaryModel):
    version: UInt8
    payload: Annotated[bytes, Prefixed(UInt16)]


data = Packet(version=1, payload=b"Hello").encode()

packet = Packet.decode(data)
reveal_type(packet)
packet_typed: Packet = Packet.decode(data)

positional = Packet(1, b"Hello")
reveal_type(positional)

parser = Packet.incremental_parser()
reveal_type(parser)
parser_typed: IncrementalParser[Packet] = Packet.incremental_parser()

packets = parser.feed(data)
reveal_type(packets)
packets_typed: list[Packet] = parser.feed(data)

decoded_partial, consumed = Packet.decode_partial(data)
reveal_type(decoded_partial)
reveal_type(consumed)
