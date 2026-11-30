"""Modbus RTU: read holding registers from a device on a serial line.

A frame is the device's address, a function code that decides the
layout of the rest, and a CRC-16 over everything before it.
"""

from dataclasses import field
from enum import IntEnum
from typing import Annotated

from binal import (
    BinaryModel,
    Checksum,
    CRC16Modbus,
    DecodeError,
    Integer,
    LengthOf,
    Range,
    Sized,
    TaggedUnion,
    UInt8,
    UInt16,
)


class Function(IntEnum):
    READ_HOLDING = 0x03
    WRITE_SINGLE = 0x06
    READ_HOLDING_FAILED = 0x83


class ExceptionCode(IntEnum):
    ILLEGAL_FUNCTION = 1
    ILLEGAL_ADDRESS = 2
    ILLEGAL_VALUE = 3
    DEVICE_FAILURE = 4


class ReadRequest(BinaryModel, byte_order="big"):
    start: UInt16
    count: Annotated[UInt16, Range(1, 125)]


class ReadResponse(BinaryModel, byte_order="big"):
    size: Annotated[UInt8, LengthOf("registers")] = field(init=False)
    registers: Annotated[list[UInt16], Sized("size")]


class WriteSingle(BinaryModel, byte_order="big"):
    register: UInt16
    value: UInt16


class Failure(BinaryModel, byte_order="big"):
    code: Annotated[ExceptionCode, UInt8]


class Request(BinaryModel, byte_order="big"):
    device: Annotated[UInt8, Range(0, 247)]
    function: Annotated[Function, UInt8]
    body: Annotated[
        ReadRequest | WriteSingle,
        TaggedUnion(
            "function",
            {Function.READ_HOLDING: ReadRequest, Function.WRITE_SINGLE: WriteSingle},
        ),
    ]
    # The one little-endian field of a big-endian protocol.
    crc: Annotated[
        int,
        Integer(16, byte_order="little"),
        Checksum(CRC16Modbus, fields=("device", "function", "body")),
    ] = field(init=False)


class Response(BinaryModel, byte_order="big"):
    device: Annotated[UInt8, Range(0, 247)]
    function: Annotated[Function, UInt8]
    body: Annotated[
        ReadResponse | WriteSingle | Failure,
        TaggedUnion(
            "function",
            {
                Function.READ_HOLDING: ReadResponse,
                Function.WRITE_SINGLE: WriteSingle,
                Function.READ_HOLDING_FAILED: Failure,
            },
        ),
    ]
    crc: Annotated[
        int,
        Integer(16, byte_order="little"),
        Checksum(CRC16Modbus, fields=("device", "function", "body")),
    ] = field(init=False)


def main() -> None:
    request = Request(17, Function.READ_HOLDING, ReadRequest(start=107, count=3))
    print("request: ", request.encode().hex(" "))
    assert request.encode().hex() == "1103006b00037687"

    reply = Response(17, Function.READ_HOLDING, ReadResponse([0xAE41, 0x5652, 0x4340]))
    wire = reply.encode()
    print("response:", wire.hex(" "))

    match Response.decode(wire).body:
        case ReadResponse(registers=registers):
            print("registers:", registers)
        case Failure(code=code):
            print("refused:", code.name)
        case WriteSingle(register=register, value=value):
            print(f"register {register} is now {value}")

    # Noise on the line: the CRC catches it, and the error says where.
    noisy = bytearray(wire)
    noisy[4] ^= 0x10
    try:
        Response.decode(noisy)
    except DecodeError as error:
        print(f"rejected at {error.path}, byte {error.offset}")


if __name__ == "__main__":
    main()
