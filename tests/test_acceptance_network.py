"""Acceptance: variable-length network message (audit SS11b).

A length-prefixed message with a ``TaggedUnion`` body selected by a
kind byte and a CRC32 over the body. The length is a derived
``LengthOf`` field: the variants are self-delimiting (``Ping`` is
fixed-size, ``Data`` is length-prefixed), so no ``Sized`` frame is
needed on the union -- the wire length is verified against the
decoded body instead.

Evaluation: 3 models, ~20 lines. The manual equivalent is a
parse function with a length check, a kind dispatch, and a checksum
verification (~30 lines, plus the matching writer). The models
carry the checksum as a field (verified on decode, computed on
encode), so neither direction can forget it. No manual binary
operations survive in the message path (the test oracle uses
``zlib.crc32`` only to compute expected bytes). Wire bytes are
pinned; a bad checksum, a corrupt length, an unknown kind, and a
truncated payload all fail loudly.
"""

from __future__ import annotations

import zlib
from dataclasses import field
from typing import Annotated

import pytest

from binal import (
    CRC32,
    BinaryModel,
    Checksum,
    LengthOf,
    Prefixed,
    TaggedUnion,
    UInt8,
    UInt16,
    UInt32,
)
from binal.errors import BinalError


class Ping(BinaryModel):
    nonce: UInt32


class Data(BinaryModel):
    payload: Annotated[bytes, Prefixed(UInt16)]


class Message(BinaryModel, byte_order="big"):
    length: Annotated[UInt16, LengthOf("body")] = field(init=False)
    kind: UInt8
    body: Annotated[
        Ping | Data,
        TaggedUnion(discriminator="kind", variants={1: Ping, 2: Data}),
    ]
    checksum: Annotated[UInt32, Checksum(CRC32, fields=("body",))] = field(init=False)


def _expected(kind: int, body: bytes) -> bytes:
    return (
        len(body).to_bytes(2, "big")
        + bytes([kind])
        + body
        + (zlib.crc32(body) & 0xFFFFFFFF).to_bytes(4, "big")
    )


def test_ping_known_vector() -> None:
    message = Message(kind=1, body=Ping(nonce=0x01020304))
    assert message.length == 4
    assert message.encode() == _expected(1, bytes.fromhex("01020304"))
    assert Message.decode(message.encode()) == message


def test_data_known_vector() -> None:
    message = Message(kind=2, body=Data(payload=b"hi"))
    assert message.length == 4
    assert message.encode() == _expected(2, bytes.fromhex("00026869"))
    assert Message.decode(message.encode()) == message


def test_stream_of_messages_round_trip() -> None:
    import io

    messages = [
        Message(kind=1, body=Ping(nonce=1)),
        Message(kind=2, body=Data(payload=b"xx")),
        Message(kind=1, body=Ping(nonce=99)),
    ]
    stream = io.BytesIO(b"".join(m.encode() for m in messages))
    assert list(Message.iter_read(stream)) == messages


def test_malformed() -> None:
    raw = bytearray(Message(kind=2, body=Data(payload=b"hi")).encode())
    # Bad checksum.
    bad = bytearray(raw)
    bad[-1] ^= 0xFF
    with pytest.raises(BinalError):
        Message.decode(bytes(bad))
    # Corrupt length: the derived field no longer matches the body.
    bad = bytearray(raw)
    bad[0:2] = (5).to_bytes(2, "big")
    with pytest.raises(BinalError):
        Message.decode(bytes(bad))
    # Unknown kind.
    bad = bytearray(raw)
    bad[2] = 99
    with pytest.raises(BinalError):
        Message.decode(bytes(bad))
    # Truncated payload.
    with pytest.raises(BinalError):
        Message.decode(bytes(raw[:-3]))
    # Empty input.
    with pytest.raises(BinalError):
        Message.decode(b"")
