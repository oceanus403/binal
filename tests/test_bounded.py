"""Bounded structures: length-prefixed / sized / fixed nested models (P2)."""

from dataclasses import field
from typing import Annotated

import pytest

from binal import (
    BinaryModel,
    EncodeError,
    LengthOf,
    Limits,
    Prefixed,
    Sized,
    UInt8,
    UInt16,
)
from binal._internal.buffer import Writer
from binal.errors import DecodeError, ValidationError


class Inner(BinaryModel):
    x: UInt8
    y: UInt8


class OuterPrefixed(BinaryModel):
    inner: Annotated[Inner, Prefixed(UInt16)]
    tail: UInt8


def test_prefixed_nested_model_round_trips():
    o = OuterPrefixed(inner=Inner(x=1, y=2), tail=9)
    enc = o.encode()
    assert enc == bytes.fromhex("0002010209")
    assert OuterPrefixed.decode(enc) == o


def test_prefixed_nested_model_truncated_rejected():
    with pytest.raises(DecodeError):
        OuterPrefixed.decode(bytes.fromhex("0005010209"))


def test_prefixed_nested_model_oversized_rejected():
    with pytest.raises(DecodeError):
        OuterPrefixed.decode(bytes.fromhex("00ff010209"))


def test_prefixed_nested_model_short_frame_rejected():
    # The frame is 1 byte but the model needs 2: the model does not
    # consume its full frame.
    with pytest.raises(DecodeError):
        OuterPrefixed.decode(bytes.fromhex("0001010209"))


class OuterSized(BinaryModel):
    size: Annotated[UInt16, LengthOf("inner")] = field(init=False)
    inner: Annotated[Inner, Sized("size")]


def test_sized_nested_model_round_trips():
    o = OuterSized(inner=Inner(x=3, y=4))
    enc = o.encode()
    assert enc == bytes.fromhex("00020304")
    assert OuterSized.decode(enc) == o


class OuterExact(BinaryModel):
    inner: Annotated[Inner, Sized(2)]


def test_exact_nested_model_round_trips():
    o = OuterExact(inner=Inner(x=5, y=6))
    enc = o.encode()
    assert enc == bytes.fromhex("0506")
    assert OuterExact.decode(enc) == o


def test_exact_nested_model_wrong_size_rejected():
    class Bad(BinaryModel):
        inner: Annotated[Inner, Sized(3)]

    with pytest.raises(ValidationError):
        Bad(inner=Inner(x=1, y=2)).encode()


def test_writer_output_size_limit_checked_before_append():
    writer = Writer(limits=Limits(max_model_size=3))
    with pytest.raises(EncodeError):
        writer.write_bytes(b"abcd")
    assert len(writer.data) == 0
