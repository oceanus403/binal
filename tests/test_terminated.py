"""Sentinel-terminated collections (P2)."""

from typing import Annotated

import pytest

from binal import (
    Array,
    BinaryModel,
    Terminated,
    UInt8,
    UInt16,
    ValidationError,
)
from binal.errors import DecodeError, SchemaError


class M(BinaryModel):
    vals: Annotated[list[UInt16], Terminated(0xFFFF)]


def test_terminated_value_sentinel_round_trips():
    m = M(vals=[1, 2, 3])
    enc = m.encode()
    assert enc == bytes.fromhex("000100020003ffff")
    assert M.decode(enc).vals == [1, 2, 3]


def test_terminated_sentinel_inside_excluded_list_rejected():
    # Decoding would stop at the sentinel, so it cannot be data.
    with pytest.raises(ValidationError):
        M(vals=[1, 0xFFFF]).encode()


def test_terminated_include_needs_sentinel_last():
    with pytest.raises(ValidationError):
        MInclude(vals=[1, 2]).encode()
    with pytest.raises(ValidationError):
        MInclude(vals=[0xFFFF, 2, 0xFFFF]).encode()


class MInclude(BinaryModel):
    vals: Annotated[list[UInt16], Terminated(0xFFFF, include=True)]


def test_terminated_include_keeps_terminator():
    m = MInclude(vals=[1, 2, 0xFFFF])
    enc = m.encode()
    assert enc == bytes.fromhex("00010002ffff")
    assert MInclude.decode(enc).vals == [1, 2, 0xFFFF]


def test_terminated_missing_terminator_rejected():
    with pytest.raises(DecodeError):
        M.decode(bytes.fromhex("00010002"))


def test_terminated_empty_input_rejected():
    with pytest.raises(DecodeError):
        M.decode(b"")


def test_terminated_predicate_sentinel():
    class MP(BinaryModel):
        vals: Annotated[list[UInt8], Terminated(lambda x: x == 0, include=True)]

    m = MP(vals=[5, 6, 0])
    enc = m.encode()
    assert enc == bytes.fromhex("050600")
    assert MP.decode(enc) == m


def test_terminated_predicate_needs_include():
    # Without the terminator in the list there is no value to write.
    with pytest.raises(SchemaError):
        Terminated(lambda x: x == 0)


def test_terminated_conflicts_with_array():
    with pytest.raises(SchemaError):

        class Bad(BinaryModel):
            vals: Annotated[list[UInt16], Array(2), Terminated(0xFFFF)]


def test_bare_list_still_needs_a_count_mechanism():
    with pytest.raises(SchemaError):

        class Bad(BinaryModel):
            vals: list[UInt16]
