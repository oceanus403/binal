"""Greedy collections (P2)."""

from typing import Annotated

import pytest

from binal import (
    Array,
    BinaryModel,
    Greedy,
    UInt8,
    UInt16,
)
from binal.errors import SchemaError


class M(BinaryModel):
    vals: Annotated[list[UInt16], Greedy()]


def test_greedy_list_round_trips():
    m = M(vals=[1, 2, 3])
    enc = m.encode()
    assert enc == bytes.fromhex("000100020003")
    assert M.decode(enc).vals == [1, 2, 3]


def test_greedy_list_empty():
    assert M.decode(b"").vals == []
    assert M(vals=[]).encode() == b""


def test_greedy_list_must_be_last():
    with pytest.raises(SchemaError):

        class Bad(BinaryModel):
            vals: Annotated[list[UInt16], Greedy()]
            tail: UInt8


def test_greedy_conflicts_with_array():
    with pytest.raises(SchemaError):

        class Bad(BinaryModel):
            vals: Annotated[list[UInt16], Array(2), Greedy()]
