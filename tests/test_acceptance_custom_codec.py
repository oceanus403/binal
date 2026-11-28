"""Acceptance: custom domain codec (audit SS11h).

An invoice with two custom codecs: a calendar date stored as a
``UInt32`` day ordinal, and a decimal amount stored as a ``ULEB128``
count of cents. The second codec is the SS2 regression in realistic
form -- a codec whose storage is a variable-length integer, which
the unified representation had to accept in all three positions
(field, element, storage).

Evaluation: 2 codecs + 1 model, ~30 lines. The manual equivalent is
``date.toordinal`` / ``Decimal`` scaling inline in every encode and
decode site (~15 lines, duplicated per call site, with the scaling
factor as a magic number). The codecs state the conversion once and
the model stays declarative. Static typing holds: ``Codec[date,
int]`` and ``Codec[Decimal, int]`` make the storage type explicit.
Wire bytes are pinned; a negative amount fails at encode (a ULEB128
cannot hold it) and a truncated varint fails on decode. No manual
binary operations survive in the invoice path.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Annotated

import pytest

from binal import ULEB128, BinaryModel, Codec, EvalScope, UInt16, UInt32
from binal.errors import BinalError


class DateCodec(Codec[date, int]):
    storage = UInt32

    def encode(self, value: date, scope: EvalScope, /) -> int:
        return value.toordinal()

    def decode(self, value: int, scope: EvalScope, /) -> date:
        return date.fromordinal(value)


class MoneyCodec(Codec[Decimal, int]):
    storage = ULEB128

    def encode(self, value: Decimal, scope: EvalScope, /) -> int:
        cents = int(value * 100)
        if cents != value * 100:
            raise ValueError("amount has sub-cent precision")
        return cents

    def decode(self, value: int, scope: EvalScope, /) -> Decimal:
        return Decimal(value) / 100


Date = Annotated[date, DateCodec()]
Money = Annotated[Decimal, MoneyCodec()]


class Invoice(BinaryModel, byte_order="big"):
    number: UInt16
    day: Date
    amount: Money


def test_known_vector() -> None:
    invoice = Invoice(number=7, day=date(2026, 11, 26), amount=Decimal("12.34"))
    # number 0x0007; ordinal 739,946 = 0x000B4A6A; 1234 cents as
    # ULEB128 = 0xD2 0x09.
    assert invoice.encode() == bytes.fromhex("0007000b4a6ad209")
    assert Invoice.decode(bytes.fromhex("0007000b4a6ad209")) == invoice


def test_round_trip_range() -> None:
    for amount in ("0.00", "0.01", "999999.99"):
        invoice = Invoice(number=1, day=date(2000, 1, 1), amount=Decimal(amount))
        assert Invoice.decode(invoice.encode()) == invoice
    earliest = Invoice(number=1, day=date(1, 1, 1), amount=Decimal(0))
    assert Invoice.decode(earliest.encode()) == earliest


def test_malformed() -> None:
    # Negative amounts cannot be stored as ULEB128.
    with pytest.raises(BinalError):
        Invoice(number=1, day=date(2026, 1, 1), amount=Decimal("-1.00")).encode()
    # Sub-cent precision is rejected by the codec, not silently rounded.
    with pytest.raises(BinalError):
        Invoice(number=1, day=date(2026, 1, 1), amount=Decimal("1.005")).encode()
    # Truncated varint storage.
    with pytest.raises(BinalError):
        Invoice.decode(bytes.fromhex("0007000b4a6a80"))
    # Truncated date storage.
    with pytest.raises(BinalError):
        Invoice.decode(bytes.fromhex("0007000b"))
