"""Random-access I/O (§8) and streaming / resource management (§9).

Covers: the limit matrix (each entry point x each limit), the
incomplete-vs-malformed matrix, nested/framed greedy parsers,
zero-size records, 1-byte-at-a-time determinism, partial writes,
back-to-back bit-model streaming, AsyncRecordReader cancellation,
and BinaryReader.read_at / BinaryWriter.write_at (bounds, context,
position restore, large sparse files, indexed records).
"""

from __future__ import annotations

import asyncio
import io
from dataclasses import field
from enum import IntFlag
from typing import Annotated

import pytest

from binal import (
    Array,
    BinaryModel,
    BinaryReader,
    BinaryWriter,
    BitModel,
    Bits,
    Const,
    Context,
    EncodeError,
    Greedy,
    Limits,
    Offset,
    Prefixed,
    Range,
    Sized,
    UInt8,
    UInt16,
    UInt32,
    When,
)
from binal._internal.runtime import decode_into
from binal.errors import DecodeError, ValidationError
from binal.types import ULEB128, Integer


class Packet(BinaryModel, byte_order="big"):
    version: UInt8
    payload: Annotated[bytes, Prefixed(UInt16)]


class EmptyModel(BinaryModel):
    pass


# --- Limit matrix ------------------------------------------------------------


class SmallModel(BinaryModel, limits=Limits(max_model_size=8)):
    payload: Annotated[bytes, Prefixed(UInt16)]


class BigPayload(BinaryModel):
    """The same wire shape as SmallModel, without its limits."""

    payload: Annotated[bytes, Prefixed(UInt16)]


def _big_payload() -> bytes:
    return BigPayload(payload=b"0123456789").encode()


class SmallField(BinaryModel, limits=Limits(max_field_length=4)):
    payload: Annotated[bytes, Prefixed(UInt32)]


class SmallCollection(BinaryModel, limits=Limits(max_collection_size=2)):
    xs: Annotated[list[UInt8], Array(count_prefix=UInt8)]


class SmallBuffer(BinaryModel, limits=Limits(max_buffered_input=8)):
    payload: Annotated[bytes, Prefixed(UInt16)]


def test_limit_max_model_size_decode_partial() -> None:
    data = _big_payload()
    assert len(data) > 8
    with pytest.raises(DecodeError, match="exceeds the limit max_model_size"):
        SmallModel.decode_partial(data)


def test_limit_max_model_size_read() -> None:
    data = _big_payload()
    with pytest.raises(DecodeError, match="exceeds the limit max_model_size"):
        SmallModel.read(io.BytesIO(data))


def test_limit_max_model_size_iter_read() -> None:
    data = _big_payload()
    with pytest.raises(DecodeError, match="exceeds the limit max_model_size"):
        list(SmallModel.iter_read(io.BytesIO(data)))


def test_limit_max_model_size_feed() -> None:
    data = _big_payload()
    parser = SmallModel.incremental_parser()
    with pytest.raises(DecodeError, match="exceeds the limit max_model_size"):
        parser.feed(data)


def test_limit_max_model_size_feed_incomplete_prefix() -> None:
    # A single record larger than max_model_size fails even while
    # it is still incomplete and the buffer is under
    # max_buffered_input: feed the prefix plus enough payload
    # bytes to pass the limit, without completing the record.
    parser = SmallModel.incremental_parser()
    with pytest.raises(DecodeError, match="exceeds the limit max_model_size"):
        parser.feed(b"\x00\x64" + b"x" * 10)


def test_limit_max_model_size_encode() -> None:
    with pytest.raises(EncodeError, match="exceeds the limit max_model_size"):
        SmallModel(payload=b"0123456789").encode()


def test_limit_max_field_length_prefixed_claim() -> None:
    # The claim alone fails fast: only the 4-byte prefix is fed,
    # no payload bytes at all, and feed() still raises.
    parser = SmallField.incremental_parser()
    with pytest.raises(DecodeError, match="exceeds the limit max_field_length"):
        parser.feed(b"\x00\x00\x00\x64")
    with pytest.raises(DecodeError, match="exceeds the limit max_field_length"):
        SmallField.decode(b"\x00\x00\x00\x64" + b"x" * 100)


def test_limit_max_collection_size_count_prefix() -> None:
    with pytest.raises(DecodeError, match="exceeds the limit max_collection_size"):
        SmallCollection.decode(b"\x05\x01\x02\x03\x04\x05")
    parser = SmallCollection.incremental_parser()
    with pytest.raises(DecodeError, match="exceeds the limit max_collection_size"):
        parser.feed(b"\x05\x01\x02\x03\x04\x05")


def test_limit_max_buffered_input_feed() -> None:
    parser = SmallBuffer.incremental_parser()
    with pytest.raises(DecodeError, match="exceeds the limit max_buffered_input"):
        parser.feed(b"\x00\x64" + b"x" * 10)


def test_limit_max_model_size_read_at() -> None:
    data = Packet(version=1, payload=b"0123456789").encode()
    reader = BinaryReader(data)
    with pytest.raises(DecodeError, match="exceeds the limit max_model_size"):
        reader.read_at(SmallModel, 0, size=len(data))


# --- Incomplete vs malformed ---------------------------------------------------


def test_incomplete_at_every_byte_position() -> None:
    data = Packet(version=1, payload=b"Hello").encode()
    for i in range(1, len(data)):
        parser = Packet.incremental_parser()
        assert parser.feed(data[:i]) == []
        with pytest.raises(DecodeError) as excinfo:
            parser.close()
        assert excinfo.value.is_incomplete
        with pytest.raises(DecodeError) as excinfo:
            Packet.decode(data[:i])
        assert excinfo.value.is_incomplete
        assert excinfo.value.reason == "Unexpected end of input"


def test_truncated_varint_is_incomplete() -> None:
    class VarRec(BinaryModel):
        n: ULEB128

    parser = VarRec.incremental_parser()
    assert parser.feed(b"\x80") == []
    assert parser.feed(b"\x01") == [VarRec(n=128)]


def test_overlong_varint_is_malformed() -> None:
    class VarRec(BinaryModel):
        n: ULEB128

    parser = VarRec.incremental_parser()
    with pytest.raises(DecodeError) as excinfo:
        parser.feed(b"\x80" * 2000)
    assert not excinfo.value.is_incomplete
    assert "longer than" in str(excinfo.value)


class MagicRec(BinaryModel):
    magic: Annotated[bytes, Const(b"BINA")] = field(init=False)
    v: UInt8


def test_corrupted_magic_raises_on_the_feed_that_contains_it() -> None:
    parser = MagicRec.incremental_parser()
    with pytest.raises(DecodeError) as excinfo:
        parser.feed(b"XINA\x01")
    assert not excinfo.value.is_incomplete
    assert excinfo.value.reason == "Value mismatch"
    assert excinfo.value.expected == 'b"BINA"'
    assert excinfo.value.received == 'b"XINA"'


def test_corrupted_magic_one_byte_at_a_time() -> None:
    parser = MagicRec.incremental_parser()
    assert parser.feed(b"X") == []
    assert parser.feed(b"I") == []
    assert parser.feed(b"N") == []
    with pytest.raises(DecodeError) as excinfo:
        parser.feed(b"A")
    assert not excinfo.value.is_incomplete


# --- Greedy: nested and framed ---------------------------------------------------


class InnerGreedy(BinaryModel):
    data: bytes


class OuterGreedy(BinaryModel):
    head: UInt8
    inner: InnerGreedy


class FramedGreedy(BinaryModel):
    inner: Annotated[InnerGreedy, Prefixed(UInt16)]


class InnerGreedyList(BinaryModel):
    xs: Annotated[list[UInt8], Greedy()]


class OuterGreedyList(BinaryModel):
    head: UInt8
    inner: InnerGreedyList


def test_nested_greedy_parser() -> None:
    record = OuterGreedy(head=1, inner=InnerGreedy(data=b"abc"))
    data = record.encode()
    parser = OuterGreedy.incremental_parser()
    assert parser.feed(data) == []
    assert parser.close() == record
    assert list(OuterGreedy.iter_read(io.BytesIO(data))) == [record]


def test_nested_greedy_list_parser() -> None:
    record = OuterGreedyList(head=2, inner=InnerGreedyList(xs=[1, 2, 3]))
    data = record.encode()
    parser = OuterGreedyList.incremental_parser()
    assert parser.feed(data) == []
    assert parser.close() == record


def test_framed_greedy_parser_returns_without_close() -> None:
    record = FramedGreedy(inner=InnerGreedy(data=b"abc"))
    data = record.encode()
    parser = FramedGreedy.incremental_parser()
    assert parser.feed(data) == [record]
    assert parser.close() is None
    # One byte at a time: the record completes on the last byte.
    parser = FramedGreedy.incremental_parser()
    out = []
    for i in range(len(data)):
        out += parser.feed(data[i : i + 1])
    assert out == [record]


def test_nested_greedy_async() -> None:
    record = OuterGreedy(head=1, inner=InnerGreedy(data=b"abc"))
    data = record.encode()

    class OneByteReader:
        def __init__(self) -> None:
            self._buf = io.BytesIO(data)

        async def read(self, n: int = -1) -> bytes:
            return self._buf.read(1)

    async def go() -> list[OuterGreedy]:
        return [r async for r in OuterGreedy.iter_read_async(OneByteReader())]

    assert asyncio.run(go()) == [record]


# --- Zero-size records ---------------------------------------------------------


def test_read_zero_size_model_raises() -> None:
    # A zero-size record can never advance a stream; read() raises
    # instead of returning an instance positioned after 0 bytes.
    with pytest.raises(DecodeError, match="No progress"):
        EmptyModel.read(io.BytesIO(b"\x01\x02\x03"))


def test_decode_partial_zero_size_is_legitimate_for_one_call() -> None:
    instance, consumed = EmptyModel.decode_partial(b"\x01\x02\x03")
    assert isinstance(instance, EmptyModel)
    assert consumed == 0


# --- 1-byte-at-a-time determinism ----------------------------------------------


def test_one_byte_at_a_time_determinism() -> None:
    records = [Packet(version=i, payload=b"p%d" % i) for i in range(5)]
    data = b"".join(r.encode() for r in records)
    whole = Packet.incremental_parser()
    assert whole.feed(data) == records
    assert whole.close() is None
    parser = Packet.incremental_parser()
    out = []
    for i in range(len(data)):
        out += parser.feed(data[i : i + 1])
    assert out == records
    assert parser.close() is None


def test_one_byte_at_a_time_same_error() -> None:
    bad = b"XINA\x01"
    with pytest.raises(DecodeError) as whole:
        MagicRec.incremental_parser().feed(bad)
    parser = MagicRec.incremental_parser()
    with pytest.raises(DecodeError) as chunked:
        for i in range(len(bad)):
            parser.feed(bad[i : i + 1])
    assert chunked.value.reason == whole.value.reason
    assert chunked.value.is_incomplete == whole.value.is_incomplete


# --- Partial writes --------------------------------------------------------------


class ShortWriter:
    """A stream whose write() returns at most ``limit`` bytes."""

    def __init__(self, limit: int = 2) -> None:
        self.buf = bytearray()
        self.limit = limit

    def write(self, data: bytes) -> int:
        chunk = bytes(data[: self.limit])
        self.buf += chunk
        return len(chunk)


def test_partial_write_retried_until_complete() -> None:
    packet = Packet(version=1, payload=b"Hello")
    writer = ShortWriter(limit=2)
    packet.write(writer)
    assert bytes(writer.buf) == packet.encode()


def test_zero_write_raises() -> None:
    class ZeroWriter:
        def write(self, data: bytes) -> int:
            return 0

    with pytest.raises(OSError, match="no progress"):
        Packet(version=1, payload=b"Hello").write(ZeroWriter())


def test_none_write_means_would_block() -> None:
    class NoneWriter:
        def write(self, data: bytes) -> None:
            return None

    # A raw non-blocking stream returns None when nothing was written.
    with pytest.raises(BlockingIOError) as excinfo:
        Packet(version=1, payload=b"Hello").write(NoneWriter())
    assert excinfo.value.characters_written == 0


# --- Bit-model streaming (§9a) -----------------------------------------------------


class NineBit(BitModel):
    a: Annotated[int, Bits(4)]
    b: Annotated[int, Bits(4)]
    c: Annotated[int, Bits(1)]


class FiveBit(BitModel):
    a: Annotated[int, Bits(5)]


class LsbNine(BitModel, bit_order="lsb"):
    a: Annotated[int, Bits(5)]
    b: Annotated[int, Bits(4)]


class StorageBits(BitModel, storage=UInt16):
    a: Annotated[int, Bits(9)]
    b: Annotated[int, Bits(7)]


class MixedBits(BinaryModel):
    x: Annotated[int, Bits(3)]
    y: UInt8


class OneByteStream(io.RawIOBase):
    """A stream that yields at most one byte per read()."""

    def __init__(self, data: bytes) -> None:
        self._buf = io.BytesIO(data)

    def readable(self) -> bool:
        return True

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(1)

    def readinto(self, b: bytearray) -> int:
        chunk = self.read(len(b))
        b[: len(chunk)] = chunk
        return len(chunk)


def _check_bit_model(cls: type[BinaryModel], records: list) -> None:
    data = b"".join(r.encode() for r in records)
    assert list(cls.iter_read(io.BytesIO(data))) == records
    assert list(cls.iter_read(OneByteStream(data))) == records
    parser = cls.incremental_parser()
    out = []
    for i in range(len(data)):
        out += parser.feed(data[i : i + 1])
    last = parser.close()
    if last is not None:
        out.append(last)
    assert out == records

    class OneByteAsyncReader:
        def __init__(self) -> None:
            self._buf = io.BytesIO(data)

        async def read(self, n: int = -1) -> bytes:
            return self._buf.read(1)

    async def go() -> list:
        return [r async for r in cls.iter_read_async(OneByteAsyncReader())]

    assert asyncio.run(go()) == records


def test_bit_model_back_to_back_iter_read() -> None:
    _check_bit_model(
        NineBit,
        [NineBit(a=5, b=3, c=1), NineBit(a=1, b=15, c=0), NineBit(a=0, b=0, c=1)],
    )
    _check_bit_model(FiveBit, [FiveBit(a=17), FiveBit(a=3), FiveBit(a=31)])
    _check_bit_model(LsbNine, [LsbNine(a=17, b=9), LsbNine(a=3, b=15)])
    _check_bit_model(StorageBits, [StorageBits(a=300, b=100), StorageBits(a=1, b=2)])
    _check_bit_model(MixedBits, [MixedBits(x=5, y=9), MixedBits(x=1, y=2)])


# --- Async cancellation ----------------------------------------------------------


def test_async_reader_reusable_after_cancellation() -> None:
    from binal._internal.stream import AsyncRecordReader

    data = Packet(version=1, payload=b"Hello").encode()

    class FlakyReader:
        def __init__(self) -> None:
            self.calls = 0
            self._buf = io.BytesIO(data)

        async def read(self, n: int = -1) -> bytes:
            self.calls += 1
            if self.calls == 1:
                raise asyncio.CancelledError()
            return self._buf.read(n)

    async def go() -> Packet:
        reader = AsyncRecordReader(FlakyReader(), bit_order="msb")
        with pytest.raises(asyncio.CancelledError):
            await reader.read_record(Packet, "big")
        # The cancelled fill appended nothing: the reader is reusable.
        instance = await reader.read_record(Packet, "big")
        assert instance is not None
        return instance

    assert asyncio.run(go()) == Packet(version=1, payload=b"Hello")


# --- Validation offsets after bit fields (D6 pattern, §9b) -----------------------


def test_validation_offset_after_bit_field() -> None:
    class M1(BinaryModel):
        a: Annotated[int, Bits(4)]
        b: Annotated[UInt8, Range(0, 10)]

    m = M1(a=1, b=5)
    m.b = 200
    with pytest.raises(ValidationError) as excinfo:
        m.encode()
    assert excinfo.value.offset == 1
    assert excinfo.value.path == "M1.b"


def test_validation_offset_after_sub_byte_int() -> None:
    class M2(BinaryModel):
        a: Annotated[int, Integer(12, signed=False)]
        b: Annotated[UInt8, Range(0, 10)]

    m = M2(a=1, b=5)
    m.b = 200
    with pytest.raises(ValidationError) as excinfo:
        m.encode()
    assert excinfo.value.offset == 2


# --- read_at / write_at (§8) ------------------------------------------------------


class RecordFlags(IntFlag):
    HAS_PAYLOAD = 1


class CtxRecord(BinaryModel):
    flags: Annotated[RecordFlags, Context()]
    kind: UInt8
    payload: Annotated[
        bytes | None,
        When(lambda values: values["flags"] & RecordFlags.HAS_PAYLOAD),
        Sized(4),
    ]


class IndexEntry(BinaryModel):
    offset: UInt32
    size: UInt16
    flags: UInt8


class Index(BinaryModel):
    entries: Annotated[list[IndexEntry], Array(count_prefix=UInt8)]


def _make_file(tmp_path, records: list[Packet]):
    path = tmp_path / "f.bin"
    with BinaryWriter.open(path) as writer:
        offset = 0
        for record in records:
            writer.write_at(record, offset)
            offset += len(record.encode())
    return path


def test_read_at_exact_size(tmp_path) -> None:
    records = [Packet(version=i, payload=b"data-%d" % i) for i in range(3)]
    path = _make_file(tmp_path, records)
    with BinaryReader.open(path) as reader:
        for i, record in enumerate(records):
            offset = sum(len(r.encode()) for r in records[:i])
            got = reader.read_at(Packet, offset=offset, size=len(record.encode()))
            assert got == record


def test_read_model_from_a_file_reads_records_in_order(tmp_path) -> None:
    records = [Packet(version=i, payload=b"data-%d" % i) for i in range(3)]
    path = _make_file(tmp_path, records)
    with BinaryReader.open(path) as reader:
        assert [reader.read_model(Packet) for _ in records] == records
        assert reader.at_eof()


def test_read_at_size_none(tmp_path) -> None:
    records = [Packet(version=i, payload=b"data-%d" % i) for i in range(3)]
    path = _make_file(tmp_path, records)
    with BinaryReader.open(path) as reader:
        assert reader.read_at(Packet, offset=0) == records[0]
        offset = len(records[0].encode())
        assert reader.read_at(Packet, offset=offset) == records[1]


def test_read_at_position_restored_after_success_and_failure(tmp_path) -> None:
    records = [Packet(version=i, payload=b"data-%d" % i) for i in range(2)]
    path = _make_file(tmp_path, records)
    with BinaryReader.open(path) as reader:
        reader.seek(3)
        reader.read_at(Packet, offset=0, size=len(records[0].encode()))
        assert reader.offset() == 3
        with pytest.raises(DecodeError):
            reader.read_at(Packet, offset=0, size=1)
        assert reader.offset() == 3


def test_read_at_bounds(tmp_path) -> None:
    records = [Packet(version=0, payload=b"data-0")]
    path = _make_file(tmp_path, records)
    size = len(records[0].encode())
    with BinaryReader.open(path) as reader:
        with pytest.raises(DecodeError, match="Offset out of range"):
            reader.read_at(Packet, offset=-1)
        with pytest.raises(DecodeError, match="Negative size"):
            reader.read_at(Packet, offset=0, size=-1)
        with pytest.raises(DecodeError, match="Window out of range"):
            reader.read_at(Packet, offset=0, size=size + 1)
        with pytest.raises(DecodeError, match="Window out of range"):
            reader.read_at(Packet, offset=size - 2, size=4)
        with pytest.raises(DecodeError, match="Offset out of range"):
            reader.read_at(Packet, offset=size + 1)
        with pytest.raises(DecodeError):
            reader.read_at(Packet, offset=size)
        # A record needing more than its window is a truncation error.
        with pytest.raises(DecodeError, match="needs more than"):
            reader.read_at(Packet, offset=0, size=2)


def test_read_at_trailing_bytes_in_window(tmp_path) -> None:
    records = [Packet(version=0, payload=b"data-0")]
    path = _make_file(tmp_path, records)
    size = len(records[0].encode())
    data = path.read_bytes()
    path.write_bytes(data + b"\x00")
    with (
        BinaryReader.open(path) as reader,
        pytest.raises(DecodeError, match="trailing data"),
    ):
        reader.read_at(Packet, offset=0, size=size + 1)


def test_read_at_context_flags(tmp_path) -> None:
    record = CtxRecord(flags=RecordFlags.HAS_PAYLOAD, kind=1, payload=b"data")
    bare = CtxRecord(flags=RecordFlags(0), kind=2, payload=None)
    path = tmp_path / "ctx.bin"
    with BinaryWriter.open(path) as writer:
        writer.write_at(record, 0)
        writer.write_at(bare, len(record.encode()))
    with BinaryReader.open(path) as reader:
        got = reader.read_at(
            CtxRecord,
            offset=0,
            size=len(record.encode()),
            context={"flags": RecordFlags.HAS_PAYLOAD},
        )
        assert got == record
        got_bare = reader.read_at(
            CtxRecord,
            offset=len(record.encode()),
            size=len(bare.encode()),
            context={"flags": RecordFlags(0)},
        )
        assert got_bare == bare


def test_read_at_large_sparse_file(tmp_path) -> None:
    record = Packet(version=1, payload=b"data-1")
    path = tmp_path / "big.bin"
    with open(path, "wb") as f:
        f.write(record.encode())
        f.seek(100 * 1024 * 1024 - 1)
        f.write(b"\x00")
    assert path.stat().st_size == 100 * 1024 * 1024
    with BinaryReader.open(path) as reader:
        # A file larger than max_model_size: read_at reads one small
        # record without loading the file.
        assert reader.read_at(Packet, offset=0, size=len(record.encode())) == record


def test_binary_reader_context_manager_closes_file(tmp_path) -> None:
    path = tmp_path / "f.bin"
    path.write_bytes(Packet(version=1, payload=b"x").encode())
    reader = BinaryReader.open(path)
    assert not reader.closed
    with reader:
        assert reader.read_at(Packet, offset=0) is not None
    assert reader.closed
    with pytest.raises(DecodeError, match="closed"):
        reader.read_at(Packet, offset=0)


def test_binary_reader_in_memory_read_at() -> None:
    data = b"".join(Packet(version=i, payload=b"d%d" % i).encode() for i in range(3))
    reader = BinaryReader(data)
    assert reader.read_at(Packet, offset=0, size=5) == Packet(version=0, payload=b"d0")
    assert reader.offset() == 0
    assert reader.read_at(Packet, offset=5) == Packet(version=1, payload=b"d1")


def test_binary_reader_sequential_file_reads(tmp_path) -> None:
    path = tmp_path / "f.bin"
    path.write_bytes(b"\x01\x02\x03\x04")
    with BinaryReader.open(path) as reader:
        assert reader.read_int(8, False, "big") == 1
        assert reader.offset() == 1
        reader.seek(3)
        assert reader.read_int(8, False, "big") == 4
        assert reader.at_eof()


def test_binary_writer_write_at_round_trip(tmp_path) -> None:
    records = [Packet(version=i, payload=b"data-%d" % i) for i in range(3)]
    path = tmp_path / "f.bin"
    with BinaryWriter.open(path) as writer:
        # Sequential writes, then an out-of-order write_at, then
        # sequential writes again: the logical position is restored.
        writer.write_bytes(records[0].encode())
        assert writer.tell() == len(records[0].encode())
        writer.write_at(records[2], sum(len(r.encode()) for r in records[:2]))
        assert writer.tell() == len(records[0].encode())
        writer.seek(len(records[0].encode()))
        writer.write_bytes(records[1].encode())
    assert path.read_bytes() == b"".join(r.encode() for r in records)
    assert list(Packet.iter_read(io.BytesIO(path.read_bytes()))) == records


def test_binary_writer_open_modes(tmp_path) -> None:
    path = tmp_path / "f.bin"
    with pytest.raises(ValueError, match="mode"):
        BinaryWriter.open(path, "w")
    with pytest.raises(FileNotFoundError):
        BinaryWriter.open(path, "r+b")
    with BinaryWriter.open(path, "wb") as writer:
        writer.write_at(b"abc", 0)
    assert path.read_bytes() == b"abc"
    with BinaryWriter.open(path, "r+b") as writer:
        writer.write_at(b"XYZ", 1)
    assert path.read_bytes() == b"aXYZ"


def test_indexed_records_example(tmp_path) -> None:
    records = [
        CtxRecord(flags=RecordFlags.HAS_PAYLOAD, kind=1, payload=b"data"),
        CtxRecord(flags=RecordFlags(0), kind=2, payload=None),
        CtxRecord(flags=RecordFlags.HAS_PAYLOAD, kind=3, payload=b"more"),
    ]
    encoded = [r.encode() for r in records]
    index_size = 1 + len(records) * 7
    entries = []
    offset = index_size
    for record, data in zip(records, encoded):
        entries.append(
            IndexEntry(offset=offset, size=len(data), flags=int(record.flags))
        )
        offset += len(data)
    path = tmp_path / "indexed.bin"
    with BinaryWriter.open(path) as writer:
        writer.write_at(Index(entries=entries), 0)
        for entry, data in zip(entries, encoded):
            writer.write_at(data, entry.offset)
    with BinaryReader.open(path) as reader:
        index = reader.read_at(Index, 0)
        assert isinstance(index, Index)
        got = [
            reader.read_at(
                CtxRecord,
                offset=entry.offset,
                size=entry.size,
                context={"flags": RecordFlags(entry.flags)},
            )
            for entry in index.entries
        ]
    assert got == records


def test_offset_decode_failure_restores_reader_position() -> None:
    class Pkt(BinaryModel):
        version: UInt8
        payload_off: Annotated[UInt16, Offset("payload")] = field(init=False)
        payload: Annotated[bytes, Prefixed(UInt16)]

    # A payload whose prefix claims 5 bytes but only 2 follow: the
    # target decode fails halfway through the Offset seek.
    data = b"\x01\x00\x03\x00\x05He"
    reader = BinaryReader(data)
    with pytest.raises(DecodeError) as excinfo:
        decode_into(Pkt, reader, "big", "Pkt")
    assert excinfo.value.is_incomplete
    # A failed decode leaves the reader where the record started: no
    # partially read record moves it.
    assert reader.offset() == 0


def test_indexed_file_example_module(tmp_path) -> None:
    """The examples/indexed_file.py build/read helpers round-trip."""
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "indexed_file",
        Path(__file__).resolve().parents[1] / "examples" / "indexed_file.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    records = [
        module.Record(flags=module.RecordFlags.HAS_PAYLOAD, kind=1, payload=b"data"),
        module.Record(flags=module.RecordFlags(0), kind=2, payload=None),
    ]
    path = tmp_path / "indexed.bin"
    module.build(str(path), records)
    assert module.read(str(path)) == records
