"""Incremental stream reading: one record at a time, without slurping.

A :class:`StreamReader` wraps a binary stream and exposes the same
interface the decoder uses for in-memory input, but it pulls bytes from
the stream only as the decoder asks for them -- and never asks for more
than the decoder needs, so a single ``read()`` leaves the stream
positioned exactly after the record. The buffer holds the current
record's bytes (plus the field currently being read) and is compacted
between records, so memory stays proportional to one record, not to
the whole stream.

The async side cannot await inside the synchronous decoder, so
:class:`AsyncRecordReader` fills a buffer and re-decodes from it,
telling "incomplete" (needs more data) from "invalid" (a real decode
error) by the error's ``is_incomplete`` flag. In exact mode it asks
the stream only for the bytes the failed read was short of, so the
stream stays positioned after the record; otherwise it reads ahead in
growing chunks. A model with a greedy bytes field reads to EOF first,
since only EOF ends such a record.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, BinaryIO

from ..errors import DecodeError
from ..limits import Limits
from ..types import BitOrderName, ByteOrderName
from .btype import BinaryType, is_unbounded_greedy
from .buffer import Reader
from .limits_check import (
    check_buffered_input,
    check_field_length,
    check_input_size,
)
from .runtime import decode_into
from .spec import specs_of

if TYPE_CHECKING:
    from ..model import AsyncReader, BinaryModel

_INITIAL_CHUNK = 4096
_MAX_CHUNK = 1 << 16


def has_greedy_bytes(cls: type[BinaryModel]) -> bool:
    """True if a record of the model can run to the end of the input.

    A greedy bytes field (no length mechanism) or a greedy list runs
    to the end of whatever reader it is decoded from, so the record
    only ends at EOF. The check walks the model's binary types
    recursively -- through nested models, lists of models, unions,
    and codec storages -- but a greedy field inside a
    ``Prefixed``/``Sized``/``Padded`` frame ends at the frame, not at
    EOF, and does not count.
    """

    def nested_specs(model_cls: type[BinaryModel]) -> list[BinaryType]:
        return [spec.btype for spec in specs_of(model_cls)]

    return any(is_unbounded_greedy(spec.btype, nested_specs) for spec in specs_of(cls))


def _detach_traceback(exc: DecodeError) -> None:
    """Detach an exception's traceback.

    A decode traceback references the Reader, which holds a
    memoryview over the streaming buffer; the buffer cannot be
    extended or compacted while that view is exported. Call this
    before mutating the buffer. The traceback is dropped, not
    saved: keeping any reference to it would keep the view alive
    across the next fill. An error re-raised after the detach
    keeps its path/offset/reason/``is_incomplete`` attributes;
    only the deep decoder frames are missing from its traceback.
    """
    exc.__traceback__ = None


def ensure_progress(consumed: int, path: str) -> None:
    """One zero-progress guard for every streaming entry point.

    A record that consumes zero bytes can never advance a stream,
    so a caller looping on it would loop forever. ``read``,
    ``iter_read``, ``read_async``, ``iter_read_async``,
    ``IncrementalParser.feed`` and ``IncrementalParser.close``
    all raise through this helper. Returning ``consumed == 0``
    from ``decode_partial`` is legitimate for a single call --
    looping on it is the caller's bug, and ``iter_read``/``feed``
    are the safe looping APIs.
    """
    if consumed <= 0:
        raise DecodeError("No progress reading stream", path=path)


class StreamReader(Reader):
    """A reader that pulls bytes from a binary stream on demand."""

    def __init__(
        self,
        stream: BinaryIO,
        bit_order: BitOrderName = "msb",
        limits: Limits | None = None,
    ) -> None:
        self.stream = stream
        # The buffer is the reader's _data: it grows as bytes arrive
        # and is compacted between records. Compaction is an offset,
        # not a memmove: _start is the index of the first unconsumed
        # byte, and the consumed prefix is only deleted once it
        # grows past 64 KiB (see compact()).
        self._data: bytes | bytearray | memoryview = bytearray()
        self._start = 0
        self.pos = 0
        self.bit_order: BitOrderName = bit_order
        self.limits = limits if limits is not None else Limits()
        self.depth = 0
        self._bit_byte = 0
        self._bit_pos = 0

    def remaining_total(self) -> int | None:
        # More data may arrive; the total is not known.
        return None

    def seek(self, pos: int, path: str = "") -> None:
        """Seek forward in a stream (offset/pointer fields).

        A stream cannot seek backwards, so an offset that points
        behind the current position is a decode error. A forward seek
        pulls the intervening bytes from the stream.
        """
        if self._bit_pos:
            raise DecodeError(
                "Cannot seek while a bit field is in progress",
                path=path,
                reason="Cannot seek while a bit field is in progress",
            )
        if pos < self.pos:
            raise DecodeError(
                f"Offset {pos} points behind the current position "
                f"{self.pos}; a stream cannot seek backwards",
                path=path,
                offset=pos,
                expected=f"at least {self.pos}",
                received=pos,
                reason="Offset points backwards in a stream",
            )
        if pos > self.pos:
            self._fill(pos - self.pos)
            if len(self._data) < pos:
                raise DecodeError(
                    f"Offset {pos} beyond end of input",
                    path=path,
                    offset=pos,
                    expected=f"at most {len(self._data)}",
                    received=pos,
                    reason="Offset out of range",
                )
            self.pos = pos

    def window(self, start: int, n: int) -> tuple[bytes, bool]:
        """Up to ``n`` bytes from ``start``, pulling exactly what is
        missing from the stream; more could follow unless it ended."""
        before = len(self._data)
        try:
            self._fill(start - self.pos + n)
        except DecodeError:
            pass
        data = self._data
        grew = len(data) > before
        # A copy: the buffer is compacted later, which a lingering view
        # of it would prevent.
        return bytes(data[start : start + n]), grew or len(data) - start >= n

    def _fill(self, n: int) -> None:
        """Buffer at least ``n`` bytes from the current position, or EOF.

        Each underlying read requests exactly the bytes still needed,
        so the stream is never over-read: after one record, the stream
        sits exactly after that record's last byte.
        """
        while len(self._data) - self.pos < n:
            needed = n - (len(self._data) - self.pos)
            chunk = self.stream.read(needed)
            if not chunk:
                return
            if isinstance(self._data, bytearray):
                self._data.extend(chunk)
            check_buffered_input(len(self._data) - self._start, self.limits)

    def read_to_end(self, path: str = "") -> bytes:
        """Read all remaining bytes (greedy fields drain to EOF)."""
        self.align_byte()
        out = bytearray(bytes(self._data[self.pos :]))
        self.pos = len(self._data)
        while True:
            chunk = self.stream.read(8192)
            if not chunk:
                break
            out.extend(chunk)
            check_field_length(len(out), self.limits, path=path)
            # A greedy record is one record: its drained size is
            # bounded by max_model_size too (bytes_consumed() alone
            # cannot see the drained bytes).
            check_input_size(len(out), self.limits, path=path)
        return bytes(out)

    def at_eof(self) -> bool:
        """True if no more bytes can be read (one byte is buffered)."""
        self._fill(1)
        return len(self._data) - self.pos == 0

    def compact(self) -> None:
        """Drop the bytes of the record just decoded.

        Called between records so the buffer stays proportional to one
        record. The consumed count includes a final partial byte.
        Compaction advances a start offset instead of memmoving the
        buffer on every record; the consumed prefix is deleted only
        once it passes 64 KiB, so a long stream of small records
        does not pay a memmove per record. The bit position is reset
        here: each record is byte-aligned on the wire (the encoder
        flushes bits at the end of a record), so a partial byte left
        over from a bit-model record is padding, not the next
        record's first bits.
        """
        consumed = self.bytes_consumed()
        self._start = consumed
        self.pos = consumed
        self._bit_byte = 0
        self._bit_pos = 0
        if self._start > 65536:
            if isinstance(self._data, bytearray):
                del self._data[: self._start]
            self.pos = 0
            self._start = 0


class AsyncRecordReader:
    """Reads records from an async reader through a buffer.

    With ``exact=True`` no byte past the record is requested, so the
    stream can be handed on after a single record. With
    ``exact=False`` the reader reads ahead in growing chunks and keeps
    the surplus for the next record, so it must own the stream.
    """

    def __init__(
        self,
        stream: AsyncReader,
        bit_order: BitOrderName = "msb",
        limits: Limits | None = None,
        *,
        exact: bool = False,
    ) -> None:
        self.stream = stream
        self.bit_order: BitOrderName = bit_order
        self.limits = limits if limits is not None else Limits()
        self.buffer = bytearray()
        # Offset into the buffer of the first unconsumed byte:
        # consuming a record advances _start instead of memmoving
        # the buffer (see _reclaim). The buffer is a bytearray so
        # _fill_more can extend it in place.
        self._start = 0
        self.chunk_size = _INITIAL_CHUNK
        self.exact = exact
        self.eof = False

    def _remaining(self) -> int:
        """Unconsumed bytes in the buffer."""
        return len(self.buffer) - self._start

    def _reclaim(self) -> None:
        """Drop the consumed prefix once it is worth doing.

        Called only when no decode is in flight (no live
        memoryview over the buffer), so the deletion cannot race
        a reader. An empty buffer resets the offset; a prefix
        past 64 KiB is deleted in one go.
        """
        if self._start == len(self.buffer):
            self.buffer.clear()
            self._start = 0
        elif self._start > 65536:
            del self.buffer[: self._start]
            self._start = 0

    def _decode[ModelT: "BinaryModel"](
        self,
        cls: type[ModelT],
        byte_order: ByteOrderName,
        context: Mapping[str, Any] | None,
    ) -> tuple[ModelT, int]:
        """Decode one record from the unconsumed buffer.

        The decode runs over a ``memoryview`` of the buffer -- no
        copy -- and the view is released when this returns, so the
        caller may reclaim the consumed prefix afterwards.
        """
        reader = Reader(
            memoryview(self.buffer)[self._start :],
            bit_order=self.bit_order,
            limits=self.limits,
        )
        try:
            instance = decode_into(
                cls, reader, byte_order, cls.__name__, context=context
            )
        except RecursionError as exc:
            raise DecodeError(
                "Maximum nesting depth exceeded (recursion limit reached)",
                path=cls.__name__,
                reason="Maximum nesting depth exceeded",
            ) from exc
        return instance, reader.bytes_consumed()

    async def _fill_more(self, needed: int = 1) -> bool:
        """Read more bytes; False if the stream is at EOF.

        Exact mode asks for ``needed`` bytes; read-ahead mode for the
        next chunk, whichever is larger.
        """
        size = needed if self.exact else max(needed, self.chunk_size)
        chunk = await self.stream.read(size)
        if not chunk:
            self.eof = True
            return False
        self.buffer.extend(chunk)
        check_buffered_input(self._remaining(), self.limits)
        if not self.exact:
            self.chunk_size = min(self.chunk_size * 2, _MAX_CHUNK)
        return True

    async def _drain(self) -> None:
        while await self._fill_more():
            pass

    async def read_record[ModelT: "BinaryModel"](
        self,
        cls: type[ModelT],
        byte_order: ByteOrderName,
        *,
        context: Mapping[str, Any] | None = None,
    ) -> ModelT | None:
        """Decode one record, or None at a clean end of stream.

        Raises DecodeError for truncated or invalid input, and for a
        record that makes no progress (a zero-size record with more
        data after it). ``context`` supplies values for the model's
        context fields.
        """
        if has_greedy_bytes(cls):
            # A greedy field only ends at EOF.
            await self._drain()
        while True:
            if not self._remaining():
                if self.eof:
                    return None
                if not await self._fill_more():
                    return None
            try:
                instance, consumed = self._decode(cls, byte_order, context)
            except DecodeError as exc:
                # Truncation means "needs more data" while the stream
                # is still open; any other error is invalid input.
                # The distinction is the error's type flag, never
                # its reason string.
                if exc.is_incomplete and not self.eof:
                    if (
                        exc.claimed is not None
                        and exc.claimed > self.limits.max_field_length
                    ):
                        raise
                    # The buffer is the prefix of one incomplete
                    # record: a record larger than max_model_size
                    # fails now, even under max_buffered_input.
                    check_input_size(self._remaining(), self.limits, path=cls.__name__)
                    # Detach the traceback before filling more: it
                    # holds the Reader's memoryview over the buffer.
                    _detach_traceback(exc)
                    if not await self._fill_more(_shortfall(exc)):
                        raise
                    continue
                raise
            check_input_size(consumed, self.limits, path=cls.__name__)
            ensure_progress(consumed, cls.__name__)
            self._start += consumed
            self._reclaim()
            return instance


def _shortfall(exc: DecodeError) -> int:
    """How many more bytes the failed read needed (at least 1)."""
    if isinstance(exc.expected, int) and isinstance(exc.available, int):
        return max(exc.expected - exc.available, 1)
    return 1


class IncrementalParser[ModelT: "BinaryModel"]:
    """Feeds a model records a chunk at a time.

    Bytes are appended to a buffer and complete records are decoded
    from it as they arrive; bytes after a record's end are retained for
    the next record. A decode failure flagged ``is_incomplete`` means
    the record is incomplete (more data may complete it), so the bytes
    are kept; any other decode error means the input is invalid and is
    raised immediately. A model with a greedy bytes field only ends at
    EOF, so its record is produced by ``close()``.
    """

    def __init__(
        self,
        cls: type[ModelT],
        byte_order: ByteOrderName,
        bit_order: BitOrderName = "msb",
        limits: Limits | None = None,
        *,
        context: Mapping[str, Any] | None = None,
    ) -> None:
        self.cls = cls
        self.byte_order: ByteOrderName = byte_order
        self.bit_order: BitOrderName = bit_order
        self.limits = limits if limits is not None else Limits()
        self.buffer = bytearray()
        # Offset into the buffer of the first unconsumed byte (see
        # AsyncRecordReader): consuming a record advances _start
        # instead of memmoving the buffer, and decoding runs over a
        # memoryview of the unconsumed bytes, not a copy.
        self._start = 0
        self.closed = False
        self._greedy = has_greedy_bytes(cls)
        # Parser-level context: every record this parser produces is
        # decoded with the same context. The mapping is copied, so
        # the caller's dict cannot mutate a running parser.
        self.context: dict[str, Any] = dict(context) if context is not None else {}

    def _remaining(self) -> int:
        """Unconsumed bytes in the buffer."""
        return len(self.buffer) - self._start

    def _reclaim(self) -> None:
        """Drop the consumed prefix once it is worth doing.

        Called only when no decode is in flight (no live
        memoryview over the buffer).
        """
        if self._start == len(self.buffer):
            self.buffer.clear()
            self._start = 0
        elif self._start > 65536:
            del self.buffer[: self._start]
            self._start = 0

    def _decode(self) -> tuple[ModelT, int]:
        """Decode one record from the unconsumed buffer.

        The decode runs over a ``memoryview`` of the buffer -- no
        copy -- and the view is released when this returns.
        """
        reader = Reader(
            memoryview(self.buffer)[self._start :],
            bit_order=self.bit_order,
            limits=self.limits,
        )
        try:
            instance = decode_into(
                self.cls,
                reader,
                self.byte_order,
                self.cls.__name__,
                context=self.context,
            )
        except RecursionError as exc:
            raise DecodeError(
                "Maximum nesting depth exceeded (recursion limit reached)",
                path=self.cls.__name__,
                reason="Maximum nesting depth exceeded",
            ) from exc
        return instance, reader.bytes_consumed()

    def feed(self, data: bytes | bytearray | memoryview) -> list[ModelT]:
        """Feed a chunk; return the records completed by it."""
        if self.closed:
            raise DecodeError(
                "Parser is closed", path=self.cls.__name__, reason="Parser closed"
            )
        self.buffer.extend(bytes(data))
        check_buffered_input(self._remaining(), self.limits)
        if self._greedy:
            # The buffer is one greedy record: it is already bounded
            # by max_model_size, not only by max_buffered_input.
            check_input_size(self._remaining(), self.limits, path=self.cls.__name__)
            # A greedy record only ends at EOF.
            return []
        records: list[ModelT] = []
        while self._remaining():
            try:
                instance, consumed = self._decode()
            except DecodeError as exc:
                if exc.is_incomplete:
                    if (
                        exc.claimed is not None
                        and exc.claimed > self.limits.max_field_length
                    ):
                        raise
                    # Detach the traceback before reclaiming: it
                    # holds the Reader's memoryview over the buffer.
                    _detach_traceback(exc)
                    break
                raise
            check_input_size(consumed, self.limits, path=self.cls.__name__)
            ensure_progress(consumed, self.cls.__name__)
            self._start += consumed
            records.append(instance)
        self._reclaim()
        if self._remaining():
            # What is left is the prefix of one incomplete record:
            # a record larger than max_model_size fails now, even
            # though the buffer is under max_buffered_input.
            check_input_size(self._remaining(), self.limits, path=self.cls.__name__)
        return records

    def close(self) -> ModelT | None:
        """Signal end of input; return the final record, if any.

        Raises DecodeError if the buffered bytes are a truncated
        record.
        """
        self.closed = True
        if not self._remaining():
            return None
        instance, consumed = self._decode()
        check_input_size(consumed, self.limits, path=self.cls.__name__)
        ensure_progress(consumed, self.cls.__name__)
        if consumed < self._remaining():
            raise DecodeError(
                "Unexpected trailing data",
                path=self.cls.__name__,
                offset=consumed,
                expected=0,
                available=self._remaining() - consumed,
                reason="Unexpected trailing data",
            )
        self.buffer.clear()
        self._start = 0
        return instance


__all__ = [
    "AsyncRecordReader",
    "IncrementalParser",
    "StreamReader",
    "ensure_progress",
    "has_greedy_bytes",
]
