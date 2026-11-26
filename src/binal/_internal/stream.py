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
:class:`AsyncRecordReader` fills a shared buffer in growing chunks and
re-decodes from the buffer, telling "incomplete" (needs more data)
from "invalid" (a real decode error) by the error's
``is_incomplete`` flag. A model with a greedy bytes field reads to EOF
first, since only EOF ends such a record.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, BinaryIO, cast

from ..errors import DecodeError
from ..limits import Limits
from .btype import BinaryType, is_unbounded_greedy
from .buffer import Reader
from .decoder import decode_into
from .limits_check import (
    check_buffered_input,
    check_field_length,
    check_input_size,
)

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
    ``Prefixed``/``Sized``/``Exact``/``Padded`` frame ends at the frame, not at
    EOF, and does not count.
    """

    def nested_specs(model_cls: type[Any]) -> list[BinaryType]:
        typed = cast("type[BinaryModel]", model_cls)
        return [spec.btype for spec in typed._binal_specs()]  # type: ignore[reportPrivateUsage]

    return any(
        is_unbounded_greedy(spec.btype, nested_specs)
        for spec in cls._binal_specs()  # type: ignore[reportPrivateUsage]
    )


class StreamReader(Reader):
    """A reader that pulls bytes from a binary stream on demand."""

    def __init__(
        self,
        stream: BinaryIO,
        bit_order: str = "msb",
        limits: Limits | None = None,
    ) -> None:
        self.stream = stream
        # The buffer is the reader's _data: it grows as bytes arrive and
        # is compacted between records.
        self._data: bytes | bytearray | memoryview = bytearray()
        self.pos = 0
        self.bit_order = bit_order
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
            self._data.extend(chunk)  # type: ignore[union-attr]
            check_buffered_input(len(self._data), self.limits)

    def read_to_end(self, path: str = "") -> bytes:
        """Read all remaining bytes (greedy fields drain to EOF)."""
        self.align_byte()
        out = bytearray(self._data[self.pos :])  # type: ignore[index]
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
        """
        consumed = self.bytes_consumed()
        del self._data[:consumed]  # type: ignore[index]
        self.pos = 0
        self._bit_byte = 0
        self._bit_pos = 0


class AsyncRecordReader:
    """Reads records from an async reader using a shared buffer.

    The buffer is shared across records, so bytes pulled past one
    record's end are kept for the next. A single-record read may pull
    extra bytes into the buffer; use an iterator (``iter_read_async``)
    to read several records from one stream without losing them.
    """

    def __init__(
        self,
        stream: AsyncReader,
        bit_order: str = "msb",
        limits: Limits | None = None,
    ) -> None:
        self.stream = stream
        self.bit_order = bit_order
        self.limits = limits if limits is not None else Limits()
        self.buffer = bytearray()
        self.chunk_size = _INITIAL_CHUNK
        self.eof = False

    async def _fill_more(self) -> bool:
        """Read one more chunk; False if the stream is at EOF."""
        chunk = await self.stream.read(self.chunk_size)
        if not chunk:
            self.eof = True
            return False
        self.buffer.extend(bytes(chunk))
        check_buffered_input(len(self.buffer), self.limits)
        self.chunk_size = min(self.chunk_size * 2, _MAX_CHUNK)
        return True

    async def _drain(self) -> None:
        while await self._fill_more():
            pass

    async def read_record[ModelT: "BinaryModel"](
        self,
        cls: type[ModelT],
        byte_order: str,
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
            if not self.buffer:
                if self.eof:
                    return None
                if not await self._fill_more():
                    return None
            reader = Reader(
                bytes(self.buffer),
                bit_order=self.bit_order,
                limits=self.limits,
            )
            try:
                instance = decode_into(
                    cls, reader, byte_order, cls.__name__, context=context
                )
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
                    check_input_size(len(self.buffer), self.limits, path=cls.__name__)
                    if not await self._fill_more():
                        raise
                    continue
                raise
            except RecursionError as exc:
                raise DecodeError(
                    "Maximum nesting depth exceeded (recursion limit reached)",
                    path=cls.__name__,
                    reason="Maximum nesting depth exceeded",
                ) from exc
            consumed = reader.bytes_consumed()
            check_input_size(consumed, self.limits, path=cls.__name__)
            if consumed <= 0:
                raise DecodeError("No progress reading stream", path=cls.__name__)
            del self.buffer[:consumed]
            return instance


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
        byte_order: str,
        bit_order: str = "msb",
        limits: Limits | None = None,
        *,
        context: Mapping[str, Any] | None = None,
    ) -> None:
        self.cls = cls
        self.byte_order = byte_order
        self.bit_order = bit_order
        self.limits = limits if limits is not None else Limits()
        self.buffer = bytearray()
        self.closed = False
        self._greedy = has_greedy_bytes(cls)
        # Parser-level context: every record this parser produces is
        # decoded with the same context. The mapping is copied, so
        # the caller's dict cannot mutate a running parser.
        self.context: dict[str, Any] = dict(context) if context is not None else {}

    def feed(self, data: bytes | bytearray | memoryview) -> list[ModelT]:
        """Feed a chunk; return the records completed by it."""
        if self.closed:
            raise DecodeError(
                "Parser is closed", path=self.cls.__name__, reason="Parser closed"
            )
        self.buffer.extend(bytes(data))
        check_buffered_input(len(self.buffer), self.limits)
        if self._greedy:
            # The buffer is one greedy record: it is already bounded
            # by max_model_size, not only by max_buffered_input.
            check_input_size(len(self.buffer), self.limits, path=self.cls.__name__)
            # A greedy record only ends at EOF.
            return []
        records: list[ModelT] = []
        while self.buffer:
            reader = Reader(
                bytes(self.buffer),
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
            except DecodeError as exc:
                if exc.is_incomplete:
                    if (
                        exc.claimed is not None
                        and exc.claimed > self.limits.max_field_length
                    ):
                        raise
                    break
                raise
            except RecursionError as exc:
                raise DecodeError(
                    "Maximum nesting depth exceeded (recursion limit reached)",
                    path=self.cls.__name__,
                    reason="Maximum nesting depth exceeded",
                ) from exc
            consumed = reader.bytes_consumed()
            check_input_size(consumed, self.limits, path=self.cls.__name__)
            if consumed <= 0:
                raise DecodeError("No progress reading stream", path=self.cls.__name__)
            del self.buffer[:consumed]
            records.append(instance)
        if self.buffer:
            # What is left is the prefix of one incomplete record:
            # a record larger than max_model_size fails now, even
            # though the buffer is under max_buffered_input.
            check_input_size(len(self.buffer), self.limits, path=self.cls.__name__)
        return records

    def close(self) -> ModelT | None:
        """Signal end of input; return the final record, if any.

        Raises DecodeError if the buffered bytes are a truncated
        record.
        """
        self.closed = True
        if not self.buffer:
            return None
        reader = Reader(
            bytes(self.buffer),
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
        consumed = reader.bytes_consumed()
        check_input_size(consumed, self.limits, path=self.cls.__name__)
        if consumed <= 0:
            raise DecodeError("No progress reading stream", path=self.cls.__name__)
        if consumed < len(self.buffer):
            raise DecodeError(
                "Unexpected trailing data",
                path=self.cls.__name__,
                offset=consumed,
                expected=0,
                available=len(self.buffer) - consumed,
                reason="Unexpected trailing data",
            )
        self.buffer.clear()
        return instance


__all__ = [
    "AsyncRecordReader",
    "IncrementalParser",
    "StreamReader",
    "has_greedy_bytes",
]
