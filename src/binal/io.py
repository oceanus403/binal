"""Public low-level binary I/O.

:class:`BinaryReader` and :class:`BinaryWriter` are the primitives
``BinaryModel`` is built on, exposed for code that needs to read or
write a binary format without declaring a model: custom codecs,
ad-hoc parsers, and formats whose shape is only known at runtime.

They are deliberately small: sequential reads and writes of integers,
floats, varints, bits, and bytes, with the same resource limits a
model enforces. For declarative modeling, use
:class:`~binal.BinaryModel` instead.

Random access: :meth:`BinaryReader.open` opens a file the reader
owns (closed by the context manager or :meth:`BinaryReader.close`),
and :meth:`BinaryReader.read_at` decodes one record at an absolute
file offset -- reading only that record's bytes, never the whole
file -- and restores the reader's position afterwards, on success
and on failure alike. :meth:`BinaryWriter.open` and
:meth:`BinaryWriter.write_at` are the symmetric write side. A
``StreamReader`` (a non-seekable stream) has no ``read_at``: it
cannot seek backwards, so random access is only on the file-backed
(and in-memory) ``BinaryReader``.

Indexed records need no framework: read an index model (one with
``Offset``/``Sized`` entries), then ``read_at`` per entry -- see
the tests for the pattern.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import IO, TYPE_CHECKING, BinaryIO, Literal, Self

from ._internal.buffer import Reader, Writer
from ._internal.context import check_context
from ._internal.limits_check import check_field_length, check_input_size
from ._internal.runtime import decode_into
from ._internal.spec import config_of
from .errors import DecodeError, EncodeError
from .limits import Limits
from .types import BitOrderName

if TYPE_CHECKING:
    from .model import BinaryModel

__all__ = ["BinaryReader", "BinaryWriter"]


def _pread_all(fileno: int, n: int, offset: int) -> bytes:
    """Read exactly ``n`` bytes at ``offset`` without moving the file position."""
    out = bytearray()
    pread = getattr(os, "pread", None)
    if pread is not None:
        while len(out) < n:
            chunk = pread(fileno, n - len(out), offset + len(out))
            if not chunk:
                break
            out.extend(chunk)
        return bytes(out)
    # Portable fallback for platforms without os.pread (e.g. Windows):
    # lseek + read, restoring the original file position afterwards.
    saved = os.lseek(fileno, 0, os.SEEK_CUR)
    try:
        os.lseek(fileno, offset, os.SEEK_SET)
        while len(out) < n:
            chunk = os.read(fileno, n - len(out))
            if not chunk:
                break
            out.extend(chunk)
    finally:
        os.lseek(fileno, saved, os.SEEK_SET)
    return bytes(out)


def _is_int(value: object) -> bool:
    """True for a real int (a bool is not an offset/size)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _pwrite_all(fileno: int, data: bytes, offset: int) -> None:
    """Write all of ``data`` at ``offset`` without moving the file position."""
    view = memoryview(data)
    pwrite = getattr(os, "pwrite", None)
    if pwrite is not None:
        while view:
            written = pwrite(fileno, view, offset)
            if written <= 0:
                raise OSError("short write to file")
            offset += written
            view = view[written:]
        return
    # Portable fallback for platforms without os.pwrite (e.g. Windows):
    # lseek + write, restoring the original file position afterwards.
    saved = os.lseek(fileno, 0, os.SEEK_CUR)
    try:
        os.lseek(fileno, offset, os.SEEK_SET)
        while view:
            written = os.write(fileno, view)
            if written <= 0:
                raise OSError("short write to file")
            view = view[written:]
    finally:
        os.lseek(fileno, saved, os.SEEK_SET)


class BinaryReader(Reader):
    """A sequential binary reader: ints, floats, varints, bits, bytes.

    ``BinaryReader(data)`` reads from ``data`` (bytes, bytearray, or
    memoryview). ``read_int(bits, signed, byte_order)``,
    ``read_float(format, byte_order)``, ``read_varint(kind, zigzag)``,
    ``read_bits(width)``, and ``read_bytes(n)`` consume input and
    raise :class:`~binal.DecodeError` on truncation or overlong
    varints. ``seek(pos)`` moves to an absolute byte position;
    ``remaining()`` and ``at_eof()`` report what is left. Limits
    (``max_field_length``, ``max_varint_bytes``, ...) come from
    :class:`~binal.Limits` and are checked before allocation.

    A file-backed reader, from :meth:`open`, owns its file object:
    it reads through ``os.pread`` (sequential reads advance the
    logical position; nothing is loaded into memory up front), and
    closes the file on :meth:`close` or on leaving the context
    manager. Its ``data`` property is empty -- a file-backed reader
    has no in-memory input; use :meth:`read_at` to decode records
    from it.
    """

    def __init__(
        self,
        data: bytes | bytearray | memoryview = b"",
        bit_order: BitOrderName = "msb",
        limits: Limits | None = None,
        *,
        _file: BinaryIO | None = None,
        _file_size: int | None = None,
    ) -> None:
        super().__init__(b"" if _file is not None else data, bit_order, limits)
        self._file = _file
        self._file_size = _file_size
        self._closed = False

    # -- File ownership ---------------------------------------------------

    @classmethod
    def open(cls, path: str | Path, *, limits: Limits | None = None) -> Self:
        """Open a file for random-access reading.

        Returns a reader that owns the file object: it is closed by
        the context manager or by :meth:`close`. The file is not
        loaded into memory; reads go through ``os.pread`` when
        available, with a portable fallback.
        """
        file = open(path, "rb")  # noqa: SIM115 - ownership transfers to the reader
        try:
            size = os.fstat(file.fileno()).st_size
        except Exception:
            file.close()
            raise
        return cls(bit_order="msb", limits=limits, _file=file, _file_size=size)

    @property
    def closed(self) -> bool:
        """True after :meth:`close` (a file-backed reader)."""
        return self._closed

    def close(self) -> None:
        """Close the owned file, if any. Idempotent."""
        if self._closed:
            return
        self._closed = True
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- Position ----------------------------------------------------------

    @property
    def file_size(self) -> int | None:
        """Size of the backing file, or None for an in-memory reader."""
        return self._file_size

    def window(self, start: int, n: int) -> tuple[bytes, bool]:
        """Up to ``n`` bytes from ``start`` and whether more follow; a
        file-backed reader reads just those bytes from the file."""
        if self._file is None or self._file_size is None:
            return super().window(start, n)
        n = max(0, min(n, self._file_size - start))
        data = _pread_all(self._file.fileno(), n, start)
        return data, start + n < self._file_size

    def _check_open(self, path: str = "") -> None:
        if self._closed:
            raise DecodeError(
                "BinaryReader is closed", path=path, reason="Reader closed"
            )

    # -- File-backed sequential reads --------------------------------------
    # In-memory readers use Reader's implementations directly. A
    # file-backed reader keeps its position as a logical file offset
    # and reads through os.pread, so sequential reads never load the
    # file.

    def remaining(self) -> int:
        if self._file is None:
            return super().remaining()
        assert self._file_size is not None
        if self._bit_pos:
            return self._file_size - self.pos - 1
        return self._file_size - self.pos

    def bits_remaining(self) -> int:
        if self._file is None:
            return super().bits_remaining()
        assert self._file_size is not None
        return (self._file_size - self.pos) * 8 - self._bit_pos

    def at_eof(self) -> bool:
        if self._file is None:
            return super().at_eof()
        assert self._file_size is not None
        return self.pos >= self._file_size

    def seek(self, pos: int, path: str = "") -> None:
        if self._file is None:
            super().seek(pos, path)
            return
        self._check_open(path)
        if self._bit_pos:
            raise DecodeError(
                "Cannot seek while a bit field is in progress",
                path=path,
                reason="Cannot seek while a bit field is in progress",
            )
        assert self._file_size is not None
        if pos < 0 or pos > self._file_size:
            raise DecodeError(
                f"Offset {pos} out of range for file of {self._file_size} bytes",
                path=path,
                offset=pos,
                expected=f"between 0 and {self._file_size}",
                received=pos,
                reason="Offset out of range",
            )
        self.pos = pos

    def read_bytes(self, n: int, path: str = "") -> bytes:
        if self._file is None:
            return super().read_bytes(n, path)
        self._check_open(path)
        if n < 0:
            raise DecodeError(
                f"Negative length {n}",
                path=path,
                offset=self.pos,
                expected="a non-negative length",
                received=n,
                reason="Negative length",
            )
        self.align_byte()
        self._ensure(n, path)
        assert self._file is not None
        chunk = _pread_all(self._file.fileno(), n, self.pos)
        if len(chunk) < n:
            raise DecodeError(
                "Unexpected end of input",
                path=path,
                offset=self.pos,
                expected=n,
                available=len(chunk),
                reason="Unexpected end of input",
                is_incomplete=True,
                claimed=n,
            )
        self.pos += n
        return chunk

    def read_bits(self, width: int, path: str = "") -> int:
        if self._file is None:
            return super().read_bits(width, path)
        self._check_open(path)
        if width == 0:
            return 0
        result = 0
        bits_read = 0
        assert self._file is not None
        fileno = self._file.fileno()
        while bits_read < width:
            if self._bit_pos == 0:
                self._ensure(1, path)
                self._bit_byte = _pread_all(fileno, 1, self.pos)[0]
            avail = 8 - self._bit_pos
            take = min(avail, width - bits_read)
            if self.bit_order == "msb":
                shift = 8 - self._bit_pos - take
                chunk = (self._bit_byte >> shift) & ((1 << take) - 1)
                result = (result << take) | chunk
            else:
                chunk = (self._bit_byte >> self._bit_pos) & ((1 << take) - 1)
                result |= chunk << bits_read
            self._bit_pos += take
            bits_read += take
            if self._bit_pos == 8:
                self.pos += 1
                self._bit_pos = 0
        return result

    def read_to_end(self, path: str = "") -> bytes:
        """Read all remaining bytes (greedy fields)."""
        if self._file is None:
            return super().read_to_end(path)
        self._check_open(path)
        self.align_byte()
        out = bytearray()
        remaining = self.remaining()
        while remaining:
            step = min(remaining, 1 << 20)
            assert self._file is not None
            chunk = _pread_all(self._file.fileno(), step, self.pos)
            if not chunk:
                break
            out.extend(chunk)
            self.pos += len(chunk)
            remaining -= len(chunk)
            check_field_length(len(out), self.limits, path=path)
            check_input_size(len(out), self.limits, path=path)
        return bytes(out)

    # -- Models -------------------------------------------------------------

    def read_model[ModelT: BinaryModel](
        self, model: type[ModelT], *, context: Mapping[str, object] | None = None
    ) -> ModelT:
        """Decode one record at the current position and move past it.

        The record starts at the next byte boundary and is decoded with
        the model's own bit order and limits, exactly as
        :meth:`BinaryModel.decode_partial` would.
        """
        self._check_open(model.__name__)
        config = config_of(model)
        self.align_byte()
        saved_order, saved_limits = self.bit_order, self.limits
        start = self.pos
        self.bit_order, self.limits = config.bit_order, config.limits
        try:
            instance = decode_into(
                model,
                self,
                config.byte_order,
                model.__name__,
                context=check_context(model, context),
            )
        finally:
            self.bit_order, self.limits = saved_order, saved_limits
        self.align_byte()
        check_input_size(self.pos - start, config.limits, path=model.__name__)
        return instance

    # -- Random access ------------------------------------------------------

    def read_at[ModelT: BinaryModel](
        self,
        model: type[ModelT],
        offset: int,
        size: int | None = None,
        *,
        context: Mapping[str, object] | None = None,
    ) -> ModelT:
        """Decode one record at an absolute offset.

        ``offset`` is absolute, from the start of the file (or of
        the in-memory input). At most ``size`` bytes are read -- the
        whole file is never loaded: a file-backed reader reads
        exactly ``size`` bytes with ``os.pread``, an in-memory
        reader takes a ``memoryview`` slice without copying. The
        record is decoded with ``context``, as in
        :meth:`BinaryModel.decode`.

        Bounds are validated *before* reading, as a structured
        :class:`~binal.DecodeError` carrying the offset and size,
        not a bare ``OSError``/``ValueError``: ``0 <= offset``,
        ``size >= 0``, ``offset + size <= file size``.

        If ``size`` is given, the record must consume exactly
        ``size`` bytes: trailing bytes inside the window are an
        error (the same trailing-data rule as ``decode()``), and a
        record needing more than ``size`` bytes is a truncation
        error, not a silent read-past. If ``size`` is None, the
        record is self-delimiting: it is decoded until the model
        ends, bounded by ``Limits.max_model_size`` and by EOF.

        The reader's position is restored to where it was before
        the call, on success and on failure alike.
        """
        self._check_open(model.__name__)
        if not _is_int(offset):
            raise DecodeError(
                f"Offset must be an integer, got {offset!r}",
                path=model.__name__,
                received=offset,
                reason="Invalid offset",
            )
        if size is not None and not _is_int(size):
            raise DecodeError(
                f"Size must be an integer or None, got {size!r}",
                path=model.__name__,
                received=size,
                reason="Invalid size",
            )
        if self._file is not None:
            assert self._file_size is not None
            total = self._file_size
        else:
            total = len(self._data)
        limits = config_of(model).limits
        if offset < 0 or offset > total:
            raise DecodeError(
                f"Offset {offset} out of range for input of {total} bytes",
                path=model.__name__,
                offset=offset,
                expected=f"between 0 and {total}",
                received=offset,
                reason="Offset out of range",
            )
        if size is not None:
            if size < 0:
                raise DecodeError(
                    f"Negative size {size}",
                    path=model.__name__,
                    offset=offset,
                    expected="a non-negative size",
                    received=size,
                    reason="Negative size",
                )
            if offset + size > total:
                raise DecodeError(
                    f"Window [{offset}, {offset + size}) exceeds input "
                    f"of {total} bytes",
                    path=model.__name__,
                    offset=offset,
                    expected=f"at most {total - offset} bytes at offset {offset}",
                    received=size,
                    reason="Window out of range",
                )
            check_input_size(size, limits, path=model.__name__)
        merged = check_context(model, context)
        checkpoint = self.checkpoint()
        try:
            if size is not None:
                if self._file is not None:
                    assert self._file is not None
                    window: bytes | memoryview = _pread_all(
                        self._file.fileno(), size, offset
                    )
                else:
                    window = memoryview(self._data)[offset : offset + size]
                reader = Reader(
                    window,
                    bit_order=config_of(model).bit_order,
                    limits=limits,
                )
                try:
                    instance = decode_into(
                        model,
                        reader,
                        config_of(model).byte_order,
                        model.__name__,
                        context=merged,
                    )
                except DecodeError as exc:
                    if exc.is_incomplete:
                        raise DecodeError(
                            f"Record at offset {offset} needs more than {size} bytes",
                            path=model.__name__,
                            offset=offset,
                            expected=f"at most {size} bytes",
                            reason="Record overruns its window",
                        ) from exc
                    raise
                except RecursionError as exc:
                    raise DecodeError(
                        "Maximum nesting depth exceeded (recursion limit reached)",
                        path=model.__name__,
                        reason="Maximum nesting depth exceeded",
                    ) from exc
                consumed = reader.bytes_consumed()
                if consumed != size:
                    raise DecodeError(
                        "Unexpected trailing data",
                        path=model.__name__,
                        offset=offset + consumed,
                        expected=0,
                        available=size - consumed,
                        reason="Unexpected trailing data",
                    )
                return instance
            # Self-delimiting: bounded by max_model_size and by EOF.
            remaining = total - offset
            cap = min(remaining, limits.max_model_size)
            if self._file is not None:
                assert self._file is not None
                window = _pread_all(self._file.fileno(), cap, offset)
            else:
                window = memoryview(self._data)[offset : offset + cap]
            reader = Reader(
                window,
                bit_order=config_of(model).bit_order,
                limits=limits,
            )
            try:
                instance = decode_into(
                    model,
                    reader,
                    config_of(model).byte_order,
                    model.__name__,
                    context=merged,
                )
            except DecodeError as exc:
                if exc.is_incomplete and cap == limits.max_model_size:
                    # The window was capped by the limit, not by EOF:
                    # the record is larger than max_model_size.
                    check_input_size(cap + 1, limits, path=model.__name__)
                raise
            except RecursionError as exc:
                raise DecodeError(
                    "Maximum nesting depth exceeded (recursion limit reached)",
                    path=model.__name__,
                    reason="Maximum nesting depth exceeded",
                ) from exc
            check_input_size(reader.bytes_consumed(), limits, path=model.__name__)
            return instance
        finally:
            self.restore(checkpoint)


class BinaryWriter(Writer):
    """A sequential binary writer: ints, floats, varints, bits, bytes.

    ``write_int(value, bits, signed, byte_order)``,
    ``write_float(value, format, byte_order)``,
    ``write_varint(value, kind, zigzag)``, ``write_bits(value, width)``,
    and ``write_bytes(value)`` append to the output; ``bytes()``
    returns the accumulated bytes. ``tell()`` is the current byte
    position (a pending partial byte counts); ``tell_bits()`` is the
    bit position. ``flush_bits()`` pads the current partial byte.

    A file-backed writer, from :meth:`open`, owns its file object.
    Sequential writes are buffered and written to the file at the
    logical position by :meth:`flush` (called by :meth:`close` and
    by :meth:`write_at` before it writes elsewhere, and by
    :meth:`seek`); :meth:`write_at` writes at an absolute offset
    and restores the logical position afterwards.
    """

    def __init__(
        self,
        bit_order: BitOrderName = "msb",
        limits: Limits | None = None,
        *,
        _file: IO[bytes] | None = None,
    ) -> None:
        super().__init__(bit_order, limits)
        self._file = _file
        self._file_pos = 0
        self._closed = False

    # -- File ownership ---------------------------------------------------

    @classmethod
    def open(cls, path: str | Path, mode: Literal["wb", "r+b"] = "wb") -> Self:
        """Open a file for random-access writing.

        ``mode`` is ``"wb"`` (truncate/create) or ``"r+b"``
        (read/write an existing file). Returns a writer that owns
        the file object: it is closed by the context manager or by
        :meth:`close`.
        """
        if mode not in ("wb", "r+b"):
            raise ValueError(
                f"BinaryWriter.open mode must be 'wb' or 'r+b', got {mode!r}"
            )
        return cls(_file=open(path, mode))

    @property
    def closed(self) -> bool:
        """True after :meth:`close` (a file-backed writer)."""
        return self._closed

    def flush(self) -> None:
        """Write buffered sequential bytes to the file, if any."""
        if self._file is None or self._closed:
            return
        self.flush_bits()
        if not self.data:
            return
        assert self._file is not None
        _pwrite_all(self._file.fileno(), bytes(self.data), self._file_pos)
        self._file_pos += len(self.data)
        self.data.clear()

    def close(self) -> None:
        """Flush and close the owned file, if any. Idempotent."""
        if self._closed:
            return
        if self._file is not None:
            try:
                self.flush()
            finally:
                self._file.close()
                self._file = None
        self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- Position ----------------------------------------------------------

    def tell(self) -> int:
        if self._file is None:
            return super().tell()
        return self._file_pos + len(self.data) + (1 if self._nbits else 0)

    def tell_bits(self) -> int:
        if self._file is None:
            return super().tell_bits()
        return (self._file_pos + len(self.data)) * 8 + self._nbits

    def seek(self, pos: int) -> None:
        """Move the logical file position (flushes buffered bytes)."""
        if self._file is None:
            raise ValueError("seek is only available on a file-backed writer")
        if pos < 0:
            raise ValueError(f"seek position must be non-negative, got {pos}")
        self.flush()
        self._file_pos = pos

    # -- Models -------------------------------------------------------------

    def write_model(self, value: BinaryModel) -> int:
        """Encode ``value`` at the next byte boundary; return its size."""
        payload = value.encode()
        self.flush_bits()
        self.write_bytes(payload)
        return len(payload)

    # -- Random access ------------------------------------------------------

    def write_at(
        self,
        value: BinaryModel | bytes | bytearray | memoryview,
        offset: int,
    ) -> int:
        """Write ``value`` at an absolute file offset.

        ``value`` is a :class:`~binal.BinaryModel` instance or raw
        bytes. The logical
        position is restored afterwards, on success and on failure
        alike. Pending sequential bytes are flushed first, so the
        file reflects them before the out-of-order write lands.
        Returns the number of bytes written.
        """
        if self._file is None:
            raise ValueError("write_at is only available on a file-backed writer")
        if self._closed:
            raise EncodeError("BinaryWriter is closed")
        if not _is_int(offset) or offset < 0:
            raise EncodeError(
                f"Offset must be a non-negative integer, got {offset!r}",
                received=offset,
            )
        if isinstance(value, bytes | bytearray | memoryview):
            payload = bytes(value)
        else:
            payload = value.encode()
        self.flush()
        saved = self._file_pos
        try:
            assert self._file is not None
            _pwrite_all(self._file.fileno(), payload, offset)
        finally:
            self._file_pos = saved
        return len(payload)
