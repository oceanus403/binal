"""Binary models: the public modeling interface."""

from __future__ import annotations

import copy
import typing
from collections.abc import AsyncIterator, Iterator, Mapping
from dataclasses import field as dataclass_field
from pathlib import Path
from typing import Any, BinaryIO, Self, cast, dataclass_transform

from ._internal.btype import UnionType, kind_name
from ._internal.buffer import Reader, Writer
from ._internal.compiler import compile_fields, resolve_type_hints
from ._internal.decoder import decode_into
from ._internal.encoder import encode_into
from ._internal.limits_check import check_input_size, check_output_size
from ._internal.sizes import (
    compute_field_layout,
    compute_fixed_size,
    derived_length,
)
from ._internal.spec import FieldSpec
from ._internal.stream import (
    AsyncRecordReader,
    IncrementalParser,
    StreamReader,
    ensure_progress,
)
from ._internal.validate import validate_model
from .context import merge_context
from .errors import DecodeError, EncodeError, SchemaError, ValidationError
from .layout import ModelLayout
from .limits import Limits
from .schema import FieldInfo, Schema
from .types import IntegerCodec


class AsyncReader(typing.Protocol):
    """An async byte source, e.g. ``asyncio.StreamReader``."""

    async def read(self, n: int = -1) -> bytes: ...


class AsyncWriter(typing.Protocol):
    """An async byte sink, e.g. ``asyncio.StreamWriter``."""

    def write(self, data: bytes) -> None: ...

    def drain(self) -> Any: ...


def _hashable_value(value: Any) -> Any:
    """A hashable stand-in for a field value, for ``__hash__``.

    Lists and tuples hash as tuples (recursively), bytearrays as
    bytes, dicts as tuples of their items, sets as frozensets. Any
    other unhashable value falls back to its repr, so hashing never
    raises for a value ``__eq__`` can compare.
    """
    if isinstance(value, list):
        return tuple(_hashable_value(item) for item in cast(list[Any], value))
    if isinstance(value, tuple):
        return tuple(_hashable_value(item) for item in cast(tuple[Any, ...], value))
    if isinstance(value, bytearray):
        return bytes(value)
    if isinstance(value, dict):
        return tuple(
            (key, _hashable_value(item))
            for key, item in cast(dict[Any, Any], value).items()
        )
    if isinstance(value, (set, frozenset)):
        return frozenset(_hashable_value(item) for item in cast(set[Any], value))
    try:
        hash(value)
    except TypeError:
        return repr(value)
    return value


@dataclass_transform(
    eq_default=False,
    order_default=False,
    kw_only_default=False,
    frozen_default=False,
    field_specifiers=(dataclass_field,),
)
class BinaryModel:
    """Base class for binary models.

    Subclasses declare fields with type annotations::

        class Packet(BinaryModel, byte_order="big"):
            version: UInt8
            payload: Annotated[bytes, Prefixed(UInt16)]

    The constructor is synthesized from the field declarations: every
    declared field is a constructor parameter of its declared type,
    in declaration order, usable positionally or by keyword. A field
    with a class-level default is optional. Fields derived by the
    schema -- ``Const``, ``LengthOf``, ``CountOf``, ``Checksum``,
    ``Offset``, ``Padding`` -- take no constructor argument; mark
    them ``= field(init=False)`` (from ``dataclasses``) so the
    synthesized constructor excludes them. A ``When``-guarded or
    ``Optional`` field defaults to ``None`` at runtime; give it an
    explicit ``= None`` default so the constructor treats it as
    optional too.
    """

    _binal_byte_order: str = "big"
    _binal_bit_order: str = "msb"
    _binal_limits: Limits = Limits()
    _binal_specs_cache: list[FieldSpec] | None = None
    # BitModel storage (set only by BitModel.__init_subclass__):
    # the storage width in bits, and the storage codec's own byte
    # order when it declares one. None on every other model.
    _binal_bit_storage_bits: int | None = None
    _binal_bit_storage_order: str | None = None

    def __init_subclass__(
        cls,
        byte_order: str = "big",
        bit_order: str = "msb",
        limits: Limits | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init_subclass__(**kwargs)
        if byte_order not in ("big", "little"):
            raise SchemaError(
                f"byte_order must be 'big' or 'little', got {byte_order!r}"
            )
        if bit_order not in ("msb", "lsb"):
            raise SchemaError(f"bit_order must be 'msb' or 'lsb', got {bit_order!r}")
        cls._binal_byte_order = byte_order
        cls._binal_bit_order = bit_order
        cls._binal_limits = limits if limits is not None else Limits()
        cls._binal_specs_cache = None
        cls._binal_compiling = False
        # Compile eagerly so schema mistakes fail at class definition.
        # If the annotations cannot be resolved yet (a forward reference
        # to a class defined later, including the class itself), defer
        # compilation to first use. Resolution can fail with several
        # exception types, so any failure defers.
        try:
            hints = resolve_type_hints(cls)
        except Exception:  # noqa: BLE001 - any resolution failure defers
            return
        cls._binal_specs_cache = compile_fields(cls, hints=hints)

    @classmethod
    def _binal_specs(cls) -> list[FieldSpec]:
        if cls._binal_specs_cache is None:
            cls._binal_specs_cache = compile_fields(cls)
        return cls._binal_specs_cache

    @classmethod
    def _binal_specs_by_name(cls) -> dict[str, FieldSpec]:
        return {s.name: s for s in cls._binal_specs()}

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        specs = self.__class__._binal_specs()
        init_specs = [s for s in specs if s.is_init_field]
        if len(args) > len(init_specs):
            raise TypeError(
                f"{type(self).__name__} takes at most {len(init_specs)} positional arguments"
            )
        values: dict[str, Any] = {}
        for i, spec in enumerate(init_specs):
            if i < len(args):
                values[spec.name] = args[i]
            elif spec.name in kwargs:
                values[spec.name] = kwargs.pop(spec.name)
            elif spec.has_default:
                values[spec.name] = copy.deepcopy(spec.default)
            elif spec.when is not None:
                values[spec.name] = None
            else:
                # Optional (union with None) defaults to None.
                if isinstance(spec.btype, UnionType):
                    values[spec.name] = None
                else:
                    raise TypeError(f"Missing required field: {spec.name!r}")
        if kwargs:
            unknown = ", ".join(sorted(kwargs))
            raise TypeError(f"Unknown fields for {type(self).__name__}: {unknown}")

        for spec in init_specs:
            object.__setattr__(self, spec.name, values[spec.name])

        # Derived / constant fields.
        specs_by_name = self.__class__._binal_specs_by_name()
        for spec in specs:
            if spec.const is not None:
                object.__setattr__(self, spec.name, spec.const.value)
            elif spec.padding is not None:
                object.__setattr__(self, spec.name, b"\x00" * spec.padding.length)
            elif spec.length_of is not None:
                target = values.get(spec.length_of.field)
                target_spec = specs_by_name.get(spec.length_of.field)
                target_btype = target_spec.btype if target_spec is not None else None
                object.__setattr__(
                    self, spec.name, derived_length(target, target_btype)
                )
            elif spec.count_of is not None:
                target = values.get(spec.count_of.field)
                object.__setattr__(
                    self, spec.name, len(target) if target is not None else 0
                )
            elif spec.checksum is not None:
                object.__setattr__(self, spec.name, 0)
            elif spec.offset is not None:
                # The target's position is only known at encode time.
                object.__setattr__(self, spec.name, 0)

        # Validate. One validation function for all three paths
        # (construction, encoding, decoding): field types, field and
        # element constraints, nested models, derived consistency,
        # then __binal_validate__.
        validate_model(self, path=type(self).__name__, phase="construct")

    def __eq__(self, other: object) -> bool:
        if type(other) is not type(self):
            return NotImplemented
        # Compare init fields only: derived values (lengths, counts,
        # checksums) are functions of them, so a fresh instance and a
        # decoded one compare equal even though their stored derived
        # values differ (0 vs. the computed digest).
        for spec in self.__class__._binal_specs():
            if not spec.is_init_field:
                continue
            if getattr(self, spec.name, None) != getattr(other, spec.name, None):
                return False
        return True

    def __hash__(self) -> int:
        # Consistent with __eq__: the init-field values tuple. Models
        # stay mutable, so a hash is only stable while the instance
        # is not mutated -- do not mutate a model while it is a dict
        # key or a set member.
        return hash(
            tuple(
                _hashable_value(getattr(self, spec.name, None))
                for spec in self.__class__._binal_specs()
                if spec.is_init_field
            )
        )

    def __repr__(self) -> str:
        specs = self.__class__._binal_specs()
        parts: list[str] = []
        for spec in specs:
            if not spec.is_init_field:
                continue
            parts.append(f"{spec.name}={getattr(self, spec.name, None)!r}")
        return f"{type(self).__name__}({', '.join(parts)})"

    # -- Encoding / decoding -------------------------------------------------

    def encode(
        self, *, context: Mapping[str, Any] | None = None, **kwargs: Any
    ) -> bytes:
        """Encode this instance.

        ``context`` supplies values for the model's context fields
        (and for nested models' context fields), as a mapping or as
        keyword arguments named after the fields.
        """
        writer = Writer(
            bit_order=self.__class__._binal_bit_order,
            limits=self.__class__._binal_limits,
        )
        try:
            encode_into(
                self,
                writer,
                self.__class__._binal_byte_order,
                type(self).__name__,
                context=merge_context(context, kwargs),
            )
        except RecursionError as exc:
            raise EncodeError(
                "Maximum nesting depth exceeded (recursion limit reached)",
                path=type(self).__name__,
            ) from exc
        out = writer.bytes()
        # max_model_size bounds a single model in either direction.
        check_output_size(
            len(out), self.__class__._binal_limits, path=type(self).__name__
        )
        return out

    @classmethod
    def decode(
        cls,
        data: bytes | bytearray | memoryview,
        *,
        context: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> Self:
        """Decode one record from ``data``.

        ``context`` supplies values for the model's context fields
        (and for nested models' context fields), as a mapping or as
        keyword arguments named after the fields. A missing required
        context field raises ``ValidationError`` before any byte is
        read.
        """
        raw = bytes(data)
        check_input_size(len(raw), cls._binal_limits, path=cls.__name__)
        reader = Reader(raw, bit_order=cls._binal_bit_order, limits=cls._binal_limits)
        try:
            instance = decode_into(
                cls,
                reader,
                cls._binal_byte_order,
                cls.__name__,
                context=merge_context(context, kwargs),
            )
        except RecursionError as exc:
            raise DecodeError(
                "Maximum nesting depth exceeded (recursion limit reached)",
                path=cls.__name__,
                reason="Maximum nesting depth exceeded",
            ) from exc
        # Reject trailing data.
        remaining = reader.remaining()
        if remaining:
            raise DecodeError(
                "Unexpected trailing data",
                path=cls.__name__,
                offset=reader.bytes_consumed(),
                expected=0,
                available=remaining,
                reason="Unexpected trailing data",
            )
        return instance

    @classmethod
    def decode_partial(
        cls,
        data: bytes | bytearray | memoryview,
        offset: int = 0,
        *,
        context: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> tuple[Self, int]:
        """Decode one record starting at ``offset``.

        Returns the instance and the number of bytes it consumed.
        Bytes after the record are left for the caller (unlike
        ``decode()``, which rejects trailing data). Error offsets are
        relative to the start of ``data``, not to ``offset``.
        ``context`` supplies values for the model's context fields,
        as a mapping or as keyword arguments named after them.
        """
        raw = bytes(data)
        if offset < 0 or offset > len(raw):
            raise DecodeError(
                f"Offset {offset} out of range for input of {len(raw)} bytes",
                path=cls.__name__,
                offset=offset,
                expected=f"between 0 and {len(raw)}",
                received=offset,
                reason="Offset out of range",
            )
        reader = Reader(
            raw[offset:],
            bit_order=cls._binal_bit_order,
            limits=cls._binal_limits,
        )
        try:
            instance = decode_into(
                cls,
                reader,
                cls._binal_byte_order,
                cls.__name__,
                context=merge_context(context, kwargs),
            )
        except RecursionError as exc:
            raise DecodeError(
                "Maximum nesting depth exceeded (recursion limit reached)",
                path=cls.__name__,
                reason="Maximum nesting depth exceeded",
            ) from exc
        except DecodeError as exc:
            if exc.offset is not None:
                exc.offset += offset
            raise
        except ValidationError as exc:
            if exc.offset is not None:
                exc.offset += offset
            raise
        # max_model_size is per record: the bytes this record
        # consumed, not the size of the whole input the caller
        # happened to hand in.
        check_input_size(reader.bytes_consumed(), cls._binal_limits, path=cls.__name__)
        return instance, reader.bytes_consumed()

    @classmethod
    def incremental_parser(
        cls, *, context: Mapping[str, Any] | None = None, **kwargs: Any
    ) -> IncrementalParser[Self]:
        """A parser that decodes records from chunks fed over time.

        ``context`` is parser-level: every record it produces is
        decoded with the same context.
        """
        return IncrementalParser(
            cls,
            cls._binal_byte_order,
            bit_order=cls._binal_bit_order,
            limits=cls._binal_limits,
            context=merge_context(context, kwargs),
        )

    @classmethod
    def fixed_size(cls) -> int | None:
        # A recursive model has no fixed size, and asking for it while
        # its own schema is being compiled would re-enter compilation
        # (compile -> fixed_size -> specs -> compile). While the flag
        # is set the size is unknown, which is the correct answer for
        # a model that (transitively) contains itself.
        if getattr(cls, "_binal_compiling", False):
            return None
        return compute_fixed_size(cls._binal_specs(), bit_order=cls._binal_bit_order)

    def encoded_size(self) -> int:
        return len(self.encode())

    def layout(self) -> ModelLayout:
        """The runtime layout of this instance's encoding.

        Where each field actually lands: its path, byte and bit
        offsets, byte and bit sizes, and nested layouts for nested
        models and lists of models. Unlike ``schema()`` (static), this
        reflects the instance's actual dynamic sizes.
        """
        from .layout import layout_of

        return layout_of(self)

    @classmethod
    def schema(cls) -> Schema:
        specs = cls._binal_specs()
        layout = compute_field_layout(specs, bit_order=cls._binal_bit_order)
        fields: list[FieldInfo] = []
        for spec, (offset, size, bit_offset, bit_size) in zip(specs, layout):
            fields.append(
                FieldInfo(
                    name=spec.name,
                    type_name=_type_name(spec),
                    offset=offset,
                    size=size,
                    bit_offset=bit_offset,
                    bit_size=bit_size,
                    metadata=tuple(spec.metadata),
                )
            )
        return Schema(
            model_name=cls.__name__,
            byte_order=cls._binal_byte_order,
            bit_order=cls._binal_bit_order,
            fields=fields,
            fixed_size=cls.fixed_size(),
        )

    # -- File I/O ------------------------------------------------------------

    @classmethod
    def read_file(
        cls,
        path: str | Path,
        *,
        context: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> Self:
        return cls.decode(
            Path(path).read_bytes(), context=merge_context(context, kwargs)
        )

    def write_file(
        self,
        path: str | Path,
        *,
        context: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        Path(path).write_bytes(self.encode(context=merge_context(context, kwargs)))

    # -- Stream I/O ----------------------------------------------------------
    # Streams are read incrementally: one record at a time, pulling only
    # the bytes the record needs. read() leaves the stream positioned
    # exactly after the record, so consecutive records can be read from
    # the same stream.

    @classmethod
    def read(
        cls,
        stream: BinaryIO,
        *,
        context: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> Self:
        """Read one record from a stream.

        A zero-size record raises ``DecodeError`` ("No progress"):
        in a streaming context a record that consumes no bytes can
        never advance the stream, so the safe single-call API for
        a zero-size model is :meth:`decode_partial`, which returns
        ``consumed == 0`` legitimately.
        """
        reader = StreamReader(
            stream,
            bit_order=cls._binal_bit_order,
            limits=cls._binal_limits,
        )
        if reader.at_eof():
            raise DecodeError(
                "Unexpected end of input",
                path=cls.__name__,
                reason="Unexpected end of input",
            )
        try:
            instance = decode_into(
                cls,
                reader,
                cls._binal_byte_order,
                cls.__name__,
                context=merge_context(context, kwargs),
            )
        except RecursionError as exc:
            raise DecodeError(
                "Maximum nesting depth exceeded (recursion limit reached)",
                path=cls.__name__,
                reason="Maximum nesting depth exceeded",
            ) from exc
        # max_model_size is per record: the bytes this record
        # consumed. A greedy record drains the stream, so its size
        # is checked in StreamReader.read_to_end as it drains.
        check_input_size(reader.bytes_consumed(), cls._binal_limits, path=cls.__name__)
        ensure_progress(reader.bytes_consumed(), cls.__name__)
        return instance

    def write(
        self,
        stream: BinaryIO,
        *,
        context: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Write this instance to a stream, then flush it.

        A short write is retried until the whole record is out:
        the loop keeps writing the unwritten tail while
        ``stream.write`` reports a positive count. A stream whose
        ``write`` returns ``None`` is assumed to have taken the
        whole buffer (the ``io`` contract for such streams); a
        ``write`` that returns 0 without writing raises
        ``OSError`` instead of spinning. The record is encoded
        fully before any byte is written, so an encoding failure
        writes nothing.
        """
        payload = self.encode(context=merge_context(context, kwargs))
        view = memoryview(payload)
        while view:
            written = cast("int | None", stream.write(view))
            if written is None:
                break
            if written == 0:
                raise OSError("stream.write returned 0 without writing data")
            view = view[written:]
        flush = getattr(stream, "flush", None)
        if callable(flush):
            flush()

    @classmethod
    def iter_read(
        cls,
        stream: BinaryIO,
        *,
        context: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> Iterator[Self]:
        reader = StreamReader(
            stream,
            bit_order=cls._binal_bit_order,
            limits=cls._binal_limits,
        )
        merged = merge_context(context, kwargs)
        while not reader.at_eof():
            try:
                instance = decode_into(
                    cls, reader, cls._binal_byte_order, cls.__name__, context=merged
                )
            except RecursionError as exc:
                raise DecodeError(
                    "Maximum nesting depth exceeded (recursion limit reached)",
                    path=cls.__name__,
                    reason="Maximum nesting depth exceeded",
                ) from exc
            consumed = reader.bytes_consumed()
            check_input_size(consumed, cls._binal_limits, path=cls.__name__)
            ensure_progress(consumed, cls.__name__)
            reader.compact()
            yield instance

    @classmethod
    async def read_async(
        cls,
        reader: AsyncReader,
        *,
        context: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> Self:
        """Read one record from an async reader.

        If the read is cancelled (``asyncio.CancelledError``), the
        underlying ``AsyncRecordReader`` keeps its buffer and stays
        usable -- a later read resumes from the buffered bytes.
        """
        record_reader = AsyncRecordReader(
            reader,
            bit_order=cls._binal_bit_order,
            limits=cls._binal_limits,
        )
        instance = await record_reader.read_record(
            cls, cls._binal_byte_order, context=merge_context(context, kwargs)
        )
        if instance is None:
            raise DecodeError(
                "Unexpected end of input",
                path=cls.__name__,
                reason="Unexpected end of input",
            )
        return instance

    async def write_async(
        self,
        writer: AsyncWriter,
        *,
        context: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Write this instance to an async writer, then drain it.

        Cancellation is not atomic: if the ``await drain()`` is
        cancelled, the record may already be partly on the wire,
        and there is no way to take it back. The record is encoded
        fully before any byte is written, so an encoding failure
        writes nothing.
        """
        writer.write(self.encode(context=merge_context(context, kwargs)))
        drain = getattr(writer, "drain", None)
        if callable(drain):
            result: Any = drain()
            if result is not None:
                await result

    @classmethod
    async def iter_read_async(
        cls,
        reader: AsyncReader,
        *,
        context: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[Self]:
        record_reader = AsyncRecordReader(
            reader,
            bit_order=cls._binal_bit_order,
            limits=cls._binal_limits,
        )
        merged = merge_context(context, kwargs)
        while True:
            instance = await record_reader.read_record(
                cls, cls._binal_byte_order, context=merged
            )
            if instance is None:
                return
            yield instance


def _type_name(spec: FieldSpec) -> str:
    origin = spec.origin
    if origin is not None and hasattr(origin, "__name__"):
        return str(origin.__name__)
    return kind_name(spec.btype)


def _resolve_bit_storage(storage: Any) -> IntegerCodec:
    """Resolve a ``BitModel`` storage declaration to its integer codec.

    ``storage`` is an integer type (``UInt16``, ``UInt64``, or an
    ``Annotated`` int type carrying an ``IntegerCodec``); the codec's
    ``byte_order``, when given, is the storage byte order. The width
    must be a whole number of bytes -- a storage is written and read
    as whole bytes.
    """
    codec: IntegerCodec | None = None
    if isinstance(storage, IntegerCodec):
        codec = storage
    else:
        from ._internal.compiler import split_annotated

        _base, meta = split_annotated(storage)
        for m in meta:
            if isinstance(m, IntegerCodec):
                codec = m
                break
    if codec is None:
        raise SchemaError(
            f"BitModel storage must be an integer type (e.g. UInt16), got {storage!r}"
        )
    if codec.bits < 1 or codec.bits % 8 != 0:
        raise SchemaError(
            "BitModel storage width must be a whole number of bytes, "
            f"got {codec.bits} bits"
        )
    if codec.byte_order is not None and codec.byte_order not in ("big", "little"):
        raise SchemaError(
            f"BitModel storage byte_order must be 'big' or 'little', "
            f"got {codec.byte_order!r}"
        )
    return codec


class BitModel(BinaryModel):
    """Base class for bit-level models.

    Fields use ``Annotated[int, Bits(n)]`` or ``Annotated[bool, Bits(1)]``.

    ``storage`` declares the model's storage width: a bit model *is*
    its storage, so the sum of its fields' bit widths must equal the
    storage width -- ``storage=UInt16`` with 20 bits of fields is a
    ``SchemaError`` at class definition. A model without ``storage``
    keeps the open-ended packing: its fields pack contiguously and
    the encoding is padded to a whole number of bytes. Trailing
    padding bits are never implicit: if the fields sum to fewer bits
    than the storage, name the padding explicitly -- e.g. a
    ``Const(0)`` bit field, which writes zero on encode and verifies
    zero on decode.

    Multi-byte storage layout: the fields pack into one integer of
    the storage width (the first field most significant for
    ``bit_order="msb"``, least significant for ``"lsb"``) and that
    integer is serialized with the storage byte order. For a
    little-endian ``UInt16`` storage the two bytes are swapped
    relative to the msb-first packing, and the bits within each
    resulting byte stay msb-first. A storage model is byte-aligned
    wherever it appears: nested in a parent it starts at the next
    byte boundary and ends at one.
    """

    def __init_subclass__(
        cls,
        *,
        storage: Any = None,
        byte_order: str = "big",
        bit_order: str = "msb",
        limits: Limits | None = None,
        **kwargs: Any,
    ) -> None:
        if storage is not None:
            codec = _resolve_bit_storage(storage)
            cls._binal_bit_storage_bits = codec.bits
            cls._binal_bit_storage_order = codec.byte_order
        super().__init_subclass__(
            byte_order=byte_order, bit_order=bit_order, limits=limits, **kwargs
        )


__all__ = ["AsyncReader", "AsyncWriter", "BinaryModel", "BitModel"]
