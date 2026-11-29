"""Binary models: the public modeling interface."""

from __future__ import annotations

import copy
from collections.abc import AsyncIterator, Buffer, Iterable, Iterator, Mapping
from dataclasses import field as dataclass_field
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    BinaryIO,
    ClassVar,
    Protocol,
    Self,
    dataclass_transform,
)

from ._internal.btype import IntType, kind_name, unwrap
from ._internal.buffer import Reader, Writer
from ._internal.compiler import compile_fields, resolve_type_hints, split_annotated
from ._internal.context import check_context
from ._internal.expr import EvalScope
from ._internal.layout import build_layout
from ._internal.limits_check import check_input_size, check_output_size
from ._internal.runtime import (
    decode_bytes,
    decode_into,
    decode_many_bytes,
    encode_bytes,
    encode_into,
    encode_many_bytes,
)
from ._internal.sizes import compute_field_layout, compute_fixed_size, derived_length
from ._internal.spec import (
    PARAM_TYPES,
    Compiling,
    DerivedField,
    FieldSpec,
    ModelConfig,
    config_of,
    is_compiling,
    specs_of,
)
from ._internal.stream import (
    AsyncRecordReader,
    IncrementalParser,
    StreamReader,
    ensure_progress,
)
from ._internal.validate import validate_model
from .errors import DecodeError, EncodeError, SchemaError, ValidationError
from .layout import ModelLayout
from .limits import Limits
from .schema import FieldInfo, Schema
from .types import BitOrderName, ByteOrderName, Integer

if TYPE_CHECKING:
    from .format import Document

type Context = Mapping[str, object] | None


class AsyncReader(Protocol):
    """An async byte source, such as ``asyncio.StreamReader``."""

    async def read(self, n: int = -1, /) -> bytes: ...


class AsyncWriter(Protocol):
    """An async byte sink, such as ``asyncio.StreamWriter``."""

    def write(self, data: bytes, /) -> object: ...

    async def drain(self) -> None: ...


class WritableStream(Protocol):
    """A binary sink: ``write`` returns the bytes written, or ``None``
    when a non-blocking stream could not take any."""

    def write(self, data: Buffer, /) -> int | None: ...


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

    The constructor takes every non-derived field, in declaration order
    (base-class fields first), positionally or by keyword; a field with
    a class-level default is optional. Derived fields (``Const``,
    ``LengthOf``, ``CountOf``, ``Checksum``, ``Offset``, ``Padding``)
    are declared ``= field(init=False)`` and are read-only.

    Class arguments ``byte_order``, ``bit_order``, ``limits``, and
    ``params`` are inherited by subclasses unless overridden. ``params``
    declares typed parameters (``params={"remaining": int}``): values a
    model containing this one passes with ``Args``, which its fields
    read by name. Models compare by value and are not hashable, since
    they are mutable.
    """

    __binal_config__: ClassVar[ModelConfig] = ModelConfig()
    __binal_specs__: ClassVar[tuple[FieldSpec, ...] | Compiling | None] = None

    def __init_subclass__(
        cls,
        *,
        byte_order: ByteOrderName | None = None,
        bit_order: BitOrderName | None = None,
        limits: Limits | None = None,
        params: Mapping[str, type] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init_subclass__(**kwargs)
        if byte_order not in (None, "big", "little"):
            raise SchemaError(
                f"byte_order must be 'big' or 'little', got {byte_order!r}"
            )
        if bit_order not in (None, "msb", "lsb"):
            raise SchemaError(f"bit_order must be 'msb' or 'lsb', got {bit_order!r}")
        inherited = config_of(cls)
        cls.__binal_config__ = ModelConfig(
            byte_order=byte_order or inherited.byte_order,
            bit_order=bit_order or inherited.bit_order,
            limits=limits or inherited.limits,
            storage_bits=inherited.storage_bits,
            storage_order=inherited.storage_order,
            params=inherited.params if params is None else _check_params(params),
        )
        cls.__binal_specs__ = None
        # Compile eagerly so schema mistakes fail at class definition.
        # A forward reference (to a class defined later, or to the
        # class itself) defers compilation to first use.
        try:
            hints = resolve_type_hints(cls)
        except NameError:
            return
        _install_derived(cls, compile_fields(cls, hints=hints))

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        cls = type(self)
        init_specs = _init_specs(cls)
        if len(args) > len(init_specs):
            raise TypeError(
                f"{cls.__name__}() takes {len(init_specs)} positional "
                f"arguments but {len(args)} were given"
            )
        for spec, value in zip(init_specs, args):
            if spec.name in kwargs:
                raise TypeError(
                    f"{cls.__name__}() got multiple values for argument {spec.name!r}"
                )
            kwargs[spec.name] = value
        for spec in init_specs:
            if spec.name in kwargs:
                value = kwargs.pop(spec.name)
            elif spec.has_default:
                value = copy.deepcopy(spec.default)
            else:
                raise TypeError(
                    f"{cls.__name__}() missing required argument {spec.name!r}"
                )
            object.__setattr__(self, spec.name, value)
        if kwargs:
            unknown = ", ".join(sorted(kwargs))
            raise TypeError(f"{cls.__name__}() got unexpected arguments: {unknown}")
        validate_model(self, path=cls.__name__, phase="construct")

    def __eq__(self, other: object) -> bool:
        if type(other) is not type(self):
            return NotImplemented
        return all(
            getattr(self, spec.name) == getattr(other, spec.name)
            for spec in _init_specs(type(self))
        )

    def __repr__(self) -> str:
        parts = (
            f"{spec.name}={getattr(self, spec.name)!r}"
            for spec in _init_specs(type(self))
        )
        return f"{type(self).__name__}({', '.join(parts)})"

    def __binal_derived__(self, name: str) -> Any:
        cls = type(self)
        specs = specs_of(cls)
        spec = next(s for s in specs if s.name == name)
        if spec.piece_of is not None:
            # A piece is what encoding writes: encode, and read it back.
            context = {s.name: getattr(self, s.name) for s in specs if s.is_context}
            decoded = cls.decode(self.encode(), context=context)
            return decoded.__dict__.get(name)
        if spec.when is not None:
            scope = EvalScope(
                {s.name: getattr(self, s.name) for s in specs if s.is_init_field}
            )
            if not spec.when.matches(scope, phase="encode"):
                return None
        if spec.const is not None:
            return spec.const.value
        if spec.padding is not None:
            return bytes(spec.padding.length)
        if spec.length_of is not None:
            target = next(s for s in specs if s.name == spec.length_of.field)
            return derived_length(getattr(self, target.name), target.btype)
        if spec.count_of is not None:
            items = getattr(self, spec.count_of.field)
            return len(items) if items is not None else 0
        # Checksum and Offset: the value encoding would write.
        offsets: dict[str, tuple[int, int]] = {}
        writer = self._encode_to_writer(offsets)
        start, end = offsets[name]
        btype = unwrap(spec.btype)
        assert isinstance(btype, IntType)
        # The model's order, as the last ByteOrderMark before the field
        # changed it, unless the field overrides it.
        order = config_of(cls).byte_order
        for earlier in specs[: specs.index(spec)]:
            if earlier.byte_order_mark is not None:
                order = earlier.byte_order_mark.orders[getattr(self, earlier.name)]
        order = btype.byte_order or order
        return int.from_bytes(writer.data[start:end], order, signed=btype.signed)

    # -- Encoding / decoding -------------------------------------------------

    def _encode_to_writer(
        self, offsets: dict[str, tuple[int, int]] | None = None
    ) -> Writer:
        cls = type(self)
        config = config_of(cls)
        writer = Writer(bit_order=config.bit_order, limits=config.limits)
        try:
            encode_into(
                self,
                writer,
                config.byte_order,
                cls.__name__,
                offsets,
            )
        except RecursionError as exc:
            raise EncodeError(
                "Maximum nesting depth exceeded (recursion limit reached)",
                path=cls.__name__,
            ) from exc
        writer.flush_bits()
        check_output_size(len(writer.data), config.limits, path=cls.__name__)
        return writer

    def encode(self) -> bytes:
        """Encode this instance.

        Every value comes from the instance itself, context fields
        included, so encoding takes no context.
        """
        cls = type(self)
        try:
            data, _ = encode_bytes(self)
        except RecursionError as exc:
            raise EncodeError(
                "Maximum nesting depth exceeded (recursion limit reached)",
                path=cls.__name__,
            ) from exc
        check_output_size(len(data), config_of(cls).limits, path=cls.__name__)
        return data

    @classmethod
    def _decode_reader(cls, reader: Reader, context: dict[str, object]) -> Self:
        """Decode one record; ``context`` has passed :func:`check_context`."""
        try:
            return decode_into(
                cls, reader, config_of(cls).byte_order, cls.__name__, context=context
            )
        except RecursionError as exc:
            raise DecodeError(
                "Maximum nesting depth exceeded (recursion limit reached)",
                path=cls.__name__,
                reason="Maximum nesting depth exceeded",
            ) from exc

    @classmethod
    def decode(cls, data: Buffer, *, context: Context = None) -> Self:
        """Decode one record that spans all of ``data``.

        ``context`` supplies the values of context fields (declared with
        ``Context()`` anywhere in the model tree) by name; an unknown
        name or a wrongly typed value is a ``ValidationError``.

        Trailing bytes are an error; use :meth:`decode_partial` to
        decode a record followed by other data.
        """
        if not isinstance(data, bytes):
            data = memoryview(data).cast("B")
        size = len(data)
        check_input_size(size, config_of(cls).limits, path=cls.__name__)
        try:
            instance, consumed = decode_bytes(
                cls, data, context=check_context(cls, context)
            )
        except RecursionError as exc:
            raise DecodeError(
                "Maximum nesting depth exceeded (recursion limit reached)",
                path=cls.__name__,
                reason="Maximum nesting depth exceeded",
            ) from exc
        if consumed < size:
            raise DecodeError(
                "Unexpected trailing data",
                path=cls.__name__,
                offset=consumed,
                expected=0,
                available=size - consumed,
                reason="Unexpected trailing data",
            )
        return instance

    @classmethod
    def decode_many(cls, data: Buffer, *, context: Context = None) -> list[Self]:
        """Decode records stored back to back that together span all of
        ``data``, in one call.

        Each record is decoded and validated as :meth:`decode` does one,
        with the same ``context``. A failure's path names the record
        (``Point[3].x``), and its offset counts from the start of
        ``data``.
        """
        if not isinstance(data, bytes):
            data = memoryview(data).cast("B")
        check_input_size(len(data), config_of(cls).limits, path=cls.__name__)
        try:
            return decode_many_bytes(cls, data, context=check_context(cls, context))
        except RecursionError as exc:
            raise DecodeError(
                "Maximum nesting depth exceeded (recursion limit reached)",
                path=cls.__name__,
                reason="Maximum nesting depth exceeded",
            ) from exc

    @classmethod
    def encode_many(cls, records: Iterable[Self]) -> bytes:
        """Encode ``records`` one after another, in one call.

        Each record is validated and encoded as :meth:`encode` does one;
        a failure's path names the record (``Point[3].x``).
        """
        try:
            data, ends = encode_many_bytes(cls, records)
        except RecursionError as exc:
            raise EncodeError(
                "Maximum nesting depth exceeded (recursion limit reached)",
                path=cls.__name__,
            ) from exc
        limits = config_of(cls).limits
        for i, (start, end) in enumerate(zip([0, *ends], ends, strict=False)):
            check_output_size(end - start, limits, path=f"{cls.__name__}[{i}]")
        return data

    @classmethod
    def open(cls, data: Buffer, *, context: Context = None) -> Document:
        """Open ``data`` as a :class:`~binal.Document` of this model.

        Unlike :meth:`decode`, references (``Ref`` fields) stay
        :class:`~binal.Reference` handles: objects are read when first
        asked for (``doc[ref]``), shared objects stay shared, cycles are
        kept, and ``doc.encode()`` re-encodes losslessly over ``data``.
        The document's values are instances of the model classes, built
        without validation; encoding checks them.
        """
        from ._internal.runtime import runtime

        rt = runtime(cls)
        if rt.lowered.wrapped:
            raise SchemaError(
                f"{cls.__name__} has a storage word; open the model that contains it"
            )
        config = config_of(cls)
        return rt.format.open(
            rt.root,
            memoryview(data).cast("B"),
            *rt.args(check_context(cls, context)),
            limits=config.limits,
        )

    @classmethod
    def decode_partial(
        cls, data: Buffer, offset: int = 0, *, context: Context = None
    ) -> tuple[Self, int]:
        """Decode one record starting at ``offset``.

        Returns the instance and the number of bytes it consumed; bytes
        after the record are left to the caller. Error offsets are
        relative to the start of ``data``.
        """
        view = memoryview(data).cast("B")
        if not 0 <= offset <= len(view):
            raise DecodeError(
                f"Offset {offset} out of range for input of {len(view)} bytes",
                path=cls.__name__,
                offset=offset,
                expected=f"between 0 and {len(view)}",
                received=offset,
                reason="Offset out of range",
            )
        config = config_of(cls)
        reader = Reader(view[offset:], bit_order=config.bit_order, limits=config.limits)
        try:
            instance = cls._decode_reader(reader, check_context(cls, context))
        except (DecodeError, ValidationError) as exc:
            if exc.offset is not None:
                exc.offset += offset
            raise
        consumed = reader.bytes_consumed()
        check_input_size(consumed, config.limits, path=cls.__name__)
        return instance, consumed

    @classmethod
    def incremental_parser(cls, *, context: Context = None) -> IncrementalParser[Self]:
        """A parser that decodes records from chunks fed over time.

        Every record it produces is decoded with ``context``.
        """
        config = config_of(cls)
        return IncrementalParser(
            cls,
            config.byte_order,
            bit_order=config.bit_order,
            limits=config.limits,
            context=check_context(cls, context),
        )

    # -- Introspection -------------------------------------------------------

    @classmethod
    def fixed_size(cls) -> int | None:
        """The encoded size in bytes if every instance has the same size."""
        if is_compiling(cls):
            # A model that contains itself has no fixed size.
            return None
        return compute_fixed_size(specs_of(cls), bit_order=config_of(cls).bit_order)

    def encoded_size(self) -> int:
        """The size of :meth:`encode`'s output for this instance."""
        return len(self._encode_to_writer().data)

    def layout(self) -> ModelLayout:
        """Where each field of this instance lands when encoded.

        Unlike :meth:`schema` (static), this reflects the instance's
        actual dynamic sizes, including nested models and lists of
        models. A ``Ref`` field is its stored address; the objects
        references point to are allocated after the record and are not
        fields, so they are not listed.
        """
        return build_layout(self)

    @classmethod
    def schema(cls) -> Schema:
        """The static description of the model's fields."""
        specs = specs_of(cls)
        config = config_of(cls)
        layout = compute_field_layout(specs, bit_order=config.bit_order)
        return Schema(
            model_name=cls.__name__,
            byte_order=config.byte_order,
            bit_order=config.bit_order,
            fields=tuple(
                FieldInfo(
                    name=spec.name,
                    type_name=_type_name(spec),
                    offset=offset,
                    size=size,
                    bit_offset=bit_offset,
                    bit_size=bit_size,
                    metadata=spec.metadata,
                )
                for spec, (offset, size, bit_offset, bit_size) in zip(specs, layout)
            ),
            fixed_size=cls.fixed_size(),
        )

    # -- Files ---------------------------------------------------------------

    @classmethod
    def read_file(cls, path: str | Path, *, context: Context = None) -> Self:
        """Decode the whole file at ``path`` as one record."""
        return cls.decode(Path(path).read_bytes(), context=context)

    def write_file(self, path: str | Path) -> None:
        """Encode this instance and write it to ``path``, replacing the file.

        The record is encoded before the file is opened, so an encoding
        error leaves an existing file untouched.
        """
        Path(path).write_bytes(self.encode())

    # -- Streams -------------------------------------------------------------

    @classmethod
    def read(cls, stream: BinaryIO, *, context: Context = None) -> Self:
        """Read one record from a stream.

        Only the record's bytes are read, so the stream is left
        positioned right after it. End of stream before the record is
        a ``DecodeError``; so is a zero-size record, which could never
        advance a stream.
        """
        config = config_of(cls)
        reader = StreamReader(stream, bit_order=config.bit_order, limits=config.limits)
        if reader.at_eof():
            raise DecodeError(
                "Unexpected end of input",
                path=cls.__name__,
                reason="Unexpected end of input",
                is_incomplete=True,
            )
        instance = cls._decode_reader(reader, check_context(cls, context))
        check_input_size(reader.bytes_consumed(), config.limits, path=cls.__name__)
        ensure_progress(reader.bytes_consumed(), cls.__name__)
        return instance

    def write(self, stream: WritableStream) -> None:
        """Encode this instance and write all of it to ``stream``.

        The record is encoded before any byte is written. Short writes
        are continued until every byte is written. A non-blocking
        stream that cannot take more data raises ``BlockingIOError``
        whose ``characters_written`` counts the bytes already written.
        The stream is not flushed.
        """
        view = memoryview(self.encode())
        written = 0
        while written < len(view):
            count = stream.write(view[written:])
            if count is None:
                raise BlockingIOError(0, "stream would block", written)
            if count <= 0:
                raise OSError("stream.write made no progress")
            written += count

    @classmethod
    def iter_read(cls, stream: BinaryIO, *, context: Context = None) -> Iterator[Self]:
        """Read records from a stream until it ends cleanly between records."""
        config = config_of(cls)
        reader = StreamReader(stream, bit_order=config.bit_order, limits=config.limits)
        checked = check_context(cls, context)
        while not reader.at_eof():
            instance = cls._decode_reader(reader, checked)
            consumed = reader.bytes_consumed()
            check_input_size(consumed, config.limits, path=cls.__name__)
            ensure_progress(consumed, cls.__name__)
            reader.compact()
            yield instance

    @classmethod
    async def read_async(cls, reader: AsyncReader, *, context: Context = None) -> Self:
        """Read one record from an async reader.

        Only the record's bytes are requested from ``reader``, so the
        next record stays in the stream. Cancellation discards the
        partially read record: bytes already consumed from ``reader``
        are lost.
        """
        instance = await _record_reader(cls, reader, exact=True).read_record(
            cls, config_of(cls).byte_order, context=check_context(cls, context)
        )
        if instance is None:
            raise DecodeError(
                "Unexpected end of input",
                path=cls.__name__,
                reason="Unexpected end of input",
                is_incomplete=True,
            )
        return instance

    async def write_async(self, writer: AsyncWriter) -> None:
        """Encode this instance, write it, and wait for ``writer.drain()``.

        The record is encoded before any byte is written. If the drain
        is cancelled the record may be partly sent; there is no
        rollback.
        """
        writer.write(self.encode())
        await writer.drain()

    @classmethod
    async def iter_read_async(
        cls, reader: AsyncReader, *, context: Context = None
    ) -> AsyncIterator[Self]:
        """Read records from an async reader until it ends between records.

        Reads ahead in chunks for throughput: the iterator owns
        ``reader`` until it is exhausted. Cancellation discards
        buffered bytes.
        """
        records = _record_reader(cls, reader, exact=False)
        checked = check_context(cls, context)
        byte_order = config_of(cls).byte_order
        while (
            instance := await records.read_record(cls, byte_order, context=checked)
        ) is not None:
            yield instance


def _check_params(params: Mapping[str, type]) -> tuple[tuple[str, type], ...]:
    for name, kind in params.items():
        if not name.isidentifier() or name.startswith("_"):
            raise SchemaError(f"parameter name {name!r} must be a public identifier")
        if kind not in PARAM_TYPES:
            raise SchemaError(
                f"parameter {name!r} must be int, bool, bytes, or str, got {kind!r}"
            )
    return tuple(params.items())


def _record_reader(
    cls: type[BinaryModel], reader: AsyncReader, *, exact: bool
) -> AsyncRecordReader:
    config = config_of(cls)
    return AsyncRecordReader(
        reader, bit_order=config.bit_order, limits=config.limits, exact=exact
    )


def _init_specs(cls: type[BinaryModel]) -> tuple[FieldSpec, ...]:
    return tuple(spec for spec in specs_of(cls) if spec.is_init_field)


def _install_derived(cls: type[BinaryModel], specs: tuple[FieldSpec, ...]) -> None:
    """Replace each derived field's ``field(init=False)`` with its descriptor."""
    for spec in specs:
        if spec.is_derived:
            setattr(cls, spec.name, DerivedField(spec.name))


def _type_name(spec: FieldSpec) -> str:
    origin = spec.origin
    if isinstance(origin, type):
        return origin.__name__
    return kind_name(spec.btype)


def _resolve_bit_storage(storage: object) -> Integer:
    """Resolve a ``BitModel`` storage declaration to its integer type.

    ``storage`` is an integer type such as ``UInt16`` (or an ``Integer``
    marker). Its width must be a whole number of bytes; its byte order,
    when given, is the storage byte order.
    """
    if isinstance(storage, Integer):
        integer = storage
    else:
        _base, meta = split_annotated(storage)
        found = [m for m in meta if isinstance(m, Integer)]
        if not found:
            raise SchemaError(
                f"BitModel storage must be an integer type (e.g. UInt16), got {storage!r}"
            )
        integer = found[0]
    if integer.bits % 8 != 0:
        raise SchemaError(
            "BitModel storage width must be a whole number of bytes, "
            f"got {integer.bits} bits"
        )
    return integer


class BitModel(BinaryModel):
    """Base class for bit-level models.

    Fields use ``Annotated[int, Bits(n)]`` or ``Annotated[bool, Bits(1)]``.

    ``storage`` declares the model's storage integer: the fields must
    add up to exactly its width (name unused bits explicitly, e.g. with
    a ``Const(0)`` bit field). The fields pack into one integer -- the
    first field most significant for ``bit_order="msb"``, least
    significant for ``"lsb"`` -- which is written with the storage byte
    order. Without ``storage``, fields pack contiguously and the
    encoding is padded to whole bytes. A storage model is byte-aligned
    wherever it appears.
    """

    def __init_subclass__(
        cls,
        *,
        storage: object = None,
        byte_order: ByteOrderName | None = None,
        bit_order: BitOrderName | None = None,
        limits: Limits | None = None,
        **kwargs: Any,
    ) -> None:
        if storage is not None:
            integer = _resolve_bit_storage(storage)
            inherited = config_of(cls)
            cls.__binal_config__ = ModelConfig(
                byte_order=inherited.byte_order,
                bit_order=inherited.bit_order,
                limits=inherited.limits,
                storage_bits=integer.bits,
                storage_order=integer.byte_order,
                params=inherited.params,
            )
        super().__init_subclass__(
            byte_order=byte_order, bit_order=bit_order, limits=limits, **kwargs
        )


__all__ = ["AsyncReader", "AsyncWriter", "BinaryModel", "BitModel", "WritableStream"]
