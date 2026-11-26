"""Binary models: the public modeling interface."""

from __future__ import annotations

import copy
import typing
from collections.abc import AsyncIterator, Iterator
from dataclasses import field as dataclass_field
from pathlib import Path
from typing import Any, BinaryIO, Self, cast, dataclass_transform

from ._internal.btype import (
    BinaryType,
    BitType,
    BoolType,
    BytesType,
    CodecType,
    ConstrainedType,
    EnumType,
    FloatType,
    IntType,
    ListType,
    ModelType,
    StrType,
    UnionType,
    VarIntType,
    kind_name,
)
from ._internal.buffer import Reader, Writer
from ._internal.compiler import compile_fields
from ._internal.decoder import decode_into, run_model_validators
from ._internal.encoder import (
    check_bit_range,
    check_constraints,
    check_float_range,
    check_varint_range,
    derived_length,
    encode_into,
    int_range,
)
from ._internal.sizes import compute_field_layout, compute_fixed_size
from ._internal.spec import FieldSpec
from ._internal.stream import AsyncRecordReader, IncrementalParser, StreamReader
from .errors import DecodeError, EncodeError, SchemaError, ValidationError
from .layout import ModelLayout
from .limits import Limits
from .schema import FieldInfo, Schema


class AsyncReader(typing.Protocol):
    """An async byte source, e.g. ``asyncio.StreamReader``."""

    async def read(self, n: int = -1) -> bytes: ...


class AsyncWriter(typing.Protocol):
    """An async byte sink, e.g. ``asyncio.StreamWriter``."""

    def write(self, data: bytes) -> None: ...

    def drain(self) -> Any: ...


def _validate_value(spec: FieldSpec, value: Any, path: str) -> None:
    """Strictly validate one constructed value against its field spec.

    No implicit conversions: an int field takes an ``int`` (not a bool,
    float, or str), a bool field takes a ``bool``, and so on. Numeric
    ranges are checked for every numeric kind, including bit fields and
    varints.
    """
    _validate_btype_value(spec.btype, value, path)


def _validate_btype_value(btype: BinaryType, value: Any, path: str) -> None:
    """Strictly validate one constructed value against its binary type."""
    if isinstance(btype, ConstrainedType):
        _validate_btype_value(btype.inner, value, path)
        return
    match btype:
        case IntType() as t:
            if type(value) is not int:
                raise ValidationError(
                    "", path=path, expected="an integer", received=value
                )
            lo, hi = int_range(t)
            if not (lo <= value <= hi):
                raise ValidationError(
                    "",
                    path=path,
                    expected=f"integer between {lo} and {hi}",
                    received=value,
                )
        case VarIntType() as t:
            if type(value) is not int:
                raise ValidationError(
                    "", path=path, expected="an integer", received=value
                )
            check_varint_range(t, value, path)
        case FloatType() as t:
            if type(value) is bool or not isinstance(value, (int, float)):
                raise ValidationError("", path=path, expected="a float", received=value)
            check_float_range(t, value, path)
        case BoolType():
            if type(value) is not bool:
                raise ValidationError("", path=path, expected="a bool", received=value)
        case BitType() as t:
            if t.is_bool:
                if type(value) is not bool:
                    raise ValidationError(
                        "", path=path, expected="a bool", received=value
                    )
            else:
                if type(value) is not int:
                    raise ValidationError(
                        "", path=path, expected="an integer", received=value
                    )
                check_bit_range(t, value, path)
        case BytesType():
            if not isinstance(value, (bytes, bytearray)):
                raise ValidationError("", path=path, expected="bytes", received=value)
        case StrType():
            if type(value) is not str:
                raise ValidationError("", path=path, expected="a str", received=value)
        case ListType(element=element):
            if not isinstance(value, (list, tuple)):
                raise ValidationError("", path=path, expected="a list", received=value)
            for i, item in enumerate(cast(list[Any], value)):
                _validate_btype_value(element, item, f"{path}[{i}]")
        case ModelType(cls=cls):
            if not isinstance(value, cls):
                raise ValidationError(
                    "",
                    path=path,
                    expected=f"a {cls.__name__}",
                    received=value,
                )
        case EnumType() as t:
            if isinstance(value, t.enum_cls):
                return
            if type(value) is int:
                lo, hi = int_range(t.underlying)
                if not (lo <= value <= hi):
                    raise ValidationError(
                        "",
                        path=path,
                        expected=f"integer between {lo} and {hi}",
                        received=value,
                    )
                return
            raise ValidationError(
                "",
                path=path,
                expected=f"a {t.enum_cls.__name__} member or integer",
                received=value,
            )
        case CodecType():
            # The codec defines its own value domain; its encode()
            # validates.
            return
        case UnionType():
            # A union value is validated by the variant's own checks.
            return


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
            hints = typing.get_type_hints(cls, include_extras=True)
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

        # Validate. A field whose When condition is false is absent on
        # the wire; its value is stored but not validated.
        for spec in init_specs:
            value = values.get(spec.name)
            if value is None:
                continue
            if spec.when is not None and not spec.when.matches(values):
                continue
            path = f"{type(self).__name__}.{spec.name}"
            check_constraints(spec, value, path)
            _validate_value(spec, value, path)

        # Cross-field / model-level validation hook.
        run_model_validators(self, type(self).__name__)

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

    def __repr__(self) -> str:
        specs = self.__class__._binal_specs()
        parts: list[str] = []
        for spec in specs:
            if not spec.is_init_field:
                continue
            parts.append(f"{spec.name}={getattr(self, spec.name, None)!r}")
        return f"{type(self).__name__}({', '.join(parts)})"

    # -- Encoding / decoding -------------------------------------------------

    def encode(self) -> bytes:
        writer = Writer(
            bit_order=self.__class__._binal_bit_order,
            limits=self.__class__._binal_limits,
        )
        try:
            encode_into(
                self, writer, self.__class__._binal_byte_order, type(self).__name__
            )
        except RecursionError as exc:
            raise EncodeError(
                "Maximum nesting depth exceeded (recursion limit reached)",
                path=type(self).__name__,
            ) from exc
        return writer.bytes()

    @classmethod
    def decode(cls, data: bytes | bytearray | memoryview) -> Self:
        raw = bytes(data)
        if len(raw) > cls._binal_limits.max_model_size:
            raise DecodeError(
                f"Model size {len(raw)} exceeds limit "
                f"{cls._binal_limits.max_model_size}",
                path=cls.__name__,
                expected=f"at most {cls._binal_limits.max_model_size}",
                available=len(raw),
                reason="Model too large",
            )
        reader = Reader(raw, bit_order=cls._binal_bit_order, limits=cls._binal_limits)
        try:
            instance = decode_into(cls, reader, cls._binal_byte_order, cls.__name__)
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
        cls, data: bytes | bytearray | memoryview, offset: int = 0
    ) -> tuple[Self, int]:
        """Decode one record starting at ``offset``.

        Returns the instance and the number of bytes it consumed.
        Bytes after the record are left for the caller (unlike
        ``decode()``, which rejects trailing data). Error offsets are
        relative to the start of ``data``, not to ``offset``.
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
            instance = decode_into(cls, reader, cls._binal_byte_order, cls.__name__)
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
        return instance, reader.bytes_consumed()

    @classmethod
    def incremental_parser(cls) -> IncrementalParser[Self]:
        """A parser that decodes records from chunks fed over time."""
        return IncrementalParser(
            cls,
            cls._binal_byte_order,
            bit_order=cls._binal_bit_order,
            limits=cls._binal_limits,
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
        return compute_fixed_size(cls._binal_specs())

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
        layout = compute_field_layout(specs)
        fields: list[FieldInfo] = []
        for spec, (offset, size) in zip(specs, layout):
            fields.append(
                FieldInfo(
                    name=spec.name,
                    type_name=_type_name(spec),
                    offset=offset,
                    size=size,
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
    def read_file(cls, path: str | Path) -> Self:
        return cls.decode(Path(path).read_bytes())

    def write_file(self, path: str | Path) -> None:
        Path(path).write_bytes(self.encode())

    # -- Stream I/O ----------------------------------------------------------
    # Streams are read incrementally: one record at a time, pulling only
    # the bytes the record needs. read() leaves the stream positioned
    # exactly after the record, so consecutive records can be read from
    # the same stream.

    @classmethod
    def read(cls, stream: BinaryIO) -> Self:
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
            return decode_into(cls, reader, cls._binal_byte_order, cls.__name__)
        except RecursionError as exc:
            raise DecodeError(
                "Maximum nesting depth exceeded (recursion limit reached)",
                path=cls.__name__,
                reason="Maximum nesting depth exceeded",
            ) from exc

    def write(self, stream: BinaryIO) -> None:
        stream.write(self.encode())
        flush = getattr(stream, "flush", None)
        if callable(flush):
            flush()

    @classmethod
    def iter_read(cls, stream: BinaryIO) -> Iterator[Self]:
        reader = StreamReader(
            stream,
            bit_order=cls._binal_bit_order,
            limits=cls._binal_limits,
        )
        while not reader.at_eof():
            try:
                instance = decode_into(cls, reader, cls._binal_byte_order, cls.__name__)
            except RecursionError as exc:
                raise DecodeError(
                    "Maximum nesting depth exceeded (recursion limit reached)",
                    path=cls.__name__,
                    reason="Maximum nesting depth exceeded",
                ) from exc
            consumed = reader.bytes_consumed()
            if consumed <= 0:
                raise DecodeError("No progress reading stream", path=cls.__name__)
            reader.compact()
            yield instance

    @classmethod
    async def read_async(cls, reader: AsyncReader) -> Self:
        record_reader = AsyncRecordReader(
            reader,
            bit_order=cls._binal_bit_order,
            limits=cls._binal_limits,
        )
        instance = await record_reader.read_record(cls, cls._binal_byte_order)
        if instance is None:
            raise DecodeError(
                "Unexpected end of input",
                path=cls.__name__,
                reason="Unexpected end of input",
            )
        return instance

    async def write_async(self, writer: AsyncWriter) -> None:
        writer.write(self.encode())
        drain = getattr(writer, "drain", None)
        if callable(drain):
            result: Any = drain()
            if result is not None:
                await result

    @classmethod
    async def iter_read_async(cls, reader: AsyncReader) -> AsyncIterator[Self]:
        record_reader = AsyncRecordReader(
            reader,
            bit_order=cls._binal_bit_order,
            limits=cls._binal_limits,
        )
        while True:
            instance = await record_reader.read_record(cls, cls._binal_byte_order)
            if instance is None:
                return
            yield instance


def _type_name(spec: FieldSpec) -> str:
    origin = spec.origin
    if origin is not None and hasattr(origin, "__name__"):
        return str(origin.__name__)
    return kind_name(spec.btype)


class BitModel(BinaryModel):
    """Base class for bit-level models.

    Fields use ``Annotated[int, Bits(n)]`` or ``Annotated[bool, Bits(1)]``.
    """


__all__ = ["AsyncReader", "AsyncWriter", "BinaryModel", "BitModel"]
