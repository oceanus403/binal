"""Binary models: the public modeling interface."""

from __future__ import annotations

import copy
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any, BinaryIO, Self, TypeVar

from ._internal.buffer import Reader, Writer
from ._internal.compiler import FieldSpec, compile_fields, compute_fixed_size
from ._internal.decoder import decode_into
from ._internal.encoder import (
    check_constraints,
    derived_length,
    encode_into,
    int_range,
)
from .errors import DecodeError, ValidationError
from .schema import FieldInfo, Schema

T = TypeVar("T", bound="BinaryModel")


class BinaryModel:
    """Base class for binary models.

    Subclasses declare fields with type annotations::

        class Packet(BinaryModel, byte_order="big"):
            version: UInt8
            payload: Annotated[bytes, Prefixed(UInt16)]
    """

    _binal_byte_order: str = "big"
    _binal_bit_order: str = "msb"
    _binal_specs_cache: list[FieldSpec] | None = None

    def __init_subclass__(
        cls, byte_order: str = "big", bit_order: str = "msb", **kwargs: Any
    ) -> None:
        super().__init_subclass__(**kwargs)
        cls._binal_byte_order = byte_order
        cls._binal_bit_order = bit_order
        cls._binal_specs_cache = None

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
                if spec.kind == "union":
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
            if spec.magic is not None:
                object.__setattr__(self, spec.name, spec.magic.value)
            elif spec.padding is not None:
                object.__setattr__(self, spec.name, b"\x00" * spec.padding.length)
            elif spec.length_of is not None:
                target = values.get(spec.length_of.field)
                target_spec = specs_by_name.get(spec.length_of.field)
                object.__setattr__(self, spec.name, derived_length(target, target_spec))
            elif spec.count_of is not None:
                target = values.get(spec.count_of.field)
                object.__setattr__(
                    self, spec.name, len(target) if target is not None else 0
                )
            elif spec.checksum is not None:
                object.__setattr__(self, spec.name, 0)

        # Validate.
        for spec in init_specs:
            value = values.get(spec.name)
            if value is None:
                continue
            check_constraints(spec, value, f"{type(self).__name__}.{spec.name}")
            if spec.int_spec is not None and isinstance(value, int):
                lo, hi = int_range(spec)
                if not (lo <= value <= hi):
                    raise ValidationError(
                        "",
                        path=f"{type(self).__name__}.{spec.name}",
                        expected=f"integer between {lo} and {hi}",
                        received=value,
                    )

    def __eq__(self, other: object) -> bool:
        if type(other) is not type(self):
            return NotImplemented
        return self.__dict__ == other.__dict__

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
        writer = Writer(bit_order=self.__class__._binal_bit_order)
        encode_into(self, writer, self.__class__._binal_byte_order, type(self).__name__)
        return writer.bytes()

    @classmethod
    def decode(cls, data: bytes | bytearray | memoryview) -> Self:
        reader = Reader(bytes(data), bit_order=cls._binal_bit_order)
        instance = decode_into(cls, reader, cls._binal_byte_order, cls.__name__)
        # Reject trailing data.
        remaining = reader.remaining()
        if remaining:
            raise DecodeError(
                "Unexpected trailing data",
                path=cls.__name__,
                offset=reader.pos,
                expected=0,
                available=remaining,
                reason="Unexpected trailing data",
            )
        return instance  # type: ignore[return-value]

    @classmethod
    def fixed_size(cls) -> int | None:
        return compute_fixed_size(cls._binal_specs())

    def encoded_size(self) -> int:
        return len(self.encode())

    @classmethod
    def schema(cls) -> Schema:
        specs = cls._binal_specs()
        fields: list[FieldInfo] = []
        offset: int | None = 0
        for spec in specs:
            field_offset = offset
            if spec.fixed_size is None or spec.when is not None:
                field_offset = None
                offset = None
            elif offset is not None:
                offset += spec.fixed_size
            fields.append(
                FieldInfo(
                    name=spec.name,
                    type_name=_type_name(spec),
                    offset=field_offset,
                    size=spec.fixed_size,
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

    @classmethod
    def read(cls, stream: BinaryIO) -> Self:
        data = stream.read()
        if not data:
            raise DecodeError(
                "Unexpected end of input",
                path=cls.__name__,
                reason="Unexpected end of input",
            )
        return cls.decode(data)

    def write(self, stream: BinaryIO) -> None:
        stream.write(self.encode())
        flush = getattr(stream, "flush", None)
        if callable(flush):
            flush()

    @classmethod
    def iter_read(cls, stream: BinaryIO) -> Iterator[Self]:
        data = stream.read()
        if not data:
            return
        pos = 0
        while pos < len(data):
            reader = Reader(data[pos:], bit_order=cls._binal_bit_order)
            instance = decode_into(cls, reader, cls._binal_byte_order, cls.__name__)
            consumed = reader.bytes_consumed()
            if consumed <= 0:
                raise DecodeError("No progress reading stream", path=cls.__name__)
            yield instance  # type: ignore[misc]
            pos += consumed

    @classmethod
    async def read_async(cls, reader: Any) -> Self:
        # Collect until EOF; works for asyncio StreamReader and async
        # readers whose read() returns b"" at EOF.
        chunks: list[bytes] = []
        while True:
            chunk = await reader.read(4096)
            if not chunk:
                break
            chunks.append(bytes(chunk))
        data = b"".join(chunks)
        if not data:
            raise DecodeError(
                "Unexpected end of input",
                path=cls.__name__,
                reason="Unexpected end of input",
            )
        return cls.decode(data)

    async def write_async(self, writer: Any) -> None:
        writer.write(self.encode())
        drain = getattr(writer, "drain", None)
        if callable(drain):
            result = drain()
            if result is not None:
                await result  # type: ignore[misc]

    @classmethod
    async def iter_read_async(cls, reader: Any) -> AsyncIterator[Self]:
        chunks: list[bytes] = []
        while True:
            chunk = await reader.read(4096)
            if not chunk:
                break
            chunks.append(bytes(chunk))
        data = b"".join(chunks)
        pos = 0
        while pos < len(data):
            sub_reader = Reader(data[pos:], bit_order=cls._binal_bit_order)
            instance = decode_into(cls, sub_reader, cls._binal_byte_order, cls.__name__)
            consumed = sub_reader.bytes_consumed()
            if consumed <= 0:
                break
            yield instance  # type: ignore[misc]
            pos += consumed


def _type_name(spec: FieldSpec) -> str:
    origin = spec.origin
    if origin is not None and hasattr(origin, "__name__"):
        return str(origin.__name__)
    if spec.kind:
        return spec.kind
    return str(spec.annotation)


class BitModel(BinaryModel):
    """Base class for bit-level models.

    Fields use ``Annotated[int, Bits(n)]`` or ``Annotated[bool, Bits(1)]``.
    """

    _binal_byte_order: str = "big"
    _binal_bit_order: str = "msb"

    def __init_subclass__(
        cls, byte_order: str = "big", bit_order: str = "msb", **kwargs: Any
    ) -> None:
        super().__init_subclass__(byte_order=byte_order, bit_order=bit_order, **kwargs)


__all__ = ["BinaryModel", "BitModel"]
