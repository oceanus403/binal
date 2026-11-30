"""Formats defined as schemas: ``.binal`` text or portable JSON.

A :class:`Format` is a compiled schema. It decodes and encodes any of
its types with plain Python values -- structs are ``dict``s, enum
values their variant names, arrays ``list``s -- and opens files as
:class:`Document`\\ s, which keep references and their identity::

    tiff = Format.load("formats/tiff.binal")
    doc = tiff.open("Tiff", data)
    ifd = doc.root["first"]            # a Reference
    doc[ifd]["count"]                  # the IFD, read when first asked for
    doc[ifd] = {...}                   # edit it
    doc.encode()                       # lossless: the rest is kept

A schema with host parts (see :mod:`binal.portable`) cannot run here:
only the model it was lowered from supplies them.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import _native
from ._native import Document, Reference
from .errors import BinalError, DecodeError, EncodeError, SchemaError

if TYPE_CHECKING:
    from .limits import Limits

__all__ = ["Document", "Format", "InspectedField", "Inspection", "Reference"]


@dataclass(frozen=True, slots=True)
class InspectedField:
    """Where one field was read.

    ``path`` is the field's path as in an error; a field of an object
    behind a reference starts with the object (``<Ifd at 8>.count``).
    ``space`` is the address space it is in, 0 for the input. ``value``
    is ``None`` for a struct, an array, and a reference, whose ``target``
    names the object it refers to.
    """

    path: str
    type: str
    space: int
    start_bit: int
    end_bit: int
    value: Any
    target: str | None


@dataclass(frozen=True, slots=True)
class Inspection:
    """What an input holds, as far as it decodes.

    ``fields`` are in the order of their positions, a field before the
    fields inside it. ``gaps`` are the bytes no field describes, as
    ``(space, start, end)``. ``layout`` is all of it as a table. If
    decoding stopped, ``error`` says why and ``explanation`` shows the
    field it stopped on, as declared, and the bytes of it.
    """

    fields: tuple[InspectedField, ...]
    gaps: tuple[tuple[int, int, int], ...]
    layout: str
    error: BinalError | None
    explanation: str | None

    def __str__(self) -> str:
        if self.explanation is None:
            return self.layout
        return f"{self.layout}\n{self.explanation}"


class Format:
    """A compiled schema: decode, encode, and open any of its types."""

    __slots__ = ("_native",)

    def __init__(self, source: str) -> None:
        """Compile ``.binal`` schema text."""
        self._native = _native.Format(source)
        self._refuse_host_parts()

    @classmethod
    def from_json(cls, text: str) -> Format:
        """Compile a schema in its JSON form."""
        fmt = cls.__new__(cls)
        fmt._native = _native.Format.from_json(text)
        fmt._refuse_host_parts()
        return fmt

    @classmethod
    def load(cls, path: str | Path) -> Format:
        """Compile the schema file at ``path``: JSON if it ends in
        ``.json``, ``.binal`` text otherwise."""
        path = Path(path)
        text = path.read_text(encoding="utf-8")
        return cls.from_json(text) if path.suffix == ".json" else cls(text)

    def _refuse_host_parts(self) -> None:
        parts = self._native.host_parts()
        if parts:
            listed = ", ".join(
                f"{ty}.{field}" if field else ty for ty, field, _kind, _n in parts
            )
            raise SchemaError(
                "the schema uses host functions or conversions, which only the "
                f"model it was lowered from can run: {listed}"
            )

    @property
    def types(self) -> tuple[str, ...]:
        """The names of the schema's types."""
        return tuple(self._native.types)

    def decode(
        self,
        type_name: str,
        data: bytes | bytearray | memoryview,
        *args: object,
        limits: Limits | None = None,
    ) -> Any:
        """Decode all of ``data`` as ``type_name``, every reference
        replaced by its object. ``args`` are the type's parameters."""
        return self._native.decode(type_name, data, *args, limits=limits)

    def decode_prefix(
        self,
        type_name: str,
        data: bytes | bytearray | memoryview,
        *args: object,
        limits: Limits | None = None,
    ) -> tuple[Any, int]:
        """Decode one ``type_name`` from the start of ``data``; returns
        it and how many bytes it extends over."""
        return self._native.decode_prefix(type_name, data, *args, limits=limits)

    def decode_many(
        self,
        type_name: str,
        data: bytes | bytearray | memoryview,
        *args: object,
        limits: Limits | None = None,
    ) -> list[Any]:
        """Decode ``type_name`` values stored back to back that together
        span all of ``data``, in one call. A failure's path starts with
        the record's index (``[3].x``), and its offset counts from the
        start of ``data``."""
        try:
            values, _, end = self._native.decode_many(
                type_name, data, *args, limits=limits
            )
        except BinalError as exc:
            raise _in_record(exc) from None
        if end < len(data):
            raise DecodeError(
                f"a {type_name} extends over no bytes, so the sequence never ends",
                path=f"[{len(values)}]",
                offset=end,
                reason="No progress",
            )
        return values

    def encode_many(
        self,
        type_name: str,
        values: Iterable[object],
        *args: object,
        limits: Limits | None = None,
    ) -> bytes:
        """Encode each of ``values`` as ``type_name``, one after another,
        in one call. A failure's path starts with the record's index."""
        try:
            data, _ = self._native.encode_many(type_name, values, *args, limits=limits)
        except BinalError as exc:
            raise _in_record(exc) from None
        return data

    def encode(
        self,
        type_name: str,
        value: object,
        *args: object,
        limits: Limits | None = None,
    ) -> bytes:
        """Encode ``value`` as ``type_name``. Computed fields may be left
        out; objects behind references are allocated."""
        return self._native.encode(type_name, value, *args, limits=limits)

    def open(
        self,
        type_name: str,
        data: bytes | bytearray | memoryview,
        *args: object,
        limits: Limits | None = None,
    ) -> Document:
        """Open ``data`` as a :class:`Document` of ``type_name``."""
        return self._native.open(type_name, data, *args, limits=limits)

    def inspect(
        self,
        type_name: str,
        data: bytes | bytearray | memoryview,
        *args: object,
        limits: Limits | None = None,
    ) -> Inspection:
        """Where every field and object of ``data`` was read and, if it
        does not decode, what it failed on. Data that does not decode is
        reported in the result, not raised."""
        fields, gaps, layout, error, explanation = self._native.inspect(
            type_name, data, *args, limits=limits
        )
        return Inspection(
            tuple(InspectedField(*f) for f in fields),
            tuple(gaps),
            layout,
            error,
            explanation,
        )

    def fixed_size(self, type_name: str) -> int | None:
        """The size in bytes of every ``type_name``, if they all have one."""
        return self._native.fixed_size(type_name)

    def to_source(self) -> str:
        """The schema in canonical ``.binal`` text."""
        return self._native.to_source()

    def to_json(self) -> str:
        """The schema in its JSON form."""
        return self._native.to_json()

    def __repr__(self) -> str:
        return f"Format(types={list(self.types)!r})"


def _in_record(exc: BinalError) -> BinalError:
    """The error with its path under the index of the record that failed."""
    record = getattr(exc, "record", None)
    if record is not None and isinstance(exc, DecodeError | EncodeError):
        exc.path = f"[{record}].{exc.path}" if exc.path else f"[{record}]"
    return exc
