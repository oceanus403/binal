"""The engine behind every model: the Rust runtime.

Each model class is lowered once (:mod:`.lower`) and compiled by the
native module; :func:`decode_into` and :func:`encode_into` run it. They
keep the contract the rest of the package relies on -- decode one
record at a reader's position and leave the reader after it; encode one
record into a writer -- so files, streams, random access, async readers,
and incremental parsing all run on the one engine.

A reader supplies bytes three ways: in memory, from a growing stream
buffer, or from a file. The decoder is given what is available; when
the input ends mid-record it reports how many bytes the failed read
needed, and exactly that many more are fetched, so a stream is never
read past the record.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .. import _native
from ..errors import BinalError, DecodeError, EncodeError, SchemaError, ValidationError
from ..limits import Limits
from .lower import Lowered, Opaque, lower
from .spec import FieldSpec, config_of, specs_of
from .validate import validate_model

if TYPE_CHECKING:
    from ..model import BinaryModel
    from .buffer import Reader, Writer


@dataclass
class Runtime:
    """A model class compiled for the native runtime."""

    lowered: Lowered
    format: _native.Format
    specs: tuple[FieldSpec, ...]
    limits: Limits
    # How many bytes a decode first asks its reader for: all that is
    # buffered for a record that reads to the end of its input, else
    # the record's fixed size, or one byte when it has none.
    first_window: int
    # The model's own context fields, whose values an encode supplies.
    context_fields: tuple[str, ...] = ()

    @property
    def root(self) -> str:
        return self.lowered.root

    def args(self, context: Mapping[str, object] | None) -> tuple[object, ...]:
        # Context values cross as opaque objects: only Python reads them.
        context = context or {}
        # A name the context leaves out is none; a name given as None is
        # an opaque None, so "supplied as None" stays distinguishable.
        return tuple(
            Opaque(context[n]) if n in context else None for n in self.lowered.context
        )


def runtime(cls: type[BinaryModel]) -> Runtime:
    """The compiled runtime of ``cls``, built on first use."""
    specs = specs_of(cls)
    cached: Runtime | None = cls.__dict__.get("__binal_runtime__")
    if cached is not None and cached.specs is specs:
        return cached
    params = config_of(cls).params
    if params:
        raise SchemaError(
            f"{cls.__name__} takes the parameters "
            f"{', '.join(p for p, _ in params)}; decode and encode it as a "
            "field of a model that passes them with Args"
        )
    lowered = lower(cls)
    fmt = _native.Format.from_json(
        lowered.to_json(), classes=lowered.classes, host=lowered.host
    )
    from .stream import has_greedy_bytes

    limits = config_of(cls).limits
    first_window = (
        limits.max_buffered_input
        if has_greedy_bytes(cls)
        else (fmt.fixed_size(lowered.root) or 1)
    )
    built = Runtime(
        lowered,
        fmt,
        specs,
        limits,
        first_window,
        tuple(spec.name for spec in specs if spec.is_context),
    )
    type.__setattr__(cls, "__binal_runtime__", built)
    return built


def _prefix_path(exc: BinalError, name: str, offset: int = 0) -> BinalError:
    """The error with the model's name before its path, and its offset
    made relative to the whole input."""
    if not isinstance(exc, DecodeError | EncodeError | ValidationError):
        return exc
    if not exc.path.startswith(name):
        exc.path = f"{name}.{exc.path}" if exc.path else name
    if offset and exc.offset is not None:
        exc.offset += offset
    return exc


def decode_into[ModelT: "BinaryModel"](
    cls: type[ModelT],
    reader: Reader,
    byte_order: str = "",
    path: str = "",
    *,
    context: Mapping[str, Any] | None = None,
    enclosing_scope: object = None,
) -> ModelT:
    """Decode one ``cls`` record at the reader's position and move past it.

    The record is validated (``validate_model``) as a decoded record.
    """
    rt = runtime(cls)
    reader.align_byte()
    start = reader.pos
    args = rt.args(context)
    # Fetch exactly what the record needs: a stream must not be read
    # past it.
    want = rt.first_window
    while True:
        data, more = reader.window(start, want)
        try:
            value, consumed = rt.format.decode_prefix(
                rt.root, data, *args, limits=rt.limits
            )
            break
        except DecodeError as exc:
            if exc.is_incomplete and more and exc.offset is not None and exc.claimed:
                # The failing read started at `offset` and needed `claimed`.
                want = max(want + 1, exc.offset + exc.claimed)
                continue
            _prefix_path(exc, path or cls.__name__, start)
            raise
        except BinalError as exc:
            _prefix_path(exc, path or cls.__name__, start)
            raise
    reader.pos = start + consumed
    return _validated(rt, cls, value, data, args, start, path, context)


def decode_bytes[ModelT: "BinaryModel"](
    cls: type[ModelT],
    data: bytes | bytearray | memoryview,
    *,
    context: Mapping[str, Any] | None = None,
) -> tuple[ModelT, int]:
    """Decode one ``cls`` record from the start of an in-memory buffer;
    returns it and the number of bytes it extends over.

    The same decode as :func:`decode_into` without a reader: the whole
    input is already here, so it is decoded in place.
    """
    rt = runtime(cls)
    args = rt.args(context)
    try:
        value, consumed = rt.format.decode_prefix(
            rt.root, data, *args, limits=rt.limits
        )
    except BinalError as exc:
        _prefix_path(exc, cls.__name__)
        raise
    return _validated(rt, cls, value, data, args, 0, "", context), consumed


def decode_many_bytes[ModelT: "BinaryModel"](
    cls: type[ModelT],
    data: bytes | memoryview,
    *,
    context: Mapping[str, Any] | None = None,
) -> list[ModelT]:
    """Decode ``cls`` records stored back to back over all of ``data``, in
    one runtime call; each is validated as :func:`decode_bytes`
    validates one."""
    from .stream import ensure_progress

    rt = runtime(cls)
    args = rt.args(context)
    try:
        values, starts, end = rt.format.decode_many(
            rt.root, data, *args, limits=rt.limits
        )
    except BinalError as exc:
        raise _record_error(exc, cls.__name__) from None
    if end < len(data):
        ensure_progress(0, f"{cls.__name__}[{len(values)}]")
    view = memoryview(data)
    return [
        _validated(
            rt, cls, value, view[start:], args, start, f"{cls.__name__}[{i}]", context
        )
        for i, (value, start) in enumerate(zip(values, starts, strict=True))
    ]


def encode_many_bytes(
    cls: type[BinaryModel], records: Iterable[BinaryModel]
) -> tuple[bytes, list[int]]:
    """Encode ``cls`` records one after another, in one runtime call when
    they take no context; returns the bytes and where each record ends.
    Each record is validated as :func:`encode_bytes` validates one."""
    rt = runtime(cls)
    items = list(records)
    for i, record in enumerate(items):
        if type(record) is not cls:
            raise TypeError(
                f"{cls.__name__}.encode_many takes {cls.__name__} instances; "
                f"record {i} is {type(record).__name__}"
            )
        validate_model(record, path=f"{cls.__name__}[{i}]", phase="encode", offset=0)
    if rt.context_fields:
        # Each record supplies its own context: one call per record.
        parts: list[bytes] = []
        for i, record in enumerate(items):
            try:
                parts.append(encode_bytes(record)[0])
            except (DecodeError, EncodeError, ValidationError) as exc:
                name = cls.__name__
                exc.path = f"{name}[{i}]{exc.path.removeprefix(name)}"
                raise
        ends = [sum(len(p) for p in parts[: i + 1]) for i in range(len(parts))]
        return b"".join(parts), ends
    values = [{"value": r} for r in items] if rt.lowered.wrapped else items
    try:
        return rt.format.encode_many(rt.root, values, *rt.args({}), limits=rt.limits)
    except BinalError as exc:
        raise _record_error(exc, cls.__name__) from None


def _record_error(exc: BinalError, name: str) -> BinalError:
    """A runtime error from one record of a sequence, its path naming the
    record (``Point[3].x``). Its offset already counts from the start of
    the sequence."""
    record = getattr(exc, "record", None)
    return _prefix_path(exc, name if record is None else f"{name}[{record}]")


def _validated[ModelT: "BinaryModel"](
    rt: Runtime,
    cls: type[ModelT],
    value: Any,
    data: bytes | bytearray | memoryview,
    args: tuple[object, ...],
    start: int,
    path: str,
    context: Mapping[str, Any] | None,
) -> ModelT:
    """The decoded record, validated as decoded (``validate_model``)."""
    instance = value["value"] if rt.lowered.wrapped else value
    try:
        validate_model(
            instance,
            path=path or cls.__name__,
            phase="decode",
            field_offsets={},
            context=dict(context or {}),
        )
    except ValidationError:
        if rt.lowered.wrapped:
            raise
        # Report where the field was read: decode again, with spans
        # (only failures pay for them).
        _, _, spans = rt.format.decode_prefix_spans(
            rt.root, data, *args, limits=rt.limits
        )
        validate_model(
            instance,
            path=path or cls.__name__,
            phase="decode",
            field_offsets={
                name: (start + s // 8, start + (e + 7) // 8)
                for name, (s, e) in spans.items()
            },
            context=dict(context or {}),
        )
        raise
    return instance


def encode_bytes(
    instance: BinaryModel, *, layout: bool = False
) -> tuple[bytes, list[tuple[str, int, int]]]:
    """Encode ``instance``; with ``layout``, also where each field landed."""
    cls = type(instance)
    rt = runtime(cls)
    validate_model(instance, path=cls.__name__, phase="encode", offset=0)
    value: Any = {"value": instance} if rt.lowered.wrapped else instance
    args = rt.args({name: getattr(instance, name) for name in rt.context_fields})
    try:
        if layout:
            data, spans = rt.format.encode_with_layout(
                rt.root, value, *args, limits=rt.limits
            )
            if rt.lowered.wrapped:
                spans = [
                    (p.removeprefix("value.").removeprefix("value"), s, e)
                    for p, s, e in spans
                ]
            return data, spans
        return rt.format.encode(rt.root, value, *args, limits=rt.limits), []
    except BinalError as exc:
        _prefix_path(exc, cls.__name__)
        raise


def encode_into(
    instance: BinaryModel,
    writer: Writer,
    byte_order: str = "",
    path: str = "",
    offsets: dict[str, tuple[int, int]] | None = None,
    bit_offsets: dict[str, tuple[int, int]] | None = None,
    context: object = None,
) -> dict[str, tuple[int, int]]:
    """Encode ``instance`` at the writer's position.

    ``offsets`` and ``bit_offsets`` receive where each top-level field
    landed: byte and bit ranges, relative to the writer's start.
    """
    want_layout = offsets is not None or bit_offsets is not None
    data, spans = encode_bytes(instance, layout=want_layout)
    writer.flush_bits()
    base = len(writer.data)
    writer.write_bytes(data)
    out = offsets if offsets is not None else {}
    for field_path, start, end in spans:
        if "." in field_path or "[" in field_path:
            continue
        out[field_path] = (base + start // 8, base + (end + 7) // 8)
        if bit_offsets is not None:
            bit_offsets[field_path] = (base * 8 + start, base * 8 + end)
    return out


__all__ = [
    "Runtime",
    "decode_bytes",
    "decode_into",
    "encode_bytes",
    "encode_into",
    "runtime",
]
