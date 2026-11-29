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

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .. import _native
from ..errors import BinalError, DecodeError
from .lower import Lowered, Opaque, lower
from .spec import config_of, specs_of
from .validate import validate_model

if TYPE_CHECKING:
    from ..model import BinaryModel
    from .buffer import Reader, Writer


@dataclass
class Runtime:
    """A model class compiled for the native runtime."""

    lowered: Lowered
    format: Any
    specs: tuple[Any, ...]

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
    lowered = lower(cls)
    fmt = _native.Format.from_json(
        lowered.to_json(), classes=lowered.classes, host=lowered.host
    )
    built = Runtime(lowered, fmt, specs)
    type.__setattr__(cls, "__binal_runtime__", built)
    return built


def _prefix_path(exc: BinalError, name: str, offset: int = 0) -> BinalError:
    """The error with the model's name before its path, and its offset
    made relative to the whole input."""
    path = getattr(exc, "path", None)
    if path is not None and not path.startswith(name):
        exc.path = f"{name}.{path}" if path else name
    at = getattr(exc, "offset", None)
    if offset and at is not None:
        exc.offset = at + offset
    return exc


def _window(reader: Reader, start: int, n: int) -> tuple[Any, bool]:
    """Up to ``n`` bytes of ``reader`` from ``start``, and whether more
    could follow them."""
    file = getattr(reader, "_file", None)
    if file is not None:
        size: int = reader._file_size
        n = max(0, min(n, size - start))
        return os.pread(file.fileno(), n, start), start + n < size
    fill = getattr(reader, "_fill", None)
    if type(reader).__name__ == "StreamReader" and fill is not None:
        before = len(reader._data)
        try:
            fill(start - reader.pos + n)
        except DecodeError:
            pass
        data = reader._data
        grew = len(data) > before
        # A copy: the stream's buffer is compacted later, which a
        # lingering view of it would prevent.
        return bytes(data[start : start + n]), grew or len(data) - start >= n
    data = reader._data
    if isinstance(data, bytes):
        return data[start:] if start else data, False
    return bytes(data[start:]), False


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
    config = config_of(cls)
    reader.align_byte()
    start = reader.pos
    args = rt.args(context)
    from .stream import has_greedy_bytes

    # A record that reads to the end of its input needs all of it.
    # Fetch exactly what the record needs: a stream must not be read past
    # it. A record that reads to the end of its input needs all of it.
    want = (
        config.limits.max_buffered_input
        if has_greedy_bytes(cls)
        else (rt.format.fixed_size(rt.root) or 1)
    )
    while True:
        data, more = _window(reader, start, want)
        try:
            value, consumed, spans = rt.format.decode_prefix_spans(
                rt.root, data, *args, limits=config.limits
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
    instance = value["value"] if rt.lowered.wrapped else value
    reader.pos = start + consumed
    # Validation errors report where the field was read.
    offsets = (
        {}
        if rt.lowered.wrapped
        else {
            name: (start + s // 8, start + (e + 7) // 8)
            for name, (s, e) in spans.items()
        }
    )
    validate_model(
        instance,
        path=path or cls.__name__,
        phase="decode",
        field_offsets=offsets,
        context=dict(context or {}),
    )
    return instance


def encode_bytes(
    instance: BinaryModel, *, layout: bool = False
) -> tuple[bytes, list[tuple[str, int, int]]]:
    """Encode ``instance``; with ``layout``, also where each field landed."""
    cls = type(instance)
    rt = runtime(cls)
    config = config_of(cls)
    validate_model(instance, path=cls.__name__, phase="encode", offset=0)
    value: Any = {"value": instance} if rt.lowered.wrapped else instance
    args = rt.args(
        {
            spec.name: getattr(instance, spec.name)
            for spec in specs_of(cls)
            if spec.is_context
        }
    )
    try:
        if layout:
            data, spans = rt.format.encode_with_layout(
                rt.root, value, *args, limits=config.limits
            )
            if rt.lowered.wrapped:
                spans = [
                    (p.removeprefix("value.").removeprefix("value"), s, e)
                    for p, s, e in spans
                ]
            return data, spans
        return rt.format.encode(rt.root, value, *args, limits=config.limits), []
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


__all__ = ["Runtime", "decode_into", "encode_bytes", "encode_into", "runtime"]
