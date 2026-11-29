"""Portable schemas: a model's format, for any language.

A ``BinaryModel`` runs on Binal's one engine as a *schema*: plain data
that describes the bytes. Most of a model is portable -- it means the
same in every language that reads the schema. Some parts only Python
can run; :func:`host_parts` lists them, each with a kind:

``"conversion"``
    How a value is presented in Python (a ``uuid.UUID``, a codec's
    object, a float format the schema lacks). The bytes are fully
    described by the conversion's storage type, so a portable schema
    can keep the storage type: the format is the same, values are the
    stored ones.
``"function"``
    A Python callable decides a length, a count, a condition, or a
    computed value -- what the bytes mean.
``"check"``
    A constraint or ``__binal_validate__`` hook no schema can state.
``"context"``
    A value supplied from Python when decoding.

:func:`export_schema` returns the portable schema of a model, and
raises :class:`NotPortableError`, listing every part, when a part it
cannot keep has no portable form::

    schema = binal.export_schema(Packet)
    schema.to_json()      # for other languages and tools
    schema.to_source()    # .binal text
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

from . import _native
from .errors import SchemaError

if TYPE_CHECKING:
    from .format import Format
    from .model import BinaryModel

__all__ = [
    "HostPart",
    "HostPartKind",
    "NotPortableError",
    "PortableSchema",
    "export_schema",
    "host_parts",
]


type HostPartKind = Literal["conversion", "function", "check", "context"]


@dataclass(frozen=True, slots=True)
class HostPart:
    """A part of a model only Python can run.

    ``kind`` says what porting it would lose:

    - ``"conversion"``: how a value is presented in Python (a
      ``uuid.UUID``, a codec's object). The bytes are its storage type's,
      so a portable schema can keep the storage type instead.
    - ``"function"``: a Python callable decides a length, a count, a
      condition, or a computed value: what the bytes mean.
    - ``"check"``: a constraint or ``__binal_validate__`` hook no schema
      can state.
    - ``"context"``: a value supplied from Python when decoding.
    """

    path: str
    kind: HostPartKind
    reason: str

    def __str__(self) -> str:
        return f"{self.path}: {self.reason} ({self.kind})"


class NotPortableError(SchemaError):
    """A model has parts that only Python can run, and no portable form.

    ``parts`` lists every one, so all of them can be addressed at once.
    """

    def __init__(self, model: str, parts: tuple[HostPart, ...]) -> None:
        self.model = model
        self.parts = parts
        listed = "\n".join(f"  {p}" for p in parts)
        super().__init__(f"{model} has no portable schema; it uses:\n{listed}")


@dataclass(frozen=True, slots=True)
class PortableSchema:
    """A model's schema, with no part only Python can run.

    ``root`` is the type that decodes the model. ``stored`` lists the
    conversions whose storage type the schema keeps instead: there,
    values are the stored ones (bytes for a ``UUID``), not Python's.
    """

    root: str
    stored: tuple[HostPart, ...]
    _json: str

    def to_json(self, *, indent: int | None = None) -> str:
        """The schema in its JSON form (format version 1)."""
        if indent is None:
            return self._json
        return json.dumps(json.loads(self._json), indent=indent)

    def to_source(self) -> str:
        """The schema as ``.binal`` text."""
        return _native.Format.from_json(self._json).to_source()

    def format(self) -> Format:
        """The schema compiled, to decode, encode, and open files with
        plain values."""
        from .format import Format

        return Format.from_json(self._json)


def host_parts(cls: type[BinaryModel]) -> tuple[HostPart, ...]:
    """Every part of ``cls`` (and the models it contains) that only
    Python can run, in declaration order. Empty when the model is
    portable as it is."""
    from ._internal.lower import lower

    return lower(cls, portable=True).host_parts


def export_schema(
    cls: type[BinaryModel],
    *,
    conversions: Literal["storage", "refuse"] = "storage",
) -> PortableSchema:
    """The portable schema of ``cls``.

    Constraints the schema can state (``Range``, ``MaxLength``, ...)
    become checks in it. Conversions are replaced by their storage type
    (``conversions="storage"``) and listed in
    :attr:`PortableSchema.stored`, or refused (``"refuse"``).

    Raises :class:`NotPortableError` listing every part with no portable
    form: functions, checks, context, and with ``"refuse"`` conversions.
    """
    if conversions not in ("storage", "refuse"):
        raise ValueError(
            f"conversions must be 'storage' or 'refuse', not {conversions!r}"
        )
    from ._internal.lower import lower

    lowered = lower(cls, portable=True)
    keep: set[HostPartKind] = {"conversion"} if conversions == "storage" else set()
    blocking = tuple(p for p in lowered.host_parts if p.kind not in keep)
    if blocking:
        raise NotPortableError(cls.__name__, blocking)
    schema = _erase_conversions(lowered.schema)
    compiled = _native.Format.from_json(json.dumps(schema))
    # The core decides what is portable; lowering only predicts it.
    remaining = compiled.host_parts()
    if remaining:
        raise AssertionError(f"lowering left host parts in {cls.__name__}: {remaining}")
    stored = tuple(p for p in lowered.host_parts if p.kind == "conversion")
    # The core's serialization: one canonical text for one schema.
    return PortableSchema(lowered.root, stored, compiled.to_json())


def _erase_conversions(node: object) -> object:
    """``node`` with every host conversion replaced by its storage type."""
    if isinstance(node, dict):
        items = cast(dict[str, object], node)
        host = items.get("host")
        if len(items) == 1 and isinstance(host, dict) and "codec" in host:
            return _erase_conversions(cast(dict[str, object], host)["storage"])
        return {k: _erase_conversions(v) for k, v in items.items()}
    if isinstance(node, list):
        return [_erase_conversions(v) for v in cast(list[object], node)]
    return node
