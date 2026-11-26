"""Field markers used inside ``Annotated`` type annotations."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from ._internal.expr import EvalScope, Phase, scope_error
from .errors import BinalError


class Prefixed:
    """Length-prefixed field.

    ``Prefixed(UInt16)`` writes a length prefix using the given integer
    type, followed by the field data. For strings, ``encoding`` selects
    the text encoding.
    """

    def __init__(self, prefix_type: Any, encoding: str | None = None) -> None:
        self.prefix_type = prefix_type
        self.encoding = encoding

    def __repr__(self) -> str:
        return f"Prefixed({self.prefix_type!r}, encoding={self.encoding!r})"


class Exact:
    """Exact-length field: the value is always exactly ``length`` bytes.

    For ``bytes``: decode returns exactly ``length`` bytes, with no
    stripping and no validation of trailing bytes; encode requires
    ``len(value) == length`` (a short value is *not* silently padded
    -- padding is a different operation, see :class:`Padded`).
    For ``str``: decode decodes exactly ``length`` bytes, with no
    NUL splitting or stripping; encode requires the encoded form to
    be exactly ``length`` bytes. For a nested model: the frame is
    exactly ``length`` bytes and the model must consume all of them.

    The same marker means the same thing for ``bytes`` and ``str``:

    =================  =================  ==================
    marker             bytes              str
    =================  =================  ==================
    ``Exact(n)``       exactly ``n``      exactly ``n`` bytes,
                       bytes, no strip    decoded as-is
    ``Padded(n)``      ``n`` bytes,       ``n`` bytes, NUL
                       NUL-pad on encode  terminated/padded
                       (``strip`` decides  (``strip`` decides
                       decode stripping)   decode stripping)
    =================  =================  ==================

    ``length`` may also be a field name (``Exact("n")`` takes the
    length from an earlier field) or a callable over the evaluation
    scope (``Exact(lambda scope: scope["n"])``). A computed length
    is dynamic: ``fixed_size()`` is ``None`` when any is present.
    """

    def __init__(
        self,
        length: int | str | Callable[[EvalScope], int],
        encoding: str | None = None,
    ) -> None:
        self.length = length
        self.encoding = encoding

    def __repr__(self) -> str:
        return f"Exact({self.length!r}, encoding={self.encoding!r})"


class Padded:
    """Fixed-length field with explicit padding.

    ``Padded(length, pad=b"\\x00", strip=True)`` reproduces the old
    ``Fixed`` behaviour: encode pads a short value with ``pad`` (the
    pad pattern repeats to fill the field) and decode strips trailing
    pad bytes when ``strip`` is True, preserving them when it is
    False. For ``str`` with the default NUL pad, decode splits at
    the first NUL and raises if non-zero bytes follow it (multi-byte
    encodings strip trailing NUL characters instead); with a
    non-NUL pad the decoded string is stripped of trailing pad
    characters instead. A ``Padded`` field on a nested model behaves
    exactly like :class:`Exact` (the frame must be fully consumed).
    Like :class:`Exact`, ``length`` may be a field name or a callable
    over the evaluation scope.
    """

    def __init__(
        self,
        length: int | str | Callable[[EvalScope], int],
        pad: bytes = b"\x00",
        strip: bool = True,
        encoding: str | None = None,
    ) -> None:
        self.length = length
        self.pad = pad
        self.strip = strip
        self.encoding = encoding

    def __repr__(self) -> str:
        return (
            f"Padded({self.length!r}, pad={self.pad!r}, "
            f"strip={self.strip!r}, encoding={self.encoding!r})"
        )


class NullTerminated:
    """Null-terminated string field."""

    def __init__(self, encoding: str = "utf-8") -> None:
        self.encoding = encoding

    def __repr__(self) -> str:
        return f"NullTerminated(encoding={self.encoding!r})"


class Array:
    """Collection field.

    ``Array(count=16)`` is fixed-length, ``Array(count_prefix=UInt16)``
    prefixes the element count, and ``Array(count="n")`` reads the count
    from an earlier field named ``n``. ``Array(count=lambda scope: ...)``
    computes the count from the evaluation scope (earlier fields and
    context); the computed count is validated before any element is
    read or written, and on encode it must equal the list's length.
    """

    def __init__(
        self,
        count: int | str | Callable[[EvalScope], int] | None = None,
        count_prefix: Any = None,
    ) -> None:
        self.count = count
        self.count_prefix = count_prefix

    def __repr__(self) -> str:
        return f"Array(count={self.count!r}, count_prefix={self.count_prefix!r})"


class Bits:
    """Bit field of ``width`` bits, for use in :class:`BitModel`.

    ``int`` bit fields are unsigned by default (range ``0 .. 2**width-1``);
    pass ``signed=True`` for a two's-complement field (range
    ``-2**(width-1) .. 2**(width-1)-1``), which sign-extends on decode.
    On an enum/flag field, ``Bits`` is the representation and the enum
    is the value: the field is ``width`` bits on the wire, converting
    via the enum on decode and via ``int(value.value)`` on encode.
    ``on_unknown`` controls decoding of values not in the enum, as
    with ``EnumField``: ``"raise"`` (default) raises a decode error,
    ``"keep"`` keeps the raw integer value. ``width`` may also be a
    field name or a callable over the evaluation scope, for a width
    that depends on an earlier field.
    """

    def __init__(
        self,
        width: int | str | Callable[[EvalScope], int],
        signed: bool = False,
        on_unknown: str = "raise",
    ) -> None:
        if on_unknown not in ("raise", "keep"):
            raise ValueError(
                f"Bits on_unknown must be 'raise' or 'keep', got {on_unknown!r}"
            )
        self.width = width
        self.signed = signed
        self.on_unknown = on_unknown

    def __repr__(self) -> str:
        parts = [repr(self.width)]
        if self.signed:
            parts.append("signed=True")
        if self.on_unknown != "raise":
            parts.append(f"on_unknown={self.on_unknown!r}")
        return f"Bits({', '.join(parts)})"


class EnumField:
    """Enumeration field backed by an integer type.

    ``on_unknown`` controls decoding of values not in the enum:
    ``"raise"`` (default) raises a decode error, ``"keep"`` keeps the
    raw integer value.
    """

    def __init__(self, underlying: Any, on_unknown: str = "raise") -> None:
        if on_unknown not in ("raise", "keep"):
            raise ValueError(
                f"EnumField on_unknown must be 'raise' or 'keep', got {on_unknown!r}"
            )
        self.underlying = underlying
        self.on_unknown = on_unknown

    def __repr__(self) -> str:
        return f"EnumField({self.underlying!r}, on_unknown={self.on_unknown!r})"


class When:
    """Conditional field presence.

    ``When("has_timestamp", equals=True)`` includes the field only when
    the named field equals the given value. ``When(predicate)`` takes a
    callable receiving the evaluation scope (the already-decoded
    values, plus context -- a mapping, so ``values["flag"]`` and
    ``values.get("flag")`` keep working) and returning whether the
    field is present -- this is how multi-field, compound, and custom
    conditions are written, in plain Python, with no separate
    expression language. A predicate may only read fields declared
    before the conditional field; reading a missing key raises a
    structured error with the field path, never a bare ``KeyError``.
    A predicate may declare what it reads via a ``depends_on``
    attribute, so the compiler can check the reference at
    class-definition time.
    """

    def __init__(
        self, field: str | Callable[[EvalScope], bool], equals: Any = None
    ) -> None:
        if callable(field):
            self.predicate: Any = field
            self.field: str | None = None
            self.equals: Any = None
        else:
            self.predicate = None
            self.field = field
            self.equals = equals

    def matches(
        self, scope: EvalScope | Mapping[str, Any], *, phase: Phase = "decode"
    ) -> bool:
        """True if the field is present given the scope so far.

        ``scope`` is an :class:`~binal._internal.expr.EvalScope` or
        a plain mapping of values (wrapped into a scope with no
        context). ``phase`` selects the error type for a failing
        predicate: ``"decode"`` raises ``DecodeError``, anything
        else raises ``ValidationError``.
        """
        if not isinstance(scope, EvalScope):
            scope = EvalScope(dict(scope), {})
        if self.predicate is not None:
            try:
                return bool(self.predicate(scope))
            except KeyError as exc:
                missing = exc.args[0] if exc.args else "?"
                raise scope_error(
                    phase,
                    f"When condition reads missing field '{missing}'",
                    path="",
                    expected=f"a value for field '{missing}'",
                    received=None,
                    reason="Missing dependency",
                ) from exc
            except BinalError:
                raise
            except Exception as exc:
                raise scope_error(
                    phase,
                    f"When condition failed: {exc}",
                    path="",
                    expected="a computable condition",
                    received=None,
                    reason="When condition failed",
                ) from exc
        return scope.get(self.field) == self.equals  # type: ignore[arg-type]

    def __repr__(self) -> str:
        if self.predicate is not None:
            return f"When({self.predicate!r})"
        return f"When({self.field!r}, equals={self.equals!r})"


class LengthOf:
    """Derived length field: its value is the length of another field."""

    def __init__(self, field: str) -> None:
        self.field = field

    def __repr__(self) -> str:
        return f"LengthOf({self.field!r})"


class CountOf:
    """Derived count field: its value is the number of elements in another field."""

    def __init__(self, field: str) -> None:
        self.field = field

    def __repr__(self) -> str:
        return f"CountOf({self.field!r})"


class Sized:
    """Variable-length field whose size comes from another field.

    ``Sized("n")`` takes the size from an earlier field named ``n``;
    ``Sized(lambda scope: scope["length"] - 4)`` computes it from
    the evaluation scope (earlier fields and context). The computed
    size is validated before any byte is read or written.
    """

    def __init__(self, field: int | str | Callable[[EvalScope], int]) -> None:
        self.field = field

    def __repr__(self) -> str:
        return f"Sized({self.field!r})"


class Const:
    """A constant field value, for any type.

    ``Const`` works for int, float, bool, bytes, str, and enum fields.
    The value is written on encode and verified on decode; the field
    is derived, so it takes no constructor argument. For bytes/str
    without a length mechanism, the length is inferred from the
    constant.
    """

    def __init__(self, value: object) -> None:
        self.value = value

    def __repr__(self) -> str:
        return f"Const({self.value!r})"


class ByteOrder:
    """Per-field byte order: ``ByteOrder("little")`` or ``ByteOrder("big")``.

    Overrides the model's byte order for this field only. Applies to
    int, float, enum, and nested-model fields. It is the only
    per-field spelling: byte order is set by the model's
    ``byte_order`` class argument and overridden per field by this
    marker.
    """

    def __init__(self, order: str) -> None:
        self.order = order

    def __repr__(self) -> str:
        return f"ByteOrder({self.order!r})"


class Offset:
    """An offset/pointer field: its value is the byte position of another field.

    ``Offset("payload")`` on an int field means the field's value is the
    byte offset of the ``payload`` field. ``base`` selects the origin:
    ``"start"`` measures from the start of the model, ``"self"`` from
    the offset field's own position. The field is derived (computed on
    encode, no constructor argument) and must be declared before its
    target. On decode the target is read from the recorded offset and
    the reader position is restored, so data that lives elsewhere in
    the input (a gap, an out-of-order section) still decodes.

    The target may also be computed: ``Offset(16)`` is a fixed byte
    position, and ``Offset(lambda scope: ...)`` computes the position
    from the evaluation scope (earlier fields and context). With a
    computed target the field it points at is the field declared
    immediately after the offset field, and ``base`` must be
    ``"start"``; the computed position is verified against the
    target's actual position on encode and against the value on the
    wire on decode.
    """

    def __init__(
        self,
        target: str | int | Callable[[EvalScope], int],
        base: str = "start",
    ) -> None:
        self.target = target
        self.base = base

    def __repr__(self) -> str:
        return f"Offset({self.target!r}, base={self.base!r})"


class Terminated:
    """A sentinel-terminated collection.

    ``Terminated(0xFFFF)`` on a list field reads elements until one
    equals the sentinel value. The terminator is consumed but not
    included in the result unless ``include=True``. If the input ends
    without the terminator, decoding fails. A callable sentinel is
    treated as a predicate: reading stops at the first element for
    which it returns True (the encoder cannot synthesize a terminator
    for a predicate, so the list must already end with one). For a
    value sentinel the encoder appends it when the list does not
    already end with it.
    """

    def __init__(self, sentinel: Any, include: bool = False) -> None:
        self.sentinel = sentinel
        self.include = include

    def __repr__(self) -> str:
        return f"Terminated({self.sentinel!r}, include={self.include!r})"


class Greedy:
    """A greedy collection: read elements until the end of the input.

    ``Greedy()`` on a list field reads elements until the input is
    exhausted (a fixed-size element stops cleanly at padding bits
    that cannot form another element). The field must be the last
    field, since nothing can follow a field that consumes the rest of
    the input. On encode the elements are written with no count or
    terminator.
    """

    def __repr__(self) -> str:
        return "Greedy()"


class Padding:
    """Reserved padding of ``length`` zero bytes."""

    def __init__(self, length: int) -> None:
        self.length = length

    def __repr__(self) -> str:
        return f"Padding({self.length!r})"


class Align:
    """Align the next field to a multiple of ``alignment`` bytes.

    ``alignment`` may be a literal, a field name (its value is the
    alignment), or a callable over the evaluation scope.
    """

    def __init__(self, alignment: int | str | Callable[[EvalScope], int]) -> None:
        self.alignment = alignment

    def __repr__(self) -> str:
        return f"Align({self.alignment!r})"


class TaggedUnion:
    """Discriminated union.

    ``TaggedUnion(discriminator="kind", variants={...})`` selects the
    variant model from the value of the discriminator field.
    """

    def __init__(
        self,
        discriminator: str,
        variants: dict[Any, Any],
    ) -> None:
        self.discriminator = discriminator
        self.variants = dict(variants)

    def __repr__(self) -> str:
        return f"TaggedUnion(discriminator={self.discriminator!r}, variants={self.variants!r})"


__all__ = [
    "Align",
    "Array",
    "Bits",
    "ByteOrder",
    "Const",
    "CountOf",
    "EnumField",
    "Exact",
    "Greedy",
    "LengthOf",
    "NullTerminated",
    "Offset",
    "Padded",
    "Padding",
    "Prefixed",
    "Sized",
    "TaggedUnion",
    "Terminated",
    "When",
]
