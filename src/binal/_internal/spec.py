"""The compiled field spec: the data model of schema compilation.

A :class:`FieldSpec` is what a model's annotations compile to -- one
frozen object per field carrying its binary type (a
:class:`~binal._internal.btype.BinaryType`, the single source of truth
for the wire representation), its field-role metadata (``When``,
``Const``, ``LengthOf``, ... -- things that are *not* part of the
wire type), its constraints, and its default. It is plain data, no
behavior, so the modules that produce it (the compiler) and the
modules that consume it (encoder, decoder, layout introspection) all
depend on this leaf instead of on each other.

Frozen on purpose: a compiled schema cannot be mutated after
compilation, so the encoder and the decoder can never disagree about
what a field is.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypeIs

from ..constraints import Custom, MaxLength, MinLength, Pattern, Range
from ..limits import Limits
from ..types import BitOrderName, ByteOrderName

if TYPE_CHECKING:
    from ..checksum import Checksum
    from ..fields import (
        Align,
        ByteOrderMark,
        Const,
        CountOf,
        LengthOf,
        Offset,
        Padding,
        When,
    )
    from ..model import BinaryModel
    from .btype import BinaryType

MISSING = object()

#: A check on a field's value (``ByteOrderMark`` checks its value too).
type Constraint = Range | MaxLength | MinLength | Pattern | Custom | ByteOrderMark


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """A model class's wire configuration, set by its class arguments.

    ``storage_bits``/``storage_order`` are only set on a ``BitModel``
    declared with ``storage=``.
    """

    byte_order: ByteOrderName = "big"
    bit_order: BitOrderName = "msb"
    limits: Limits = field(default_factory=Limits)
    storage_bits: int | None = None
    storage_order: ByteOrderName | None = None
    #: Typed parameters, in order: name -> int, bool, bytes, or str.
    params: tuple[tuple[str, type], ...] = ()


#: The Python types a model parameter can have.
PARAM_TYPES: tuple[type, ...] = (int, bool, bytes, str)


class Compiling:
    """Marker stored as a class's specs while they are being compiled."""


COMPILING = Compiling()


def config_of(cls: type[BinaryModel]) -> ModelConfig:
    """The configuration of a model class."""
    return cls.__binal_config__


def is_compiling(cls: type[BinaryModel]) -> bool:
    """True while ``cls``'s own schema is being compiled (recursion guard)."""
    return cls.__binal_specs__ is COMPILING


class DerivedField:
    """Read-only class attribute for a derived field.

    The value is computed from the instance's current state on every
    access (see ``BinaryModel``), so it can never go stale.
    """

    __slots__ = ("name",)

    def __init__(self, name: str) -> None:
        self.name = name

    def __get__(self, instance: BinaryModel | None, owner: type[BinaryModel]) -> Any:
        if instance is None:
            return self
        return instance.__binal_derived__(self.name)

    def __set__(self, instance: BinaryModel, value: object) -> None:
        raise AttributeError(
            f"{type(instance).__name__}.{self.name} is derived and read-only"
        )


def is_model(value: object) -> TypeIs[BinaryModel]:
    """True if ``value`` is a model instance."""
    return hasattr(type(value), "__binal_config__")


@dataclass(frozen=True, slots=True)
class ClassInfo:
    """Lookups over a model class's compiled specs, built once.

    ``value_names`` are the fields :func:`stored_values` reads.
    ``bit_packed`` maps a bit order to, per spec, whether the field
    starts at the current bit position; the encoder fills it on
    first use of each order.
    """

    specs: tuple[FieldSpec, ...]
    by_name: dict[str, FieldSpec]
    value_names: tuple[str, ...]
    bit_packed: dict[str, tuple[bool, ...]] = field(
        default_factory=dict[str, tuple[bool, ...]]
    )


_CLASS_INFO: dict[type[Any], ClassInfo] = {}


def class_info(cls: type[BinaryModel]) -> ClassInfo:
    """The :class:`ClassInfo` of a model class, compiling on first use."""
    specs = specs_of(cls)
    info = _CLASS_INFO.get(cls)
    if info is None or info.specs is not specs:
        info = _CLASS_INFO[cls] = ClassInfo(
            specs,
            {spec.name: spec for spec in specs},
            tuple(
                spec.name
                for spec in specs
                if spec.checksum is None
                and spec.offset is None
                and spec.piece_of is None
            ),
        )
    return info


def stored_values(instance: BinaryModel) -> dict[str, Any]:
    """The instance's field values, without encoding it.

    ``Checksum``, ``Offset``, and gather piece values only exist as the
    result of an encoding, so they are left out; every other field is
    read.
    """
    return {
        name: getattr(instance, name) for name in class_info(type(instance)).value_names
    }


def specs_of(cls: type[BinaryModel]) -> tuple[FieldSpec, ...]:
    """The compiled field specs of a model class, compiling on first use."""
    specs = cls.__binal_specs__
    if isinstance(specs, tuple):
        return specs
    from .compiler import compile_fields

    return compile_fields(cls)


@dataclass(frozen=True)
class FieldSpec:
    name: str
    btype: BinaryType
    annotation: Any = None
    origin: Any = None
    metadata: tuple[Any, ...] = ()
    default: Any = MISSING
    has_default: bool = False
    when: When | None = None
    length_of: LengthOf | None = None
    count_of: CountOf | None = None
    const: Const | None = None
    offset: Offset | None = None
    padding: Padding | None = None
    checksum: Checksum | None = None
    align: Align | None = None
    #: The field's value chooses the byte order of the fields after it.
    byte_order_mark: ByteOrderMark | None = None
    constraints: tuple[Constraint, ...] = ()
    fixed_size: int | None = None
    is_derived: bool = False
    is_context: bool = False
    #: The gathered ``Space`` field this field holds a piece of.
    piece_of: str | None = None

    @property
    def is_init_field(self) -> bool:
        return not self.is_derived


__all__ = [
    "COMPILING",
    "MISSING",
    "PARAM_TYPES",
    "ClassInfo",
    "Constraint",
    "DerivedField",
    "FieldSpec",
    "ModelConfig",
    "class_info",
    "config_of",
    "is_compiling",
    "is_model",
    "specs_of",
    "stored_values",
]
