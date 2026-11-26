"""External context: values that come from outside the wire.

A *context field* is declared with the :class:`Context` marker::

    class Record(BinaryModel):
        flags: Annotated[RecordFlags, Context()]
        payload: Annotated[bytes | None, When(...), Sized(...)]

It takes a constructor argument, occupies **zero bytes** on the wire,
and is **not** derived. Its value is supplied to the entry point
(``decode``/``encode``/``read``/...) instead of being read from the
input, so a record whose shape depends on data that lives elsewhere
-- an index entry, a file header, a caller decision -- can still be
modelled declaratively.

Supply
------
The context is one flat mapping of field names to values, passed as
``context={...}`` or as keyword arguments named after the context
fields (``Record.decode(data, flags=index.flags)``); both spellings
feed the same channel, and keyword arguments win on a duplicate
name. Extra keys are allowed: they are passed down the nesting tree
for nested models' context fields, so a typo'd name is *not* an
error -- check the field name when a value seems to be ignored.

Propagation
-----------
Context is passed **down** the nesting tree (parent -> nested model
-> its nested models) by default. A nested model may declare its own
context fields, satisfied from the same context object by name. It
is **not** passed sideways (sibling fields do not see each other's
context except through ``values``) and **not** passed up (a nested
model's context never mutates the parent's). Precedence for one
nested context field: an explicitly supplied value (present in the
context mapping) beats a value inherited from the enclosing model's
values (a parent field with the same name), which beats the field's
default. A missing required context field raises
:class:`~binal.errors.ValidationError` **before any byte is
read or written**, with the field path. The context object is alive
for exactly one ``decode``/``encode``/``read``/``feed``-record call;
there is no global or thread-local state anywhere.

Availability
------------
Context is visible to ``When`` predicates, ``Sized``/``Array``
expressions, ``LengthOf``/``CountOf`` targets, validators (via
``self.<context-field>`` -- a context field is an ordinary instance
attribute) and codecs (``encode``/``decode`` receive the context
mapping when they declare a ``context`` parameter). Every one of
those reads the same :class:`~binal._internal.expr.EvalScope`:
the scope's values hold the context fields' resolved values, and
its ``context`` holds the raw supplied mapping.
"""

from __future__ import annotations

import enum
import types
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Union, get_args, get_origin

from ._internal.btype import ContextType, unwrap
from .errors import ValidationError

if TYPE_CHECKING:
    from ._internal.expr import EvalScope, Phase
    from ._internal.spec import FieldSpec

__all__ = ["Context", "check_context_value", "merge_context", "resolve_context_field"]

#: Sentinel for "no default was given".
MISSING = object()


class Context:
    """Marker: this field is supplied from outside the wire.

    ``Annotated[RecordFlags, Context()]`` declares a context field:
    it takes a constructor argument, occupies zero bytes, and is not
    derived. It defaults to ``None`` only if the annotation is
    ``Optional`` or a default is given -- ``Context(default=...)``
    or a class-level default value -- otherwise it is required.
    A class-level default (``mode: ... = 0``) is what makes the field
    optional in the statically-checked constructor;
    ``Context(default=...)`` is a runtime-only default, so a field
    that carries only a marker default is still a required
    constructor argument to the type checker.
    """

    def __init__(self, default: Any = MISSING) -> None:
        self.default = default
        self.has_default = default is not MISSING

    def __repr__(self) -> str:
        if self.has_default:
            return f"Context(default={self.default!r})"
        return "Context()"


def merge_context(
    context: Mapping[str, Any] | None,
    kwargs: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Merge the two supply spellings into one context mapping.

    ``context={...}`` is the canonical channel; keyword arguments
    named after context fields are sugar for the same channel and
    win on a duplicate name.
    """
    merged: dict[str, Any] = {}
    if context is not None:
        # A non-mapping at runtime (the parameter is typed as a
        # Mapping, so the checker thinks this cannot happen).
        if not isinstance(context, Mapping):  # type: ignore[reportUnnecessaryIsInstance]
            raise ValidationError(
                "context must be a mapping of field names to values",
                path="",
                expected="a mapping",
                received=context,
            )
        merged.update(context)
    if kwargs:
        merged.update(kwargs)
    return merged


def _matches_type(py_type: Any, value: Any) -> bool:
    """True if ``value`` has the declared Python type ``py_type``.

    Mirrors the validator's strictness: ``int`` rejects ``bool``,
    ``float`` accepts ``int``/``float`` but not ``bool``, enums need
    a member, ``Any``/unknown shapes accept anything.
    """
    if py_type is None or py_type is Any:
        return True
    origin = get_origin(py_type)
    if origin is not None:
        if origin is Union or origin is types.UnionType:
            return any(_matches_type(arg, value) for arg in get_args(py_type))
        # A generic alias (list[int], ...) checks its origin only.
        if isinstance(origin, type):
            return isinstance(value, origin)
        return True
    if isinstance(py_type, types.UnionType):
        return any(_matches_type(arg, value) for arg in get_args(py_type))
    if not isinstance(py_type, type):
        return True
    if py_type is int:
        return type(value) is int
    if py_type is bool:
        return type(value) is bool
    if py_type is float:
        return (type(value) is float) or (type(value) is int)
    if py_type is str:
        return type(value) is str
    if py_type is bytes:
        return isinstance(value, (bytes, bytearray))
    if issubclass(py_type, enum.Enum):
        return isinstance(value, py_type)
    return isinstance(value, py_type)


def check_context_value(py_type: Any, value: Any, path: str) -> None:
    """Check a supplied context value against its declared type.

    ``None`` is not checked here: it means "absent", and the
    validator's usual leniency for ``None`` applies (a required
    field given ``None`` is caught by the missing-value check in
    :func:`resolve_context_field` when no default allows it).
    """
    if value is None:
        return
    if not _matches_type(py_type, value):
        raise ValidationError(
            f"Context value for {path} has the wrong type",
            path=path,
            expected=f"a {getattr(py_type, '__name__', py_type)!r}",
            received=value,
        )


def _context_py_type(spec: FieldSpec) -> Any:
    """The Python type a context field's value is checked against."""
    btype = unwrap(spec.btype)
    if isinstance(btype, ContextType):
        return btype.py_type
    return spec.annotation


def resolve_context_field(
    spec: FieldSpec,
    scope: EvalScope,
    enclosing_scope: EvalScope | None,
    path: str,
    *,
    phase: Phase = "decode",
) -> Any:
    """Resolve one context field's value, before any byte is read.

    Precedence: an explicitly supplied value (present in the
    context mapping) beats a value inherited from the enclosing
    model's values (a parent field with the same name), which beats
    the field's default. A missing required context field raises
    ``ValidationError`` with the field path. The resolved value is
    type-checked against the field's declared type.
    """
    field_path = f"{path}.{spec.name}" if path else spec.name
    if spec.name in scope.context:
        value = scope.context[spec.name]
    elif enclosing_scope is not None and spec.name in enclosing_scope.values_dict:
        value = enclosing_scope.values_dict[spec.name]
    elif spec.has_default:
        value = spec.default
    else:
        raise ValidationError(
            f"Missing required context field '{spec.name}'",
            path=field_path,
            expected=f"a value for context field '{spec.name}'",
            received=None,
        )
    btype = unwrap(spec.btype)
    allows_none = (isinstance(btype, ContextType) and btype.allows_none) or (
        spec.has_default and spec.default is None
    )
    if value is None and not allows_none:
        raise ValidationError(
            f"Context field '{spec.name}' requires a value",
            path=field_path,
            expected=f"a value for context field '{spec.name}'",
            received=None,
        )
    check_context_value(_context_py_type(spec), value, field_path)
    return value
