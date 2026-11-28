"""Context supply and checking (see :mod:`binal.context`)."""

from __future__ import annotations

import enum
import types
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any, Literal, Union, cast, get_args, get_origin

from ..errors import ValidationError
from .btype import (
    BinaryType,
    CodecType,
    ConstrainedType,
    ContextType,
    ListType,
    ModelType,
    UnionType,
    unwrap,
)
from .spec import FieldSpec, specs_of

if TYPE_CHECKING:
    from ..model import BinaryModel
    from .expr import EvalScope, Phase


def context_names(cls: type[BinaryModel]) -> frozenset[str]:
    """Names of every context field in ``cls`` and the models it contains."""
    names: set[str] = set()
    seen: set[type[Any]] = set()

    def visit_model(model: type[BinaryModel]) -> None:
        if model in seen:
            return
        seen.add(model)
        for spec in specs_of(model):
            if spec.is_context:
                names.add(spec.name)
            visit_type(spec.btype)

    def visit_type(btype: BinaryType) -> None:
        match btype:
            case ConstrainedType(inner=inner):
                visit_type(inner)
            case ModelType(cls=model):
                visit_model(model)
            case ListType(element=element):
                visit_type(element)
            case CodecType(storage=storage):
                visit_type(storage)
            case UnionType(members=members):
                for member in members:
                    if isinstance(member, type):
                        visit_model(member)
            case _:
                pass

    visit_model(cls)
    return frozenset(names)


def check_context(cls: type[BinaryModel], context: object) -> dict[str, object]:
    """Validate the context supplied to a decode entry point.

    Every key must name a context field declared in ``cls`` or in a
    model it contains; anything else is a mistake (a typo, or a value
    for a field that does not exist) and is rejected instead of being
    silently ignored.
    """
    if context is None:
        return {}
    if not isinstance(context, Mapping):
        raise ValidationError(
            "context must be a mapping of context-field names to values",
            path=cls.__name__,
            expected="a mapping",
            received=context,
        )
    supplied = dict(cast(Mapping[object, object], context))
    unknown = sorted(map(str, supplied.keys() - context_names(cls)))
    if unknown:
        raise ValidationError(
            f"Unknown context field(s) for {cls.__name__}: {', '.join(unknown)}",
            path=cls.__name__,
            expected="names of context fields declared with Context()",
            received=unknown,
        )
    return cast(dict[str, object], supplied)


def matches_type(py_type: Any, value: object) -> bool:
    """True if ``value`` is a valid value of the annotation ``py_type``.

    Generic containers are checked element by element (``list[int]``
    rejects ``["a"]``); ``int`` rejects ``bool``, and ``float`` accepts
    ``int`` but not ``bool``, as everywhere else in validation.
    """
    if py_type is Any or py_type is object:
        return True
    if py_type is None or py_type is type(None):
        return value is None
    origin = get_origin(py_type)
    args = get_args(py_type)
    if origin is Union or origin is types.UnionType:
        return any(matches_type(arg, value) for arg in args)
    if origin is Literal:
        return any(value == arg and type(value) is type(arg) for arg in args)
    if hasattr(py_type, "__metadata__"):
        return matches_type(args[0] if args else py_type.__origin__, value)
    if origin is not None:
        if not isinstance(origin, type) or not isinstance(value, origin):
            return False
        if not args:
            return True
        if isinstance(value, Mapping):
            key_type, value_type = args if len(args) == 2 else (Any, Any)
            pairs = cast(Mapping[object, object], value).items()
            return all(
                matches_type(key_type, k) and matches_type(value_type, v)
                for k, v in pairs
            )
        if not isinstance(value, Iterable):
            return True
        items = tuple(cast(Iterable[object], value))
        if origin is tuple:
            if len(args) == 2 and args[1] is Ellipsis:
                return all(matches_type(args[0], item) for item in items)
            return len(items) == len(args) and all(
                matches_type(arg, item) for arg, item in zip(args, items)
            )
        return all(matches_type(args[0], item) for item in items)
    if not isinstance(py_type, type):
        return True
    if py_type is int:
        return type(value) is int
    if py_type is bool:
        return type(value) is bool
    if py_type is float:
        return type(value) in (float, int)
    if py_type is bytes:
        return isinstance(value, (bytes, bytearray))
    if issubclass(py_type, enum.Enum):
        return isinstance(value, py_type)
    return isinstance(value, py_type)


def check_context_value(py_type: Any, value: object, path: str) -> None:
    """Raise ``ValidationError`` if ``value`` does not match ``py_type``."""
    if not matches_type(py_type, value):
        raise ValidationError(
            f"Context value for {path} has the wrong type",
            path=path,
            expected=f"a value of type {py_type!r}",
            received=value,
        )


def context_py_type(spec: FieldSpec) -> Any:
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
    """Resolve one context field's value before any byte is read.

    Precedence: a supplied value beats the enclosing model's field of
    the same name, which beats the field's default. A missing required
    context field raises ``ValidationError`` with the field path.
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
    check_context_value(context_py_type(spec), value, field_path)
    return value


__all__ = [
    "check_context",
    "check_context_value",
    "context_names",
    "context_py_type",
    "matches_type",
    "resolve_context_field",
]
