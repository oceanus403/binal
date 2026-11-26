"""The evaluation scope and dependency expressions.

Decoding and encoding used to resolve sizes and counts by name lookup
in a bare ``values: dict[str, Any]`` at each point of use -- a
``Sized("n")`` here, an ``Array(count="n")`` there, each with its own
branch and its own failure mode. :class:`EvalScope` is the one scope
every dependency expression evaluates against, and
:func:`evaluate_int` is the one evaluator:

- the scope carries the values decoded (or constructed) so far, in
  declaration order, plus the external context (see
  :mod:`binal.context`), so an expression may read earlier fields
  and context fields, and nothing else;
- an expression is ``int | str | Callable[[EvalScope], int]``: a
  literal, a field name (the terse common case, preserved), or a
  plain Python callable receiving the scope -- no custom expression
  language;
- the computed value is validated *before* anything acts on it: it
  must be a non-negative ``int`` (``bool``, ``float``, ``str`` and
  ``None`` are rejected), must satisfy ``Limits`` (a count against
  ``max_collection_size``, a length against ``max_field_length``)
  before any allocation or loop, and an offset must be in bounds
  (checked by the caller, which knows the input).

Evaluation order is declaration order, and encode and decode evaluate
the *same* expression against the *same* scope shape: on encode the
scope is the instance's field values (including derived values
computed so far) plus context; on decode it is the values decoded so
far plus context.

A callable may declare what it reads, via a ``depends_on``
attribute -- ``lambda s: s["n"] + 1`` with
``depends_on = ("n",)`` -- so the compiler can check the reference
at class-definition time (the name exists, is not the field itself,
and is declared earlier). Without the hint the callable is treated
as depending on all earlier fields and is checked only at runtime:
reading a missing key raises a structured error with the field path
and the missing name, never a bare ``KeyError``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Literal, NoReturn

from ..errors import BinalError, DecodeError, ValidationError
from ..limits import Limits

__all__ = [
    "EvalScope",
    "IntExpr",
    "Phase",
    "depends_on",
    "evaluate_int",
    "scope_error",
]

#: A dependency expression producing an integer (a size, count,
#: offset, bit width, or alignment).
IntExpr = int | str | Callable[["EvalScope"], int]

#: Which direction is evaluating: decode errors are
#: :class:`~binal.errors.DecodeError`, encode/construct errors are
#: :class:`~binal.errors.ValidationError`.
Phase = Literal["decode", "encode", "construct"]

#: What a computed integer is used for; decides which limit applies.
ExprKind = Literal["count", "length", "offset", "width", "alignment"]


class EvalScope(Mapping[str, Any]):
    """The values an expression may read: fields so far + context.

    ``values`` is the enclosing model's live values dict, mutated as
    fields are decoded (or as derived values are computed on
    encode); ``context`` is the read-only external context supplied
    to the entry point. Lookup reads ``values`` first, then
    ``context``, so an expression reads a field and a context entry
    with the same syntax -- and so a ``When`` predicate that expects
    a dict keeps working: the scope *is* a mapping (``scope["n"]``,
    ``scope.get("n")``, ``"n" in scope``), just not a ``dict``.
    """

    def __init__(
        self,
        values: dict[str, Any],
        context: Mapping[str, Any] | None = None,
    ) -> None:
        self.values_dict = values
        self.context: Mapping[str, Any] = context if context is not None else {}

    def __getitem__(self, name: str) -> Any:
        if name in self.values_dict:
            return self.values_dict[name]
        return self.context[name]

    def __contains__(self, name: object) -> bool:
        return name in self.values_dict or name in self.context

    def __iter__(self) -> Any:
        return iter(dict.fromkeys([*self.values_dict, *self.context]))

    def __len__(self) -> int:
        return len(set(self.values_dict) | set(self.context))

    def __repr__(self) -> str:
        return f"EvalScope(values={self.values_dict!r}, context={dict(self.context)!r})"


def scope_error(
    phase: Phase,
    message: str,
    *,
    path: str = "",
    expected: object = None,
    received: object = None,
    reason: str = "",
) -> BinalError:
    """The structured error for ``phase``: decode or validation."""
    if phase == "decode":
        return DecodeError(
            message,
            path=path,
            expected=expected,
            received=received,
            reason=reason,
        )
    return ValidationError(
        message,
        path=path,
        expected=expected,
        received=received,
    )


def depends_on(expr: Any) -> tuple[str, ...]:
    """The field names a callable expression declares it reads.

    Read from a ``depends_on`` attribute (``("mask", "length")`` or a
    single name); an expression without the hint declares nothing
    and is checked only at runtime.
    """
    hint = getattr(expr, "depends_on", None)
    if hint is None:
        return ()
    if isinstance(hint, str):
        return (hint,)
    return tuple(hint)


def _fail(
    phase: Phase,
    message: str,
    *,
    path: str,
    expected: object = None,
    received: object = None,
    reason: str = "",
) -> NoReturn:
    raise scope_error(
        phase, message, path=path, expected=expected, received=received, reason=reason
    )


def _check_computed(
    value: Any,
    *,
    path: str,
    limits: Limits,
    kind: ExprKind,
    phase: Phase,
) -> int:
    """Validate a computed integer before anything acts on it."""
    minimum = 1 if kind in ("width", "alignment") else 0
    label = {
        "count": "count",
        "length": "length",
        "offset": "offset",
        "width": "bit width",
        "alignment": "alignment",
    }[kind]
    if type(value) is not int:
        _fail(
            phase,
            f"Computed {label} for {path} is not an integer",
            path=path,
            expected=f"an integer of at least {minimum}",
            received=value,
            reason=f"Invalid computed {label}",
        )
    if value < minimum:
        _fail(
            phase,
            f"Computed {label} for {path} is negative",
            path=path,
            expected=f"an integer of at least {minimum}",
            received=value,
            reason=f"Invalid computed {label}",
        )
    if kind == "count" and value > limits.max_collection_size:
        _fail(
            phase,
            f"Computed count {value} for {path} exceeds limit "
            f"{limits.max_collection_size}",
            path=path,
            expected=f"at most {limits.max_collection_size}",
            received=value,
            reason="Collection too large",
        )
    if kind == "length" and value > limits.max_field_length:
        _fail(
            phase,
            f"Computed length {value} for {path} exceeds limit "
            f"{limits.max_field_length}",
            path=path,
            expected=f"at most {limits.max_field_length}",
            received=value,
            reason="Field too large",
        )
    return value


def evaluate_int(
    expr: IntExpr,
    scope: EvalScope,
    *,
    path: str,
    limits: Limits,
    kind: ExprKind,
    phase: Phase = "decode",
) -> int:
    """Evaluate a dependency expression to a validated integer.

    A literal is checked as-is; a field name resolves against the
    scope (a missing name is a structured error naming the field,
    never a bare ``KeyError``); a callable is called with the scope
    and its result checked the same way, with a ``KeyError`` inside
    it reported as the missing name it tried to read. The returned
    value is safe to allocate or loop over.
    """
    if type(expr) is int:
        return _check_computed(expr, path=path, limits=limits, kind=kind, phase=phase)
    if isinstance(expr, str):
        if expr not in scope:
            _fail(
                phase,
                f"Computed value for {path} references missing field '{expr}'",
                path=path,
                expected=f"a value for field '{expr}'",
                received=None,
                reason="Missing dependency",
            )
        return _check_computed(
            scope[expr], path=path, limits=limits, kind=kind, phase=phase
        )
    if callable(expr):
        try:
            result = expr(scope)
        except KeyError as exc:
            missing = exc.args[0] if exc.args else "?"
            _fail(
                phase,
                f"Computed value for {path} reads missing field '{missing}'",
                path=path,
                expected=f"a value for field '{missing}'",
                received=None,
                reason="Missing dependency",
            )
        except BinalError:
            raise
        except Exception as exc:  # noqa: BLE001 - a user callable may raise anything
            _fail(
                phase,
                f"Computed value for {path} failed: {exc}",
                path=path,
                expected="a computable integer value",
                received=None,
                reason="Computed value failed",
            )
        return _check_computed(result, path=path, limits=limits, kind=kind, phase=phase)
    _fail(
        phase,
        f"Computed value for {path} has unsupported type {type(expr).__name__}",
        path=path,
        expected="an int, a field name, or a callable",
        received=expr,
        reason="Invalid computed value",
    )
