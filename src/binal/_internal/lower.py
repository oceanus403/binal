"""Lowering: a ``BinaryModel`` declaration to the portable schema.

The Rust runtime executes the schema; this module translates a model's
compiled field specs (``FieldSpec`` / ``BinaryType``) into it. What has
an exact meaning in the schema is written as schema; what only Python
can evaluate -- callables, codecs, context resolution, float formats
the runtime does not implement -- becomes a *host* function or
conversion, evaluated by :class:`Host` during decoding and encoding.

Every host part is recorded, with the field it is in and why, in
:attr:`Lowered.host_parts`. ``lower(cls, portable=True)`` also adds the
field constraints as ``where`` checks, and records the checks no schema
can state (``Custom``, ``Pattern``, ``__binal_validate__``): a schema
with no host parts then means in every language what the model means
in Python. The runtime form leaves constraints to the one Python
validation pass (``validate_model``).
"""

from __future__ import annotations

import codecs
import enum
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, cast

from .. import checksum as checksums
from ..codecs import Codec
from ..errors import BinalError, SchemaError
from ..fields import ByteOrderMark, Follow
from ..portable import HostPart, HostPartKind
from ..types import ByteOrderName, Integer, VarInt
from .btype import (
    BinaryType,
    BitType,
    BoolType,
    BytesType,
    CodecType,
    ConstrainedType,
    ContextType,
    CountComputed,
    CountFixed,
    CountGreedy,
    CountPrefix,
    CountRef,
    CountTerminated,
    EnumType,
    FixedFrame,
    FloatType,
    Frame,
    IntType,
    ListCount,
    ListType,
    ModelType,
    PrefixedFrame,
    RefType,
    StrType,
    TerminatedFrame,
    UnionType,
    VarIntType,
    size_references,
    unwrap,
)
from .context import context_names
from .expr import EvalScope
from .floats import FLOAT_BITS, pack_float, unpack_float
from .spec import FieldSpec, config_of, specs_of

if TYPE_CHECKING:
    from ..model import BinaryModel

type Json = Any
# A host function: (arguments, scope) -> value.
type HostFunction = Callable[[list[Any], dict[str, Any]], Any]
# A host conversion: (value, scope) -> value.
type HostConversion = Callable[[Any, dict[str, Any]], Any]

#: Float formats the runtime implements; the rest are host conversions.
_NATIVE_FLOATS = {
    "binary16": "binary16",
    "bfloat16": "bfloat16",
    "binary32": "binary32",
    "binary64": "binary64",
}

#: Python codec names of the text encodings the runtime implements.
_ENCODINGS = {
    "utf-8": "utf8",
    "ascii": "ascii",
    "latin-1": "latin1",
    "iso8859-1": "latin1",
    "utf-16-le": "utf16le",
    "utf-16-be": "utf16be",
    "utf-32-le": "utf32le",
    "utf-32-be": "utf32be",
}

_CHECKSUMS: dict[Callable[[bytes], int], str] = {
    checksums.CRC8: "crc8",
    checksums.CRC16: "crc16",
    checksums.CRC16Modbus: "crc16_modbus",
    checksums.CRC32: "crc32",
    checksums.CRC32C: "crc32c",
    checksums.CRC64: "crc64",
    checksums.Adler32: "adler32",
}

#: A model's byte order; ``"inherited"`` reads it in its enclosing byte
#: order: after a ``ByteOrderMark``, where the order is only known at runtime.
type ModelOrder = ByteOrderName | Literal["inherited"]

#: The schema kind of each parameter type.
_PARAM_KINDS: dict[type, str] = {int: "int", bool: "bool", bytes: "bytes", str: "str"}

_SCALAR_NAMES = re.compile(r"^(u|i)\d+(le|be)?$|^(f16|bf16|f32|f64)(le|be)?$")


# -- Schema JSON builders ----------------------------------------------------


def _int(bits: int, signed: bool, order: str | None = None) -> Json:
    t: dict[str, Any] = {"bits": bits, "signed": signed}
    if order is not None:
        t["byte_order"] = order
    return {"int": t}


def _lit(value: object, lowering: _Lowering) -> Json:
    """A literal expression for a Python constant."""
    if isinstance(value, enum.Enum):
        return {"int": int(value.value)}
    if isinstance(value, bool):
        return {"bool": value}
    if isinstance(value, int):
        return {"int": value}
    if isinstance(value, float):
        return {"float": value}
    if isinstance(value, (bytes, bytearray)):
        return {"bytes": list(value)}
    if isinstance(value, str):
        return {"str": value}
    # No schema literal: the constant is a host function's result.
    fn = lowering.function(
        lambda _a, _s: value, f"the constant {value!r} has no schema literal"
    )
    return {"host": {"function": fn, "args": []}}


def _name(n: str) -> Json:
    return {"name": n}


def _bin(op: str, a: Json, b: Json) -> Json:
    return {"binary": [op, a, b]}


def _call(builtin: str, *args: Json) -> Json:
    return {"call": [builtin, list(args)]}


# -- Host --------------------------------------------------------------------


@dataclass
class Host:
    """Evaluates the host functions and conversions of a lowered model.

    Functions and codecs are numbered in the order lowering created them;
    the Rust runtime calls back with the number.
    """

    functions: list[HostFunction] = field(default_factory=list[HostFunction])
    codecs: list[tuple[HostConversion, HostConversion]] = field(
        default_factory=list[tuple[HostConversion, HostConversion]]
    )

    def evaluate(self, function: int, args: list[Any], scope: dict[str, Any]) -> Any:
        return self.functions[function](args, scope)

    def decode(self, codec: int, stored: Any, scope: dict[str, Any]) -> Any:
        return self.codecs[codec][0](stored, scope)

    def encode(self, codec: int, value: Any, scope: dict[str, Any]) -> Any:
        return self.codecs[codec][1](value, scope)


_CONTEXT = "__ctx_"


class Opaque:
    """A Python value the runtime carries without interpreting it."""

    __slots__ = ("value",)

    def __init__(self, value: object) -> None:
        self.value = value


def _text_encoding(t: Json) -> str | None:
    """The encoding of a lowered ``str`` type, or None for any other type."""
    if not isinstance(t, dict):
        return None
    encoding = cast(dict[str, Any], t).get("str")
    return encoding if isinstance(encoding, str) else None


def _plain(value: object) -> Any:
    return value.value if isinstance(value, Opaque) else value


def _eval_scope(scope: dict[str, Any]) -> EvalScope:
    """The ``EvalScope`` a Python callable expects: fields so far, and
    the context fields that have values."""
    values = {k: _plain(v) for k, v in scope.items() if not k.startswith(_CONTEXT)}
    context = {
        k[len(_CONTEXT) :]: _plain(v)
        for k, v in scope.items()
        if k.startswith(_CONTEXT) and v is not None
    }
    return EvalScope(values, context)


def _host_error(exc: Exception, what: str) -> Exception:
    if isinstance(exc, BinalError):
        return exc
    return ValueError(f"{what} failed: {exc}")


# -- Lowering ----------------------------------------------------------------


@dataclass
class Lowered:
    """A model's schema and the Python parts needed to run it."""

    schema: Json
    root: str
    #: Struct and enum type name -> (class, init field names) / enum class.
    classes: dict[str, Any]
    host: Host
    #: The root's context parameters, in order.
    context: tuple[str, ...]
    #: The root is a storage wrapper: the model is its `value` field.
    wrapped: bool
    #: Every part only Python can run.
    host_parts: tuple[HostPart, ...] = ()

    def to_json(self) -> str:
        return json.dumps(self.schema)


def lower(cls: type[BinaryModel], *, portable: bool = False) -> Lowered:
    """Lower ``cls`` and every model it contains."""
    lowering = _Lowering(portable)
    name = lowering.model(cls)
    wrapped = config_of(cls).storage_bits is not None
    if wrapped:
        name = lowering.storage_root(cls, name)
    return Lowered(
        schema={"version": 1, "types": lowering.types},
        root=name,
        classes=lowering.classes,
        host=lowering.host,
        context=lowering.params_of(cls),
        wrapped=wrapped,
        host_parts=tuple(lowering.notes),
    )


class _Lowering:
    def __init__(self, portable: bool) -> None:
        self.portable = portable
        self.types: list[Json] = []
        self.names: dict[Any, str] = {}
        self.used: set[str] = set()
        self.classes: dict[str, Any] = {}
        self.host = Host()
        # Host parts, in the order they were lowered.
        self.notes: list[HostPart] = []
        # The model being lowered, for the paths of its host parts.
        self._model = ""

    def note(self, kind: HostPartKind, what: str) -> None:
        """Record a part only Python can run. ``what`` names its field
        first (``"name: why"``) when it is in one."""
        field_name, sep, why = what.partition(": ")
        path = f"{self._model}.{field_name}" if sep else self._model
        self.notes.append(HostPart(path, kind, why if sep else what))

    # -- names ---------------------------------------------------------------

    def fresh(self, base: str) -> str:
        name = re.sub(r"\W", "_", base.replace("<locals>.", "")) or "Model"
        if (
            name[0].isdigit()
            or _SCALAR_NAMES.match(name)
            or name
            in {
                "str",
                "bits",
                "sbits",
                "match",
                "space",
                "ref",
                "either",
                "host",
                "bytes",
                "bool",
                "flag",
            }
        ):
            name = f"M_{name}"
        candidate, n = name, 1
        while candidate in self.used:
            n += 1
            candidate = f"{name}_{n}"
        self.used.add(candidate)
        return candidate

    def function(
        self, fn: Callable[[list[Any], dict[str, Any]], Any], what: str
    ) -> int:
        self.note("function", what)
        self.host.functions.append(fn)
        return len(self.host.functions) - 1

    def codec(
        self,
        decode: Callable[[Any, dict[str, Any]], Any],
        encode: Callable[[Any, dict[str, Any]], Any],
        what: str,
        kind: HostPartKind = "conversion",
    ) -> int:
        self.note(kind, what)
        self.host.codecs.append((decode, encode))
        return len(self.host.codecs) - 1

    def params_of(self, cls: type[BinaryModel]) -> tuple[str, ...]:
        return tuple(sorted(context_names(cls)))

    # -- models ----------------------------------------------------------------

    def model(
        self, cls: type[BinaryModel], byte_order: ModelOrder | None = None
    ) -> str:
        """The struct for ``cls`` (in ``byte_order`` when it is overridden;
        in the enclosing byte order when it is ``"inherited"``)."""
        order = byte_order or config_of(cls).byte_order
        key = (cls, order)
        if key in self.names:
            return self.names[key]
        suffix = "" if order == config_of(cls).byte_order else f"_{order}"
        name = self.fresh(cls.__qualname__ + suffix)
        self.names[key] = name
        specs = specs_of(cls)
        self.classes[name] = (cls, tuple(s.name for s in specs if not s.is_derived))
        index = len(self.types)
        self.types.append(None)  # reserved: the model may contain itself
        config = config_of(cls)
        members: list[Json] = [{"bit_order": config.bit_order}]
        if order != "inherited":
            members.insert(0, {"byte_order": {"byte_order": order}})
        offsets = {s.offset_target: s for s in self._offset_targets(specs)}
        outer_order = self._current_order
        self._current_order = None if order == "inherited" else order
        outer_model, self._model = self._model, cls.__qualname__
        if self.portable and getattr(cls, "__binal_validate__", None) is not None:
            self.note("check", "its __binal_validate__ hook has no schema form")
        try:
            for spec in specs:
                link = offsets.get(spec.name)
                if link is None:
                    members.append({"field": self.field(cls, spec, specs, offsets)})
                    if spec.byte_order_mark is not None:
                        members.append({"byte_order": self.mark_order(spec)})
                        self._current_order = None
                    continue
                # Python's Offset: the target is read at the stored position,
                # and reading continues from the further of where the cursor
                # was and the target's end.
                mark = f"__before_{spec.name}"
                members.append({"let": {"name": mark, "value": _call("here")}})
                members.append({"seek": self.offset_position(link.offset_spec)})
                members.append({"field": self.field(cls, spec, specs, offsets)})
                end = _bin(
                    "add",
                    _call("offsetof", _name(spec.name)),
                    _call("sizeof", _name(spec.name)),
                )
                members.append({"seek": _call("max", _name(mark), end)})
        finally:
            self._current_order = outer_order
            self._model = outer_model
        params = self.declared_params(cls)
        self.types[index] = {
            "name": name,
            "params": params,
            "body": {"struct": {"members": members}},
        }
        return name

    def mark_order(self, spec: FieldSpec) -> Json:
        """The byte order a ``ByteOrderMark`` field's value names. The
        field's check rejects any other value, so the last key needs no
        test."""
        assert spec.byte_order_mark is not None
        *rest, (_, last) = spec.byte_order_mark.orders.items()
        expr: Json = {"byte_order": last}
        for key, order in reversed(rest):
            test = _bin("eq", _name(spec.name), _lit(key, self))
            expr = {"cond": [test, {"byte_order": order}, expr]}
        return expr

    def mark_check(self, spec: FieldSpec) -> Json:
        assert spec.byte_order_mark is not None
        tests = [
            _bin("eq", _name(spec.name), _lit(key, self))
            for key in spec.byte_order_mark.orders
        ]
        check = tests[0]
        for test in tests[1:]:
            check = _bin("or", check, test)
        return check

    def order_of(self, override: ByteOrderName | None) -> ModelOrder | None:
        """The byte order a nested model is lowered in: its field's
        override, else the enclosing order when a mark made it dynamic."""
        if override is not None:
            return override
        return "inherited" if self._current_order is None else None

    def static_order(self, order: ByteOrderName | None, path: str) -> ByteOrderName:
        """A byte order Python must know when lowering."""
        resolved = order or self._current_order
        if resolved is None:
            raise SchemaError(
                f"{path}: after a ByteOrderMark this type needs its own ByteOrder"
            )
        return resolved

    def storage_root(self, cls: type[BinaryModel], name: str) -> str:
        """A root for a ``BitModel`` with storage: the storage bytes,
        reversed when the bit order and the storage byte order disagree,
        hold the model."""
        root = self.fresh(name + "_storage")
        params = [{"name": _CONTEXT + n, "kind": "any"} for n in self.params_of(cls)]
        field_ = {"name": "value", "type": self.storage_space(cls, name)}
        self.types.append(
            {
                "name": root,
                "params": params,
                "body": {"struct": {"members": [{"field": field_}]}},
            }
        )
        return root

    def storage_space(
        self, cls: type[BinaryModel], name: str, byte_order: ModelOrder | None = None
    ) -> Json:
        config = config_of(cls)
        assert config.storage_bits is not None
        if byte_order == "inherited":
            if config.storage_order is None:
                raise SchemaError(
                    f"{cls.__qualname__}: after a ByteOrderMark a storage word "
                    "needs its own byte order"
                )
            byte_order = None
        # A field-level byte order overrides the class's for the storage word.
        storage_order = config.storage_order or byte_order or config.byte_order
        reverse = (config.bit_order == "msb") != (storage_order == "big")
        space: dict[str, Any] = {"inner": self.named(cls, name)}
        if reverse:
            space["codec"] = "reverse"
        return {
            "framed": {
                "inner": {"space": space},
                "frame": {"size": {"int": config.storage_bits // 8}},
            }
        }

    def declared_params(self, cls: type[BinaryModel]) -> list[Json]:
        """The struct's parameters: its context names, then its typed
        parameters."""
        context = [{"name": _CONTEXT + n, "kind": "any"} for n in self.params_of(cls)]
        typed = [
            {"name": p, "kind": _PARAM_KINDS[kind]} for p, kind in config_of(cls).params
        ]
        return context + typed

    def named(
        self,
        cls: type[BinaryModel],
        name: str,
        args: tuple[tuple[str, Any], ...] = (),
        path: str = "",
    ) -> Json:
        values = [self.context_arg(n) for n in self.params_of(cls)]
        values += [self.arg(value, f"{path}: the argument {p}") for p, value in args]
        return {"named": {"name": name, "args": values}}

    def arg(self, value: Any, what: str) -> Json:
        """An ``Args`` value: a literal, a name, or a host function."""
        if isinstance(value, bool):
            return {"bool": value}
        if isinstance(value, bytes):
            return {"bytes": list(value)}
        return self.int_expr(value, what)

    def context_arg(self, n: str) -> Json:
        """A nested model's context value: the supplied value, else the
        enclosing model's field of the same name, else none."""

        def resolve(_: list[Any], scope: dict[str, Any]) -> Any:
            supplied = scope.get(_CONTEXT + n)
            if supplied is not None:
                return supplied
            return scope.get(n)

        return {
            "host": {
                "function": self.function(
                    resolve, "context fields are supplied by Python"
                ),
                "args": [],
            }
        }

    def _offset_targets(self, specs: tuple[FieldSpec, ...]) -> list[Any]:
        from .compiler import resolve_offset_target

        out: list[Any] = []
        for spec in specs:
            if spec.offset is not None:
                spec_target = resolve_offset_target(spec, specs)
                out.append(_OffsetLink(spec, spec_target))
        return out

    # -- fields ----------------------------------------------------------------

    def field(
        self,
        cls: type[BinaryModel],
        spec: FieldSpec,
        specs: tuple[FieldSpec, ...],
        offsets: dict[str, Any],
    ) -> Json:
        out: dict[str, Any] = {"name": spec.name}
        btype = spec.btype
        if spec.is_context:
            out["type"] = self.context_field(spec)
            return out
        if spec.padding is not None:
            n = spec.padding.length
            out["type"] = {"framed": {"inner": "bytes", "frame": {"size": {"int": n}}}}
            out["value"] = _call("zeros", {"int": n})
            return out
        out["type"] = self.lower_type(btype, spec.name)
        if spec.when is not None:
            out["condition"] = self.condition(spec)
        if spec.align is not None:
            out["align"] = self.int_expr(spec.align.alignment, f"{spec.name}: Align")
        if spec.const is not None:
            out["value"] = _lit(spec.const.value, self)
        elif spec.length_of is not None:
            target = next(s for s in specs if s.name == spec.length_of.field)
            out["value"] = self.length_of(target)
        elif spec.count_of is not None:
            out["value"] = _call("len", _name(spec.count_of.field))
        elif spec.checksum is not None:
            out["value"] = self.checksum(spec)
        elif spec.offset is not None:
            out["value"] = self.offset_value(spec, specs)
        checks = self.checks(spec) if self.portable else []
        if spec.byte_order_mark is not None:
            checks.append(self.mark_check(spec))
        if checks:
            out["checks"] = checks
        return out

    def context_field(self, spec: FieldSpec) -> Json:
        """A context field: no bytes; its value is the supplied context
        (or the enclosing model's field), else its default."""
        name = spec.name
        has_default = spec.has_default
        default = spec.default

        from .context import check_context_value, context_py_type

        py_type = context_py_type(spec)

        def decode(_: Any, scope: dict[str, Any]) -> Any:
            supplied = scope.get(_CONTEXT + name)
            if isinstance(supplied, Opaque):
                check_context_value(py_type, supplied.value, name)
                return supplied.value
            if supplied is not None:  # the enclosing model's field
                return supplied
            if has_default:
                return default
            from ..errors import ValidationError

            raise ValidationError(
                f"Missing context value for '{name}'",
                path=name,
                expected=f"a context value for '{name}'",
            )

        codec = self.codec(
            decode,
            lambda _v, _s: b"",
            f"{name}: its value is supplied by Python",
            kind="context",
        )
        return {
            "host": {
                "codec": codec,
                "storage": {
                    "framed": {"inner": "bytes", "frame": {"size": {"int": 0}}}
                },
            }
        }

    def length_of(self, target: FieldSpec) -> Json:
        """Python's LengthOf: the length of the target's data, not of its
        encoding -- a prefix or terminator is not counted. Host functions
        receive the target as an argument, so the runtime knows what they
        read."""
        btype = unwrap(target.btype)
        if isinstance(btype, (ListType, BytesType)):
            return _call("len", _name(target.name))
        if isinstance(btype, StrType):
            encoding = btype.encoding

            def text_length(args: list[Any], _s: dict[str, Any]) -> int:
                value = _plain(args[0])
                return 0 if value is None else len(value.encode(encoding))

            fn = self.function(text_length, f"LengthOf({target.name}) of text")
            return {"host": {"function": fn, "args": [_name(target.name)]}}
        if isinstance(btype, CodecType) or (
            isinstance(btype, ModelType)
            and (btype.frame is None or btype.space is not None)
        ):
            # A space's length is its stored bytes, compressed or not.
            # A byte-bounded list or a nested model: the bytes it encodes to.
            return _call("sizeof", _name(target.name))

        def model_length(args: list[Any], _s: dict[str, Any]) -> int:
            value = _plain(args[0])
            return (
                value.encoded_size() if hasattr(value, "encoded_size") else len(value)
            )

        fn = self.function(model_length, f"LengthOf({target.name})")
        return {"host": {"function": fn, "args": [_name(target.name)]}}

    def condition(self, spec: FieldSpec) -> Json:
        assert spec.when is not None
        if isinstance(spec.when.field, str):
            return _bin("eq", _name(spec.when.field), _lit(spec.when.equals, self))
        predicate = spec.when.field

        def call(_: list[Any], scope: dict[str, Any]) -> bool:
            try:
                return bool(predicate(_eval_scope(scope)))
            except KeyError as exc:
                missing = exc.args[0] if exc.args else "?"
                from ..errors import DecodeError

                raise DecodeError(
                    f"When condition reads missing field '{missing}'",
                    path=spec.name,
                    reason="Missing dependency",
                ) from None
            except Exception as exc:
                raise _host_error(exc, "When condition") from exc

        return {
            "host": {
                "function": self.function(
                    call,
                    f"{spec.name}: a Python callable decides whether it is present",
                ),
                "args": [],
            }
        }

    def int_expr(self, expr: object, what: str) -> Json:
        if type(expr) is int:
            return {"int": expr}
        if isinstance(expr, str):
            return _name(expr)
        assert callable(expr)
        if self._in_alias:
            raise SchemaError(
                f"{what}: inside a referenced value, a size is a field name or "
                "a literal, not a callable"
            )
        fn = expr

        # The runtime checks that the result is an integer.
        def call(_: list[Any], scope: dict[str, Any]) -> object:
            try:
                value = fn(_eval_scope(scope))
            except KeyError as exc:
                missing = exc.args[0] if exc.args else "?"
                raise ValueError(f"reads missing field '{missing}'") from None
            return value

        return {
            "host": {
                "function": self.function(
                    call, f"{what} is computed by a Python callable"
                ),
                "args": [],
            }
        }

    def checksum(self, spec: FieldSpec) -> Json:
        assert spec.checksum is not None
        covered = _call("bytesof", *(_name(f) for f in spec.checksum.fields))
        builtin = _CHECKSUMS.get(spec.checksum.algorithm)
        if builtin is not None:
            return _call(builtin, covered)
        algorithm = spec.checksum.algorithm
        fn = self.function(
            lambda args, _s: algorithm(bytes(args[0])),
            f"{spec.name}: a custom checksum algorithm",
        )
        return {"host": {"function": fn, "args": [covered]}}

    def offset_value(self, spec: FieldSpec, specs: tuple[FieldSpec, ...]) -> Json:
        assert spec.offset is not None
        target = spec.offset.target
        if isinstance(target, str):
            at = _call("offsetof", _name(target))
            if spec.offset.base == "self":
                return _bin("sub", at, _call("offsetof", _name(spec.name)))
            return at
        return self.int_expr(target, f"{spec.name}: Offset")

    def offset_position(self, spec: FieldSpec) -> Json:
        assert spec.offset is not None
        if spec.offset.base == "self":
            return _bin("add", _call("offsetof", _name(spec.name)), _name(spec.name))
        return _name(spec.name)

    def checks(self, spec: FieldSpec) -> list[Json]:
        from ..constraints import MaxLength, MinLength, Range

        out: list[Json] = []
        for c in spec.constraints:
            if isinstance(c, ByteOrderMark):
                continue  # mark_check states it
            if isinstance(c, Range):
                out.append(
                    _bin(
                        "and",
                        _bin("ge", _name(spec.name), _lit(c.minimum, self)),
                        _bin("le", _name(spec.name), _lit(c.maximum, self)),
                    )
                )
            elif isinstance(c, (MaxLength, MinLength)) and not isinstance(
                unwrap(spec.btype), StrType
            ):
                bound = c.maximum if isinstance(c, MaxLength) else c.minimum
                out.append(
                    _bin(
                        "le" if isinstance(c, MaxLength) else "ge",
                        _call("len", _name(spec.name)),
                        {"int": bound},
                    )
                )
            else:
                self.note(
                    "check", f"{spec.name}: the constraint {c!r} has no schema form"
                )
        return out

    # -- types -----------------------------------------------------------------

    def lower_type(self, btype: BinaryType, path: str) -> Json:
        match btype:
            case ConstrainedType(inner=inner):
                return self.lower_type(inner, path)
            case IntType(bits=bits, signed=signed, byte_order=order):
                if bits > 128:
                    return self.wide_int(bits, signed, order, path)
                return _int(bits, signed, order if bits % 8 == 0 and bits > 8 else None)
            case FloatType(format=fmt, byte_order=order):
                if fmt in _NATIVE_FLOATS:
                    t: dict[str, Any] = {"format": _NATIVE_FLOATS[fmt]}
                    if order is not None:
                        t["byte_order"] = order
                    return {"float": t}
                return self.host_float(fmt, order, path)
            case BoolType():
                return "bool"
            case VarIntType(kind=kind, zigzag=zigzag, bits=bits):
                if zigzag:
                    if kind != "uleb128":
                        raise SchemaError(
                            f"{path}: a zigzag {kind} varint is not supported by the runtime"
                        )
                    return {"var_int": {"zigzag": {"bits": bits}}}
                return {"var_int": kind}
            case BitType() as bit_type:
                return self.bits(bit_type, path)
            case EnumType(
                enum_cls=enum_cls, underlying=underlying, on_unknown=on_unknown
            ):
                return {
                    "named": {
                        "name": self.enum_type(
                            enum_cls,
                            underlying.bits,
                            underlying.signed,
                            underlying.byte_order,
                            on_unknown,
                        )
                    }
                }
            case BytesType(frame=frame):
                return self.framed("bytes", frame, path)
            case StrType(frame=frame, encoding=encoding):
                return self.text(frame, encoding, path)
            case ListType(element=element, count=count):
                return {
                    "array": {
                        "element": self.lower_type(element, f"{path}[]"),
                        "count": self.count(count, path),
                    }
                }
            case ModelType(
                cls=cls, frame=frame, byte_order=override, space=space, args=args
            ):
                model_order = self.order_of(override)
                name = self.model(cls, model_order)
                model: Json = (
                    self.storage_space(cls, name, model_order)
                    if config_of(cls).storage_bits is not None
                    else self.named(cls, name, args, path)
                )
                if space is not None:
                    body: dict[str, Json] = {"inner": model}
                    if space.codec is not None:
                        body["codec"] = space.codec
                    if space.gather:
                        body["gather"] = [self.piece(p, path) for p in space.gather]
                    model = {"space": body}
                return self.framed(model, frame, path)
            case RefType() as ref:
                return self.reference(ref, path)
            case CodecType(codec=codec, storage=storage):
                return self.host_codec(codec, storage, path)
            case UnionType(tagged_union=tagged, members=members):
                return self.union(tagged, members, path)
            case ContextType():
                raise SchemaError(f"{path}: a context type outside a context field")
        raise SchemaError(f"{path}: cannot lower {btype!r}")

    def piece(self, piece: str | Follow, path: str) -> Json:
        if isinstance(piece, str):
            return {"field": piece}
        return {
            "follow": {
                "field": piece.field,
                "content": piece.content,
                "next": piece.next,
                "chunk": self.int_expr(piece.chunk, f"{path}: the chunk size"),
            }
        }

    def reference(self, ref: RefType, path: str) -> Json:
        """``ref(storage, base, unit, null, align, intern) Target``."""
        if isinstance(ref.target, ModelType):
            cls = ref.target.cls
            if config_of(cls).storage_bits is not None:
                raise SchemaError(
                    f"{path}: a Ref target must be a model without a storage word"
                )
            name = self.model(cls, self.order_of(ref.target.byte_order))
            target = self.named(cls, name, ref.target.args, path)["named"]
        else:
            target = self.value_target(ref.target, path)
        body: dict[str, Json] = {
            "storage": _int(
                ref.storage.bits,
                ref.storage.signed,
                ref.storage.byte_order if ref.storage.bits > 8 else None,
            )["int"],
            "target": target["name"],
        }
        if target["args"]:
            body["args"] = target["args"]
        if ref.base != 0:
            body["base"] = self.int_expr(ref.base, f"{path}: the base")
        if ref.unit != 1:
            body["unit"] = self.int_expr(ref.unit, f"{path}: the unit")
        if ref.null is not None:
            body["null"] = ref.null
        if ref.align is not None:
            body["align"] = ref.align
        if ref.intern:
            body["intern"] = True
        return {"ref": body}

    def value_target(self, btype: BinaryType, path: str) -> Json:
        """A named type for a referenced value: an alias whose parameters
        are the fields its sizes name, passed from where the reference is."""
        names = sorted(size_references(btype))
        name = self.fresh(f"{self._model}_{path}")
        outer, self._in_alias = self._in_alias, True
        try:
            body = self.lower_type(btype, path)
        finally:
            self._in_alias = outer
        self.types.append(
            {
                "name": name,
                "params": [{"name": n, "kind": "int"} for n in names],
                "body": {"alias": body},
            }
        )
        return {"name": name, "args": [_name(n) for n in names]}

    def framed(
        self, inner: Json, frame: Frame | None, path: str, unit: int = 1
    ) -> Json:
        match frame:
            case None:
                return inner
            case PrefixedFrame(prefix=prefix):
                return {
                    "framed": {"inner": inner, "frame": {"prefix": self.prefix(prefix)}}
                }
            case FixedFrame(length=length, exact=exact, pad=pad, strip=strip):
                size = self.int_expr(length, f"{path}: the length")
                is_text = _text_encoding(inner) is not None
                if exact or (inner != "bytes" and not is_text):
                    return {"framed": {"inner": inner, "frame": {"size": size}}}
                if not strip:
                    return self.padded_keep(inner, size, pad, path)
                return {
                    "framed": {
                        "inner": inner,
                        "frame": {"padded": {"size": size, "pad": pad[0]}},
                    }
                }
            case TerminatedFrame(terminator=terminator):
                return {
                    "framed": {
                        "inner": inner,
                        "frame": {"terminated": list(terminator)},
                    }
                }
        raise SchemaError(f"{path}: cannot lower the frame {frame!r}")

    def padded_keep(self, inner: Json, size: Json, pad: bytes, path: str) -> Json:
        """``Padded(strip=False)``: padded on encode, kept on decode."""
        native = _text_encoding(inner)
        encoding = {v: k for k, v in _ENCODINGS.items()}.get(native) if native else None

        def decode(raw: Any, _s: dict[str, Any]) -> Any:
            return raw.decode(encoding) if encoding else raw

        def encode(value: Any, scope: dict[str, Any]) -> Any:
            raw = value.encode(encoding) if encoding else bytes(value)
            n = size["int"] if "int" in size else scope[size["name"]]
            return raw + pad * (n - len(raw))

        codec = self.codec(decode, encode, f"{path}: Padded(strip=False)")
        return {
            "host": {
                "codec": codec,
                "storage": {"framed": {"inner": "bytes", "frame": {"size": size}}},
            }
        }

    def padded_text(self, frame: FixedFrame, encoding: str, path: str) -> Json:
        """A padded string: Python's rule -- for a NUL pad the text ends at
        the first NUL and the rest must be zero; a multi-byte encoding
        strips trailing NUL characters."""
        from ..errors import ValidationError
        from .text import decode_str, unpad_str

        size = self.int_expr(frame.length, f"{path}: the length")
        pad, strip = frame.pad, frame.strip

        def decode(raw: Any, _s: dict[str, Any]) -> str:
            raw = bytes(raw)
            return (
                unpad_str(raw, encoding, pad, path)
                if strip
                else decode_str(raw, encoding, path)
            )

        def encode(value: Any, scope: dict[str, Any]) -> bytes:
            raw = value.encode(encoding)
            n = (
                size["int"]
                if "int" in size
                else _plain(scope[size["name"]])
                if "name" in size
                else len(raw)
            )
            if len(raw) > n:
                raise ValidationError(
                    f"{path} encodes to {len(raw)} bytes, more than {n}",
                    path=path,
                    expected=f"at most {n} bytes",
                    received=value,
                )
            padded = raw + pad * (n - len(raw))
            # Whatever the padding rule hides cannot be written.
            if strip and decode(padded, scope) != value:
                raise ValidationError(
                    f"{path} would not decode to the same text after padding",
                    path=path,
                    received=value,
                )
            return padded

        codec = self.codec(decode, encode, f"{path}: a padded string")
        return {
            "host": {
                "codec": codec,
                "storage": {"framed": {"inner": "bytes", "frame": {"size": size}}},
            }
        }

    def prefix(self, prefix: Any) -> Json:
        if isinstance(prefix, Integer):
            # A length or count is never negative: a signed prefix reads
            # as its unsigned pattern, and a large value is rejected by
            # the limits or the input's end.
            return _int(prefix.bits, False, prefix.byte_order)
        if isinstance(prefix, VarInt):
            return self.lower_type(
                VarIntType(prefix.kind, prefix.zigzag, prefix.bits), "prefix"
            )
        raise SchemaError(f"cannot lower the prefix {prefix!r}")

    def text(self, frame: Any, encoding: str, path: str) -> Json:
        name = codecs.lookup(encoding).name
        native = _ENCODINGS.get(name)
        if isinstance(frame, FixedFrame) and not frame.exact:
            return self.padded_text(frame, encoding, path)
        if native is not None:
            return self.framed({"str": native}, frame, path)

        # Other encodings: bytes, decoded by Python's codecs.
        def decode(raw: Any, _s: dict[str, Any]) -> str:
            return bytes(raw).decode(encoding)

        def encode(value: Any, _s: dict[str, Any]) -> bytes:
            return value.encode(encoding)

        codec = self.codec(decode, encode, f"{path}: the {encoding} encoding")
        return {"host": {"codec": codec, "storage": self.framed("bytes", frame, path)}}

    def count(self, count: ListCount, path: str) -> Json:
        match count:
            case CountFixed(n=n):
                return {"exact": {"int": n}}
            case CountRef(field=f):
                return {"exact": _name(f)}
            case CountComputed(expr=e):
                return {"exact": self.int_expr(e, f"{path}: the count")}
            case CountPrefix(prefix=prefix):
                return {"prefix": self.prefix(prefix)}
            case CountGreedy():
                return "rest"
            case CountTerminated(sentinel=sentinel, include=include):
                if callable(sentinel):
                    predicate = sentinel

                    def call(_: list[Any], scope: dict[str, Any]) -> bool:
                        return bool(predicate(scope["it"]))

                    return {
                        "until": {
                            "host": {
                                "function": self.function(
                                    call,
                                    f"{path}: a Python callable decides where the array ends",
                                ),
                                "args": [],
                            }
                        }
                    }
                if include:
                    return {"until": _bin("eq", _name("it"), _lit(sentinel, self))}
                return {"terminated": _lit(sentinel, self)}
        raise SchemaError(f"{path}: cannot lower the count {count!r}")

    def bits(self, t: BitType, path: str) -> Json:
        width = t.width
        if t.enum_cls is not None:
            if not isinstance(width, int):
                raise SchemaError(f"{path}: an enum bit field needs a fixed width")
            return {
                "named": {
                    "name": self.enum_type(
                        t.enum_cls, width, t.signed, None, t.on_unknown, packed=True
                    )
                }
            }
        if t.is_bool:
            if width != 1:
                raise SchemaError(f"{path}: a boolean bit field is 1 bit wide")
            return "flag"
        # A bit field of any width, whole bytes included: read from the bit
        # stream, not as a byte-aligned integer.
        return {
            "bits": {
                "width": self.int_expr(width, f"{path}: the bit width"),
                "signed": t.signed,
            }
        }

    def enum_type(
        self,
        enum_cls: type[enum.Enum],
        bits: int,
        signed: bool,
        order: str | None,
        on_unknown: str,
        packed: bool = False,
    ) -> str:
        key = (enum_cls, bits, signed, order, on_unknown, packed)
        if key in self.names:
            return self.names[key]
        name = self.fresh(enum_cls.__qualname__)
        self.names[key] = name
        seen: set[int] = set()
        variants: list[Json] = []
        lo, hi = (
            (-(1 << (bits - 1)), (1 << (bits - 1)) - 1)
            if signed
            else (0, (1 << bits) - 1)
        )
        for member_name, member in enum_cls.__members__.items():
            value = int(member.value)
            # A member that cannot be stored is never decoded; encoding it
            # is a validation error.
            if value in seen or not lo <= value <= hi:
                continue
            seen.add(value)
            variants.append({"name": member_name, "value": value})
        open_ = on_unknown == "keep" or issubclass(enum_cls, enum.Flag)
        repr_ = _int(bits, signed, order if bits % 8 == 0 and bits > 8 else None)["int"]
        body: dict[str, Json] = {"repr": repr_, "open": open_, "variants": variants}
        if packed:
            body["packed"] = True
        self.types.append({"name": name, "body": {"enum": body}})
        self.classes[name] = enum_cls
        return name

    def union(self, tagged: Any, members: tuple[Any, ...], path: str) -> Json:
        models = [m for m in members if m is not type(None)]
        order = self.order_of(None)
        if tagged is None:
            return {"either": [self.named(m, self.model(m, order)) for m in models]}
        arms = [
            {
                "pattern": _lit(key, self),
                "type": self.named(model, self.model(model, order)),
            }
            for key, model in tagged.variants.items()
        ]
        return {"match": {"selector": _name(tagged.discriminator), "arms": arms}}

    def host_codec(
        self, codec: Codec[Any, Any], storage: BinaryType, path: str
    ) -> Json:
        from .validate import validate_value

        # The stored value is checked against the storage type and its
        # constraints, after encoding and before decoding.
        def decode(stored: Any, scope: dict[str, Any]) -> Any:
            validate_value(storage, stored, path)
            try:
                return codec.decode(stored, _eval_scope(scope))
            except Exception as exc:
                raise _host_error(exc, f"Codec for {path}") from exc

        def encode(value: Any, scope: dict[str, Any]) -> Any:
            try:
                stored = codec.encode(value, _eval_scope(scope))
            except Exception as exc:
                raise _host_error(exc, f"Codec for {path}") from exc
            validate_value(storage, stored, path)
            return stored

        index = self.codec(decode, encode, f"{path}: the codec {type(codec).__name__}")
        return {"host": {"codec": index, "storage": self.lower_type(storage, path)}}

    def host_float(self, fmt: Any, order: ByteOrderName | None, path: str) -> Json:
        """A float format the runtime lacks: its bytes, converted by Python."""
        nbytes = FLOAT_BITS[fmt] // 8
        # Without an override, the byte order is the model's.
        resolved = self.static_order(order, path)

        def decode(raw: Any, _s: dict[str, Any]) -> float:
            return unpack_float(bytes(raw), fmt, resolved)

        def encode(value: Any, _s: dict[str, Any]) -> bytes:
            return pack_float(float(value), fmt, resolved)

        codec = self.codec(decode, encode, f"{path}: the {fmt} float format")
        return {
            "host": {
                "codec": codec,
                "storage": {
                    "framed": {"inner": "bytes", "frame": {"size": {"int": nbytes}}}
                },
            }
        }

    def wide_int(
        self, bits: int, signed: bool, order: ByteOrderName | None, path: str
    ) -> Json:
        if bits % 8:
            raise SchemaError(
                f"a {bits}-bit integer that is not whole bytes is not supported by the runtime"
            )
        resolved = self.static_order(order, path)

        def decode(raw: Any, _s: dict[str, Any]) -> int:
            return int.from_bytes(bytes(raw), resolved, signed=signed)

        def encode(value: Any, _s: dict[str, Any]) -> bytes:
            return int(value).to_bytes(bits // 8, resolved, signed=signed)

        codec = self.codec(
            decode, encode, f"{path}: a {bits}-bit integer, wider than the schema's 128"
        )
        return {
            "host": {
                "codec": codec,
                "storage": {
                    "framed": {"inner": "bytes", "frame": {"size": {"int": bits // 8}}}
                },
            }
        }

    #: Lowering a referenced value, which sees only its parameters.
    _in_alias: bool = False
    #: The byte order in effect; None after a ``ByteOrderMark``.
    _current_order: ByteOrderName | None = "big"


@dataclass
class _OffsetLink:
    offset_spec: FieldSpec
    offset_target: str


__all__ = ["Host", "Lowered", "lower"]
