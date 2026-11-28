"""Encoding: Python objects -> binary.

Encoding is pure: it never mutates the instance. Derived values (lengths,
counts, checksums) are computed into a local map, so an instance compares
equal before and after encoding and a failed encode leaves it untouched.

There is one encoding function, :func:`encode_value`: it dispatches on
the field's :class:`~binal._internal.btype.BinaryType` (``match btype:``)
and is used for fields, list elements, and codec storages alike -- the
old field/element/storage tables were three copies of the same dispatch.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

from ..errors import BinalError, DecodeError, EncodeError, ValidationError
from ..types import ByteOrderName, Integer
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
    IntType,
    ListType,
    ModelType,
    PrefixedFrame,
    StrType,
    TerminatedFrame,
    UnionType,
    VarIntType,
    unwrap,
)
from .buffer import Writer
from .compiler import prefix_spec, resolve_offset_target
from .expr import EvalScope, evaluate_int
from .ranges import (
    check_bit_range,
    check_float_range,
    check_int_range,
    check_varint_range,
    int_range,
    ints_in_range,
)
from .sizes import derived_length, starts_bit_packed
from .spec import FieldSpec, class_info, config_of
from .text import unpad_str
from .validate import validate_model, validate_value

if TYPE_CHECKING:
    from ..model import BinaryModel


def _pad_bytes(pad: bytes, n: int) -> bytes:
    """``n`` bytes of the ``pad`` pattern, repeated and truncated."""
    if n <= 0:
        return b""
    repeats = (n + len(pad) - 1) // len(pad)
    return (pad * repeats)[:n]


def _check_one_constraint(constraint: Any, value: Any, path: str) -> None:
    try:
        ok = constraint.check(value)
    except Exception as exc:
        # A buggy validator is a validation failure, with the original
        # error chained so the bug is not hidden.
        raise ValidationError(
            "",
            path=path,
            expected=constraint.describe(),
            received=value,
        ) from exc
    if not ok:
        raise ValidationError(
            "",
            path=path,
            expected=constraint.describe(),
            received=value,
        )


def _wrong_type(path: str, expected: str, value: Any) -> ValidationError:
    return ValidationError("", path=path, expected=expected, received=value)


def _write_prefix(
    writer: Writer,
    prefix_type: Any,
    length: int,
    byte_order: ByteOrderName,
    path: str,
) -> None:
    """Write a length/count prefix using its declared integer/varint type."""
    codec = prefix_spec(prefix_type)
    if isinstance(codec, Integer):
        lo, hi = (
            (-(1 << (codec.bits - 1)), (1 << (codec.bits - 1)) - 1)
            if codec.signed
            else (0, (1 << codec.bits) - 1)
        )
        if not (lo <= length <= hi):
            raise ValidationError(
                "",
                path=path,
                expected=f"integer between {lo} and {hi}",
                received=length,
            )
        writer.write_int(
            length, codec.bits, codec.signed, codec.byte_order or byte_order
        )
        return
    writer.write_varint(length, codec.kind, codec.zigzag, bits=codec.bits)


def _enum_raw_bit(btype: BitType, value: Any, path: str) -> int:
    """Resolve an enum bit-field value to its raw integer.

    Members of the declared enum are accepted, as are raw integers
    in range -- decode with ``on_unknown="keep"`` produces raw ints,
    and those must round-trip.
    """
    enum_cls = btype.enum_cls
    assert enum_cls is not None
    if isinstance(value, enum_cls):
        return int(value.value)
    if type(value) is int:
        return value
    raise _wrong_type(path, f"a {enum_cls.__name__} member or integer", value)


def _enum_raw(btype: EnumType, value: Any, path: str) -> int:
    """Resolve an enum field value to its underlying integer.

    Members of the declared enum are accepted, as are raw integers in
    range -- decode with ``on_unknown="keep"`` produces raw ints, and
    those must round-trip. Members of a different enum are rejected.
    """
    if isinstance(value, btype.enum_cls):
        return int(value.value)
    if type(value) is int:
        return value
    raise _wrong_type(path, f"a {btype.enum_cls.__name__} member or integer", value)


def _encode_nested_model(
    value: Any,
    writer: Writer,
    byte_order: ByteOrderName,
    path: str,
    cls: Any,
    context: Mapping[str, Any] | None = None,
) -> int:
    """Encode a nested model value with the model's own bit order.

    Precedence: a field-level ``ByteOrder`` marker wins over the
    nested model's class-level orders, which win over the parent's;
    the caller passes the resolved byte order. The writer's bit order
    switches to the nested model's bit order around the call --
    flushing to a byte boundary on entry and exit when the order
    changes -- and is restored afterwards. A nested model with a
    fixed storage width is byte-aligned on exit by construction; one
    without storage ends at its bit position and the parent continues
    packing (when the orders agree).

    Returns the bit position at the end of the encoded value,
    after the exit-flush padding: a field's bit span is its wire
    footprint, content plus the trailing alignment it performs, so
    that ``schema()`` and ``layout()`` agree on bit sizes.
    """
    bit_order = config_of(cls).bit_order
    previous = writer.bit_order
    writer.set_bit_order(bit_order)
    try:
        encode_into(value, writer, byte_order, path, {}, context=context)
    finally:
        writer.set_bit_order(previous)
    return writer.tell_bits()


def _encode_model_value(
    btype: ModelType,
    value: Any,
    writer: Writer,
    byte_order: ByteOrderName,
    path: str,
    scope: EvalScope,
) -> int:
    """Encode a nested model value, honoring a Prefixed/Sized/Exact frame.

    A bounded model is encoded to a temporary writer first, so its
    length is known before the frame is written; an unframed model
    encodes directly into the writer. The nested model's own
    class-level orders win over the parent's; a field-level
    ``ByteOrder`` marker wins over both. The frame prefix itself is
    written with the parent's byte order (it belongs to the parent
    field); the framed content uses the nested model's orders.

    Returns the bit position at the end of the encoded value.
    """
    if not isinstance(value, btype.cls):
        raise _wrong_type(path, btype.cls.__name__, value)
    order = btype.byte_order or config_of(btype.cls).byte_order
    if btype.frame is None:
        # Fast path: the nested model's bit order agrees with the
        # writer's, so no switch is needed -- and no extra stack
        # frame, which matters for deeply nested models (each level
        # already costs several frames against the recursion limit).
        if config_of(btype.cls).bit_order == writer.bit_order:
            encode_into(value, writer, order, path, {}, context=scope.context)
            return writer.tell_bits()
        return _encode_nested_model(
            value, writer, order, path, btype.cls, scope.context
        )
    sub_writer = Writer(
        bit_order=config_of(btype.cls).bit_order,
        limits=writer.limits,
    )
    sub_writer.depth = writer.depth
    encode_into(value, sub_writer, order, path, {}, context=scope.context)
    # bytes() flushes any pending bits; reading .data directly would
    # drop a trailing partial byte of a bit model.
    raw = sub_writer.bytes()
    match btype.frame:
        case PrefixedFrame(prefix=prefix):
            _write_prefix(writer, prefix, len(raw), byte_order, path)
            writer.write_bytes(raw)
        case FixedFrame(length=length):
            length = (
                length
                if type(length) is int
                else evaluate_int(
                    length,
                    scope,
                    path=path,
                    limits=writer.limits,
                    kind="length",
                    phase="encode",
                )
            )
            if len(raw) != length:
                raise ValidationError(
                    "",
                    path=path,
                    expected=f"length {length}",
                    received=len(raw),
                )
            writer.write_bytes(raw)
        case TerminatedFrame():
            # Unreachable: the compiler rejects terminators on models.
            raise EncodeError(f"Unsupported model frame for {path}", path=path)
    return writer.tell_bits()


def _write_terminated(
    writer: Writer, frame: TerminatedFrame, raw: bytes, value: object, path: str
) -> None:
    """Write ``raw`` and the terminator, if decoding gives ``raw`` back.

    The first aligned terminator in the output must be the appended
    one: a value containing the terminator, or ending in a prefix of
    it that completes one early, would decode to something shorter.
    """
    data = raw + frame.terminator
    if frame.end_of(data) != len(raw):
        raise ValidationError(
            "",
            path=path,
            expected=f"a value without the terminator {frame.terminator!r}",
            received=value,
        )
    writer.write_bytes(data)


def _check_padded_round_trip(
    frame: FixedFrame, padded: bytes, value: bytes | str, encoding: str, path: str
) -> None:
    """Reject a stripped ``Padded`` value that decoding would not give back."""
    if not frame.strip:
        return
    if isinstance(value, str):
        try:
            back: bytes | str | None = unpad_str(padded, encoding, frame.pad, path)
        except DecodeError:
            back = None
    else:
        back = padded.rstrip(frame.pad)
    if back != value:
        raise ValidationError(
            "",
            path=path,
            expected=f"a value that survives stripping {frame.pad!r} padding on decode",
            received=value,
        )


def _terminated_items(
    terminated: CountTerminated, items: list[Any], path: str
) -> list[Any]:
    """The elements to write for a terminated list, terminator included.

    The terminator may only appear where decoding expects it: nowhere
    in a list that excludes it, and only last in one that includes it.
    """
    hits = [i for i, item in enumerate(items) if terminated.is_terminator(item)]
    if terminated.include:
        if hits != [len(items) - 1]:
            raise ValidationError(
                "",
                path=path,
                expected="the terminator as the last element and nowhere else",
                received=items,
            )
        return items
    if hits:
        raise ValidationError(
            "",
            path=path,
            expected="no terminator element (it is appended on encode)",
            received=items,
        )
    return [*items, terminated.sentinel]


def encode_value(
    btype: BinaryType,
    value: Any,
    writer: Writer,
    byte_order: ByteOrderName,
    path: str,
    scope: EvalScope,
) -> int:
    """Encode one value of the given binary type.

    The single encoding dispatch, used for fields, list elements, and
    codec storages alike. ``scope`` is the enclosing model's
    evaluation scope -- field values (including derived values
    computed so far) plus context -- which ``Sized`` frames, list
    counts, bit widths, and union discriminators resolve against;
    elements and storages receive the same scope as fields, so a
    ``Sized`` storage inside a list element resolves exactly like a
    ``Sized`` field.

    Returns the bit position at the end of the encoded value.

    For a nested model with a different bit order that is the
    position after the exit-flush padding: a field's bit span is its
    wire footprint, content plus the trailing alignment it performs,
    so that ``schema()`` and ``layout()`` agree on bit sizes.
    """
    if value is None:
        # A present field with no value is an error, not an omission.
        # (Conditional-absent fields never reach this function: the
        # encoder skips them before encode_value is called.)
        raise EncodeError(f"Field {path} is None", path=path)
    if isinstance(btype, ConstrainedType):
        for constraint in btype.constraints:
            _check_one_constraint(constraint, value, path)
        return encode_value(btype.inner, value, writer, byte_order, path, scope)
    match btype:
        case CodecType(codec=codec, storage=storage):
            try:
                storage_value = codec.encode(value, scope)
            except BinalError:
                raise
            except Exception as exc:
                raise EncodeError(
                    f"Codec for {path} failed to encode {value!r}: {exc}",
                    path=path,
                ) from exc
            validate_value(storage, storage_value, path)
            return encode_value(storage, storage_value, writer, byte_order, path, scope)
        case IntType() as t:
            if type(value) is not int:
                raise _wrong_type(path, "an integer", value)
            check_int_range(t, value, path)
            writer.write_int(value, t.bits, t.signed, t.byte_order or byte_order)
        case VarIntType() as t:
            if type(value) is not int:
                raise _wrong_type(path, "an integer", value)
            check_varint_range(t, value, path)
            try:
                writer.write_varint(value, t.kind, t.zigzag, bits=t.bits)
            except ValueError as exc:
                raise EncodeError(str(exc), path=path) from exc
        case FloatType() as t:
            if type(value) is bool or not isinstance(value, (int, float)):
                raise _wrong_type(path, "a float", value)
            check_float_range(t, value, path)
            try:
                writer.write_float(float(value), t.format, t.byte_order or byte_order)
            except ValueError as exc:
                raise EncodeError(str(exc), path=path) from exc
        case BoolType():
            if type(value) is not bool:
                raise _wrong_type(path, "a bool", value)
            writer.write_bytes(b"\x01" if value else b"\x00")
        case BitType() as t:
            width = (
                t.width
                if isinstance(t.width, int)
                else evaluate_int(
                    t.width,
                    scope,
                    path=path,
                    limits=writer.limits,
                    kind="width",
                    phase="encode",
                )
            )
            resolved = replace(t, width=width)
            if t.is_bool:
                if type(value) is not bool:
                    raise _wrong_type(path, "a bool", value)
                writer.write_bits(1 if value else 0, width)
            elif t.enum_cls is not None:
                enum_raw = _enum_raw_bit(t, value, path)
                check_bit_range(resolved, enum_raw, path)
                writer.write_bits(enum_raw, width)
            else:
                if type(value) is not int:
                    raise _wrong_type(path, "an integer", value)
                check_bit_range(resolved, value, path)
                writer.write_bits(value, width)
        case BytesType(frame=frame):
            if not isinstance(value, (bytes, bytearray)):
                raise _wrong_type(path, "bytes", value)
            raw = bytes(value)
            match frame:
                case PrefixedFrame(prefix=prefix):
                    _write_prefix(writer, prefix, len(raw), byte_order, path)
                    writer.write_bytes(raw)
                case FixedFrame(length=length, exact=exact, pad=pad):
                    length = (
                        length
                        if isinstance(length, int)
                        else evaluate_int(
                            length,
                            scope,
                            path=path,
                            limits=writer.limits,
                            kind="length",
                            phase="encode",
                        )
                    )
                    if exact:
                        # Exact bytes: a short value is not silently
                        # padded (padding is Padded's job), and a long
                        # value is not truncated.
                        if len(raw) != length:
                            raise ValidationError(
                                "",
                                path=path,
                                expected=f"length {length}",
                                received=len(raw),
                            )
                        writer.write_bytes(raw)
                    else:
                        if len(raw) > length:
                            raise ValidationError(
                                "",
                                path=path,
                                expected=f"length at most {length}",
                                received=len(raw),
                            )
                        padded = raw + _pad_bytes(pad, length - len(raw))
                        _check_padded_round_trip(frame, padded, raw, "", path)
                        writer.write_bytes(padded)
                case None:
                    writer.write_bytes(raw)
                case TerminatedFrame() as delimited:
                    _write_terminated(writer, delimited, raw, value, path)
        case StrType(frame=frame, encoding=encoding):
            if type(value) is not str:
                raise _wrong_type(path, "a str", value)
            try:
                raw = value.encode(encoding)
            except (UnicodeError, LookupError) as exc:
                raise EncodeError(
                    f"Cannot encode string for {path} with {encoding}: {exc}",
                    path=path,
                ) from exc
            match frame:
                case PrefixedFrame(prefix=prefix):
                    _write_prefix(writer, prefix, len(raw), byte_order, path)
                    writer.write_bytes(raw)
                case FixedFrame(length=length, exact=exact, pad=pad):
                    length = (
                        length
                        if isinstance(length, int)
                        else evaluate_int(
                            length,
                            scope,
                            path=path,
                            limits=writer.limits,
                            kind="length",
                            phase="encode",
                        )
                    )
                    if exact:
                        if len(raw) != length:
                            raise ValidationError(
                                "",
                                path=path,
                                expected=f"length {length}",
                                received=len(raw),
                            )
                        writer.write_bytes(raw)
                    else:
                        if len(raw) > length:
                            raise ValidationError(
                                "",
                                path=path,
                                expected=f"length at most {length}",
                                received=len(raw),
                            )
                        padded = raw + _pad_bytes(pad, length - len(raw))
                        _check_padded_round_trip(frame, padded, value, encoding, path)
                        writer.write_bytes(padded)
                case TerminatedFrame() as delimited:
                    _write_terminated(writer, delimited, raw, value, path)
                case None:
                    writer.write_bytes(raw)
        case ListType(element=element, count=count):
            if not isinstance(value, (list, tuple)):
                raise _wrong_type(path, "a list", value)
            items: list[Any] = list(cast(Any, value))
            match count:
                case CountTerminated() as terminated:
                    items = _terminated_items(terminated, items, path)
                case CountPrefix(prefix=prefix):
                    _write_prefix(writer, prefix, len(items), byte_order, path)
                case CountFixed(n=n):
                    if len(items) != n:
                        raise ValidationError(
                            "",
                            path=path,
                            expected=f"length {n}",
                            received=len(items),
                        )
                case CountRef(field=field_name):
                    expected = scope.values_dict.get(field_name)
                    if expected is not None:
                        expected = evaluate_int(
                            field_name,
                            scope,
                            path=path,
                            limits=writer.limits,
                            kind="count",
                            phase="encode",
                        )
                        if len(items) != expected:
                            raise ValidationError(
                                "",
                                path=path,
                                expected=f"length {expected}",
                                received=len(items),
                            )
                case CountComputed(expr=expr):
                    expected = evaluate_int(
                        expr,
                        scope,
                        path=path,
                        limits=writer.limits,
                        kind="count",
                        phase="encode",
                    )
                    if len(items) != expected:
                        raise ValidationError(
                            "",
                            path=path,
                            expected=f"length {expected}",
                            received=len(items),
                        )
                case CountGreedy():
                    pass
            if (
                type(element) is IntType
                and element.bits % 8 == 0
                and ints_in_range(items, *int_range(element))
                and writer.write_int_array(
                    items,
                    element.bits,
                    element.signed,
                    element.byte_order or byte_order,
                )
            ):
                return writer.tell_bits()
            for i, item in enumerate(items):
                if item is None:
                    raise EncodeError(
                        f"List element {path}[{i}] is None",
                        path=f"{path}[{i}]",
                    )
                encode_value(element, item, writer, byte_order, f"{path}[{i}]", scope)
        case ModelType() as t:
            return _encode_model_value(t, value, writer, byte_order, path, scope)
        case EnumType() as t:
            enum_raw = _enum_raw(t, value, path)
            check_int_range(t.underlying, enum_raw, path)
            writer.write_int(
                enum_raw,
                t.underlying.bits,
                t.underlying.signed,
                t.underlying.byte_order or byte_order,
            )
        case UnionType() as t:
            tagged_union = t.tagged_union
            if tagged_union is None:
                members = t.models
                variant = next(
                    (m for m in members if type(value) is m),
                    next((m for m in members if isinstance(value, m)), None),
                )
                if variant is None:
                    raise EncodeError(
                        f"Union value for {path} is a {type(value).__name__}, not "
                        + " or ".join(m.__name__ for m in members),
                        path=path,
                    )
                return _encode_variant(value, writer, variant, path, scope)
            discriminator = scope.values_dict.get(tagged_union.discriminator)
            variant = tagged_union.variants.get(discriminator)
            if variant is None:
                raise EncodeError(
                    f"No union variant for discriminator {discriminator!r}",
                    path=path,
                )
            if not isinstance(value, variant):
                raise EncodeError(
                    f"Union value for {path} is a {type(value).__name__}, "
                    f"not the {variant.__name__} selected by discriminator "
                    f"{discriminator!r}",
                    path=path,
                )
            return _encode_variant(value, writer, variant, path, scope)
        case ContextType():
            # Unreachable: context fields never reach encode_value --
            # the field loop skips them before any byte is written.
            raise EncodeError(f"Context field {path} has no wire value", path=path)
    return writer.tell_bits()


def _encode_variant(
    value: BinaryModel,
    writer: Writer,
    variant: type[BinaryModel],
    path: str,
    scope: EvalScope,
) -> int:
    """Encode one union member with its own class-level orders.

    A field-level ByteOrder marker is rejected on union fields at
    compile time. Fast path when the bit order agrees, to keep deeply
    nested unions within the recursion limit.
    """
    variant_order = config_of(variant).byte_order
    if config_of(variant).bit_order == writer.bit_order:
        encode_into(value, writer, variant_order, path, {}, context=scope.context)
        return writer.tell_bits()
    return _encode_nested_model(
        value, writer, variant_order, path, variant, scope.context
    )


def encode_into(
    instance: BinaryModel,
    writer: Writer,
    byte_order: ByteOrderName,
    path: str = "",
    offsets: dict[str, tuple[int, int]] | None = None,
    bit_offsets: dict[str, tuple[int, int]] | None = None,
    *,
    context: Mapping[str, Any] | None = None,
) -> dict[str, tuple[int, int]]:
    """Encode ``instance`` into ``writer``. Returns field byte offsets.

    When ``bit_offsets`` is given it is filled with the bit range
    (start, end) of each field, for layout introspection.
    ``context`` is the external context supplied to the entry point;
    it is passed down the nesting tree unchanged.
    """
    if writer.depth >= writer.limits.max_nesting_depth:
        raise EncodeError(
            "Maximum nesting depth exceeded",
            path=path or type(instance).__name__,
        )
    # Only the outermost call validates: it walks the whole tree,
    # so re-validating each nested model from its own encode_into
    # would be quadratic in the nesting depth. (A nested call's
    # writer depth is >= 1, including framed models, whose
    # sub-writer inherits the parent's depth.)
    outermost = writer.depth == 0
    writer.depth += 1
    try:
        if outermost:
            # Revalidate before any byte is written: models are
            # mutable, so an instance that was valid at construction
            # may not be valid now. A failed encode writes nothing.
            validate_model(
                instance,
                path=path or type(instance).__name__,
                phase="encode",
                offset=writer.tell(),
                context=context,
            )
        cls = type(instance)
        if config_of(cls).storage_bits is not None:
            return _encode_storage_model(
                instance, writer, byte_order, path, offsets, bit_offsets, context
            )
        return _encode_into_inner(
            instance, writer, byte_order, path, offsets, bit_offsets, context
        )
    finally:
        writer.depth -= 1


def _encode_storage_model(
    instance: Any,
    writer: Writer,
    byte_order: ByteOrderName,
    path: str = "",
    offsets: dict[str, tuple[int, int]] | None = None,
    bit_offsets: dict[str, tuple[int, int]] | None = None,
    context: Mapping[str, Any] | None = None,
) -> dict[str, tuple[int, int]]:
    """Encode a ``BitModel`` with storage.

    The fields pack with the model's bit order into a temporary
    writer -- one integer of the storage width -- and the storage
    bytes are then written to the parent writer. The storage byte
    order is the storage codec's own order, else the model's
    effective byte order: when the bit order's natural byte order
    disagrees with the storage byte order, the bytes are reversed
    (msb-first packing is big-endian by nature, lsb-first packing
    little-endian). A storage model is byte-aligned on entry (the
    write flushes any pending parent bits) and on exit (its storage
    is whole bytes). Field offsets are shifted from the temporary
    writer to the parent writer's position.
    """
    cls = cast("type[BinaryModel]", type(instance))
    storage_bits = config_of(cls).storage_bits
    assert storage_bits is not None
    bit_order = config_of(cls).bit_order
    sub = Writer(bit_order=bit_order, limits=writer.limits)
    sub.depth = writer.depth
    sub_offsets: dict[str, tuple[int, int]] = {}
    sub_bit_offsets: dict[str, tuple[int, int]] = {}
    _encode_into_inner(
        instance, sub, byte_order, path, sub_offsets, sub_bit_offsets, context
    )
    raw = sub.bytes()
    if len(raw) * 8 != storage_bits:
        raise EncodeError(
            f"BitModel {cls.__name__} packed to {len(raw) * 8} bits, "
            f"but storage is {storage_bits} bits",
            path=path or cls.__name__,
        )
    storage_order = config_of(cls).storage_order or byte_order
    if (bit_order == "msb") != (storage_order == "big"):
        raw = raw[::-1]
    writer.flush_bits()
    base = len(writer.data)
    writer.write_bytes(raw)
    result: dict[str, tuple[int, int]] = {
        name: (s + base, e + base) for name, (s, e) in sub_offsets.items()
    }
    if offsets is not None:
        offsets.update(result)
    if bit_offsets is not None:
        bit_offsets.update(
            {
                name: (s + base * 8, e + base * 8)
                for name, (s, e) in sub_bit_offsets.items()
            }
        )
    return offsets if offsets is not None else result


def _encode_into_inner(
    instance: BinaryModel,
    writer: Writer,
    byte_order: ByteOrderName,
    path: str = "",
    offsets: dict[str, tuple[int, int]] | None = None,
    bit_offsets: dict[str, tuple[int, int]] | None = None,
    context: Mapping[str, Any] | None = None,
) -> dict[str, tuple[int, int]]:
    info = class_info(type(instance))
    specs = info.specs
    specs_by_name = info.by_name
    values = {name: getattr(instance, name) for name in info.value_names}
    bit_packed = info.bit_packed.get(writer.bit_order)
    if bit_packed is None:
        bit_packed = info.bit_packed[writer.bit_order] = tuple(
            starts_bit_packed(spec.btype, writer.bit_order) for spec in specs
        )
    scope = EvalScope(values, context if context is not None else {})
    if offsets is None:
        offsets = {}
    checksum_placeholders: list[tuple[FieldSpec, int, int]] = []
    offset_placeholders: list[tuple[FieldSpec, int, int]] = []

    def _record(
        name: str, start: int, bit_start: int, bit_end: int | None = None
    ) -> None:
        offsets[name] = (start, writer.tell())
        if bit_offsets is not None:
            # bit_end is the position before any exit-flush padding
            # (a nested model with a different bit order); when it
            # is not given, the current position is the end.
            bit_offsets[name] = (
                bit_start,
                bit_end if bit_end is not None else writer.tell_bits(),
            )

    for spec, packed in zip(specs, bit_packed, strict=True):
        field_path = f"{path}.{spec.name}" if path else spec.name
        if spec.is_context:
            # Zero bytes on the wire; the value lives on the
            # instance and in the scope for expressions to read.
            continue
        if spec.when is not None and not spec.when.matches(scope, phase="encode"):
            continue
        if spec.align is not None:
            alignment = spec.align.alignment
            if not isinstance(alignment, int):
                alignment = evaluate_int(
                    alignment,
                    scope,
                    path=field_path,
                    limits=writer.limits,
                    kind="alignment",
                    phase="encode",
                )
            writer.align(alignment)
        start = writer.tell()
        bit_start = writer.tell_bits()
        # The field's true start is after any alignment flush the
        # field itself performs: a byte-aligned field after bit
        # fields starts at the next byte, not mid-byte, and a nested
        # model with a different bit order starts after its entry
        # flush. (A bit-packed field starts at the current position.)
        if not packed:
            bit_start = (bit_start + 7) // 8 * 8

        if spec.padding is not None:
            writer.write_bytes(b"\x00" * spec.padding.length)
            _record(spec.name, start, bit_start)
            continue
        if spec.checksum is not None:
            size = spec.fixed_size or 4
            placeholder_pos = writer.tell()
            writer.write_bytes(b"\x00" * size)
            _record(spec.name, start, bit_start)
            checksum_placeholders.append((spec, placeholder_pos, size))
            continue
        if spec.offset is not None:
            # The target's position is not known until it is encoded,
            # so write a placeholder and patch it after the loop.
            btype = unwrap(spec.btype)
            assert isinstance(btype, IntType)
            size = spec.fixed_size or (btype.bits // 8)
            placeholder_pos = writer.tell()
            writer.write_bytes(b"\x00" * size)
            _record(spec.name, start, bit_start)
            offset_placeholders.append((spec, placeholder_pos, size))
            continue
        if (derived_from := spec.length_of or spec.count_of) is not None:
            target_name = derived_from.field
            target_spec = specs_by_name.get(target_name)
            target_value = values.get(target_name)
            derived = derived_length(
                target_value, target_spec.btype if target_spec is not None else None
            )
            # Derived values live in the local map only; the instance is
            # never mutated by encoding.
            values[spec.name] = derived
            btype = unwrap(spec.btype)
            if isinstance(btype, IntType):
                check_int_range(btype, derived, field_path)
                writer.write_int(
                    derived,
                    btype.bits,
                    btype.signed,
                    btype.byte_order or byte_order,
                )
            else:
                raise EncodeError(
                    f"Derived length field {field_path} needs an integer type",
                    path=field_path,
                )
            _record(spec.name, start, bit_start)
            continue

        value = values.get(spec.name)
        if spec.const is not None:
            # A constant field always writes its constant, whatever the
            # instance holds.
            value = spec.const.value
        if value is None:
            raise EncodeError(f"Field {field_path} is None", path=field_path)
        # Field constraints were checked by validate_model before any
        # byte was written (a constant's stored value equals it).
        bit_end = encode_value(spec.btype, value, writer, byte_order, field_path, scope)
        _record(spec.name, start, bit_start, bit_end)

    # Patch offsets now that every target field is encoded. Offsets are
    # patched before checksums so a checksum covering an offset field
    # digests the final value. Flush any pending bits first so the
    # target positions recorded in `offsets` are byte positions --
    # but only when there is something to patch: an unconditional
    # flush would end a no-storage nested bit model at a byte
    # boundary instead of its bit position, breaking contiguous
    # same-order packing with the parent.
    if offset_placeholders:
        writer.flush_bits()
    data = writer.data
    for spec, pos, size in offset_placeholders:
        assert spec.offset is not None
        btype = unwrap(spec.btype)
        assert isinstance(btype, IntType)
        target_name = resolve_offset_target(spec, specs)
        target_start, _ = offsets[target_name]
        if isinstance(spec.offset.target, str):
            if spec.offset.base == "self":
                own_start, _ = offsets[spec.name]
                value = target_start - own_start
            else:
                value = target_start
        else:
            # A computed offset: the expression is the source of
            # truth, and it must agree with where the target
            # actually landed.
            value = evaluate_int(
                spec.offset.target,
                scope,
                path=spec.name,
                limits=writer.limits,
                kind="offset",
                phase="encode",
            )
            if value != target_start:
                raise ValidationError(
                    "",
                    path=spec.name,
                    expected=f"offset {target_start}",
                    received=value,
                )
        check_int_range(btype, value, spec.name)
        order = btype.byte_order or byte_order
        data[pos : pos + size] = value.to_bytes(size, order, signed=False)
        values[spec.name] = value

    # Patch checksums now that all target fields are encoded. Flush any
    # pending bits first so the digest is computed over complete bytes
    # and written at the recorded placeholder position -- but only
    # when there is something to patch (see the offset patch above).
    if checksum_placeholders:
        writer.flush_bits()
    data = writer.data
    for spec, pos, size in checksum_placeholders:
        assert spec.checksum is not None
        parts = b"".join(
            data[s:e] for name in spec.checksum.fields for (s, e) in [offsets[name]]
        )
        digest = spec.checksum.algorithm(parts)
        btype = unwrap(spec.btype)
        assert isinstance(btype, IntType)
        order = btype.byte_order or byte_order
        digest_bytes = digest.to_bytes(size, order, signed=False)
        data[pos : pos + size] = digest_bytes
        values[spec.name] = digest
    return offsets


__all__ = ["encode_into", "encode_value"]
