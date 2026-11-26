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

import math
from typing import Any, Literal, cast

from ..errors import EncodeError, ValidationError
from ..types import IntegerCodec
from .btype import (
    BinaryType,
    BitType,
    BoolType,
    BytesType,
    CodecType,
    ConstrainedType,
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
    NullTerminatedFrame,
    PrefixedFrame,
    SizedFrame,
    StrType,
    UnionType,
    VarIntType,
    unwrap,
)
from .buffer import Writer
from .compiler import prefix_spec
from .spec import FieldSpec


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


def check_constraints(spec: FieldSpec, value: Any, path: str) -> None:
    for constraint in spec.constraints:
        _check_one_constraint(constraint, value, path)


def int_range(btype: IntType) -> tuple[int, int]:
    if btype.signed:
        return -(1 << (btype.bits - 1)), (1 << (btype.bits - 1)) - 1
    return 0, (1 << btype.bits) - 1


def _range_error(value: Any, path: str, lo: int, hi: int) -> None:
    raise ValidationError(
        "",
        path=path,
        expected=f"integer between {lo} and {hi}",
        received=value,
    )


def check_int_range(btype: IntType, value: Any, path: str) -> None:
    lo, hi = int_range(btype)
    if not (lo <= value <= hi):
        _range_error(value, path, lo, hi)


def check_bit_range(btype: BitType, value: Any, path: str) -> None:
    if btype.signed:
        lo, hi = -(1 << (btype.width - 1)), (1 << (btype.width - 1)) - 1
    else:
        lo, hi = 0, (1 << btype.width) - 1
    if not (lo <= value <= hi):
        _range_error(value, path, lo, hi)


def check_varint_range(btype: VarIntType, value: Any, path: str) -> None:
    if btype.zigzag and btype.bits is not None:
        lo, hi = -(1 << (btype.bits - 1)), (1 << (btype.bits - 1)) - 1
        if not (lo <= value <= hi):
            _range_error(value, path, lo, hi)
    elif btype.kind == "uleb128" and not btype.zigzag and value < 0:
        # Plain ULEB128 is unsigned and arbitrary precision: any
        # non-negative integer is valid, negatives are not.
        raise ValidationError(
            "",
            path=path,
            expected="a non-negative integer",
            received=value,
        )
    # Plain SLEB128 is signed and arbitrary precision: any int is valid.


_FLOAT_MAX = {16: 65504.0, 32: 3.4028234663852886e38}


def check_float_range(btype: FloatType, value: Any, path: str) -> None:
    bits = btype.bits
    if bits == 64:
        return
    try:
        as_float = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValidationError(
            "",
            path=path,
            expected=f"a finite float that fits in {bits} bits",
            received=value,
        ) from exc
    if math.isfinite(as_float) and abs(as_float) > _FLOAT_MAX[bits]:
        raise ValidationError(
            "",
            path=path,
            expected=f"a finite float that fits in {bits} bits",
            received=value,
        )


def _wrong_type(path: str, expected: str, value: Any) -> ValidationError:
    return ValidationError("", path=path, expected=expected, received=value)


def derived_length(target_value: Any, target_btype: BinaryType | None) -> int:
    if isinstance(target_value, (bytes, bytearray)):
        return len(target_value)
    if isinstance(target_value, str):
        encoding = "utf-8"
        if target_btype is not None:
            unwrapped = unwrap(target_btype)
            if isinstance(unwrapped, StrType):
                encoding = unwrapped.encoding
        return len(target_value.encode(encoding))
    if isinstance(target_value, (list, tuple)):
        return len(cast(Any, target_value))
    if target_value is None:
        return 0
    # Nested model: encoded size.
    if hasattr(target_value, "encoded_size"):
        return int(target_value.encoded_size())
    return int(target_value) if isinstance(target_value, int) else len(target_value)  # type: ignore[arg-type]


def _write_prefix(
    writer: Writer,
    prefix_type: Any,
    length: int,
    byte_order: str,
    path: str,
) -> None:
    """Write a length/count prefix using its declared integer/varint type."""
    codec = prefix_spec(prefix_type)
    if isinstance(codec, IntegerCodec):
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


def _encode_model_value(
    btype: ModelType,
    value: Any,
    writer: Writer,
    byte_order: str,
    path: str,
    values: dict[str, Any],
) -> None:
    """Encode a nested model value, honoring a Prefixed/Sized/Fixed frame.

    A bounded model is encoded to a temporary writer first, so its
    length is known before the frame is written; an unframed model
    encodes directly into the writer.
    """
    if not isinstance(value, btype.cls):
        raise _wrong_type(path, btype.cls.__name__, value)
    order = btype.byte_order or byte_order
    if btype.frame is None:
        encode_into(value, writer, order, path, {})
        return
    sub_writer = Writer(bit_order=writer.bit_order, limits=writer.limits)
    sub_writer.depth = writer.depth
    encode_into(value, sub_writer, order, path, {})
    raw = bytes(sub_writer.data)
    match btype.frame:
        case PrefixedFrame(prefix=prefix):
            _write_prefix(writer, prefix, len(raw), byte_order, path)
            writer.write_bytes(raw)
        case FixedFrame(length=length):
            if len(raw) != length:
                raise ValidationError(
                    "",
                    path=path,
                    expected=f"length {length}",
                    received=len(raw),
                )
            writer.write_bytes(raw)
        case SizedFrame(field=field_name):
            expected_len = values.get(field_name)
            if expected_len is not None and len(raw) != expected_len:
                raise ValidationError(
                    "",
                    path=path,
                    expected=f"length {expected_len}",
                    received=len(raw),
                )
            writer.write_bytes(raw)
        case NullTerminatedFrame():
            # Unreachable: the compiler rejects NullTerminated on models.
            raise EncodeError(f"Unsupported model frame for {path}", path=path)


def encode_value(
    btype: BinaryType,
    value: Any,
    writer: Writer,
    byte_order: str,
    path: str,
    values: dict[str, Any],
) -> None:
    """Encode one value of the given binary type.

    The single encoding dispatch, used for fields, list elements, and
    codec storages alike. ``values`` is the enclosing model's decoded
    (or constructed) field values, which ``Sized`` frames, list counts,
    and union discriminators resolve against -- elements and storages
    receive the same map as fields, so a ``Sized`` storage inside a
    list element resolves exactly like a ``Sized`` field.
    """
    if value is None:
        # A present field with no value is an error, not an omission.
        # (Conditional-absent fields never reach this function: the
        # encoder skips them before encode_value is called.)
        raise EncodeError(f"Field {path} is None", path=path)
    if isinstance(btype, ConstrainedType):
        for constraint in btype.constraints:
            _check_one_constraint(constraint, value, path)
        encode_value(btype.inner, value, writer, byte_order, path, values)
        return
    match btype:
        case CodecType(codec=codec, storage=storage):
            codec_obj = codec if not isinstance(codec, type) else codec()
            try:
                storage_value = codec_obj.encode(value)
            except Exception as exc:
                raise EncodeError(
                    f"Codec for {path} failed to encode {value!r}: {exc}",
                    path=path,
                ) from exc
            encode_value(storage, storage_value, writer, byte_order, path, values)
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
                writer.write_float(float(value), t.bits, t.byte_order or byte_order)
            except ValueError as exc:
                raise EncodeError(str(exc), path=path) from exc
        case BoolType():
            if type(value) is not bool:
                raise _wrong_type(path, "a bool", value)
            writer.write_bytes(b"\x01" if value else b"\x00")
        case BitType() as t:
            if t.is_bool:
                if type(value) is not bool:
                    raise _wrong_type(path, "a bool", value)
                writer.write_bits(1 if value else 0, t.width)
            else:
                if type(value) is not int:
                    raise _wrong_type(path, "an integer", value)
                check_bit_range(t, value, path)
                writer.write_bits(value, t.width)
        case BytesType(frame=frame):
            if not isinstance(value, (bytes, bytearray)):
                raise _wrong_type(path, "bytes", value)
            raw = bytes(value)
            match frame:
                case PrefixedFrame(prefix=prefix):
                    _write_prefix(writer, prefix, len(raw), byte_order, path)
                    writer.write_bytes(raw)
                case FixedFrame(length=length):
                    if len(raw) > length:
                        raise ValidationError(
                            "",
                            path=path,
                            expected=f"length at most {length}",
                            received=len(raw),
                        )
                    writer.write_bytes(raw + b"\x00" * (length - len(raw)))
                case SizedFrame(field=field_name):
                    expected_len = values.get(field_name)
                    if expected_len is not None and len(raw) != expected_len:
                        raise ValidationError(
                            "",
                            path=path,
                            expected=f"length {expected_len}",
                            received=len(raw),
                        )
                    writer.write_bytes(raw)
                case None:
                    writer.write_bytes(raw)
                case NullTerminatedFrame():
                    # Unreachable: the compiler rejects NullTerminated
                    # on bytes.
                    raise EncodeError(f"Unsupported bytes frame for {path}", path=path)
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
                case FixedFrame(length=length):
                    if len(raw) > length:
                        raise ValidationError(
                            "",
                            path=path,
                            expected=f"length at most {length}",
                            received=len(raw),
                        )
                    writer.write_bytes(raw + b"\x00" * (length - len(raw)))
                case NullTerminatedFrame():
                    if b"\x00" in raw:
                        raise ValidationError(
                            "",
                            path=path,
                            expected="a string without NUL bytes",
                            received=value,
                        )
                    writer.write_bytes(raw + b"\x00")
                case SizedFrame(field=field_name):
                    expected_len = values.get(field_name)
                    if expected_len is not None and len(raw) != expected_len:
                        raise ValidationError(
                            "",
                            path=path,
                            expected=f"length {expected_len}",
                            received=len(raw),
                        )
                    writer.write_bytes(raw)
                case None:
                    raise EncodeError(
                        f"String field {path} needs a length mechanism",
                        path=path,
                    )
        case ListType(element=element, count=count):
            if not isinstance(value, (list, tuple)):
                raise _wrong_type(path, "a list", value)
            items: list[Any] = list(cast(Any, value))
            match count:
                case CountTerminated(sentinel=sentinel):
                    # A value sentinel is appended when the list does not
                    # already end with it; a predicate sentinel cannot be
                    # synthesized, so the list must already end with one.
                    if not callable(sentinel) and (not items or items[-1] != sentinel):
                        items.append(sentinel)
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
                    expected = values.get(field_name)
                    if expected is not None and len(items) != expected:
                        raise ValidationError(
                            "",
                            path=path,
                            expected=f"length {expected}",
                            received=len(items),
                        )
                case CountGreedy():
                    pass
            for i, item in enumerate(items):
                if item is None:
                    raise EncodeError(
                        f"List element {path}[{i}] is None",
                        path=f"{path}[{i}]",
                    )
                encode_value(element, item, writer, byte_order, f"{path}[{i}]", values)
        case ModelType() as t:
            _encode_model_value(t, value, writer, byte_order, path, values)
        case EnumType() as t:
            raw = _enum_raw(t, value, path)
            check_int_range(t.underlying, raw, path)
            writer.write_int(
                raw,
                t.underlying.bits,
                t.underlying.signed,
                t.underlying.byte_order or byte_order,
            )
        case UnionType() as t:
            discriminator = values.get(t.tagged_union.discriminator)
            variant = t.tagged_union.variants.get(discriminator)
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
            encode_into(value, writer, byte_order, path, {})


def encode_into(
    instance: Any,
    writer: Writer,
    byte_order: str,
    path: str = "",
    offsets: dict[str, tuple[int, int]] | None = None,
    bit_offsets: dict[str, tuple[int, int]] | None = None,
) -> dict[str, tuple[int, int]]:
    """Encode ``instance`` into ``writer``. Returns field byte offsets.

    When ``bit_offsets`` is given it is filled with the bit range
    (start, end) of each field, for layout introspection.
    """
    if writer.depth >= writer.limits.max_nesting_depth:
        raise EncodeError(
            "Maximum nesting depth exceeded",
            path=path or type(instance).__name__,
        )
    writer.depth += 1
    try:
        return _encode_into_inner(
            instance, writer, byte_order, path, offsets, bit_offsets
        )
    finally:
        writer.depth -= 1


def _encode_into_inner(
    instance: Any,
    writer: Writer,
    byte_order: str,
    path: str = "",
    offsets: dict[str, tuple[int, int]] | None = None,
    bit_offsets: dict[str, tuple[int, int]] | None = None,
) -> dict[str, tuple[int, int]]:
    specs = instance.__class__._binal_specs()  # type: ignore[attr-defined]
    specs_by_name = {s.name: s for s in specs}
    values: dict[str, Any] = {}
    for spec in specs:
        values[spec.name] = getattr(instance, spec.name, None)
    if offsets is None:
        offsets = {}
    checksum_placeholders: list[tuple[FieldSpec, int, int]] = []
    offset_placeholders: list[tuple[FieldSpec, int, int]] = []

    def _record(name: str, start: int, bit_start: int) -> None:
        offsets[name] = (start, writer.tell())
        if bit_offsets is not None:
            bit_offsets[name] = (bit_start, writer.tell_bits())

    for spec in specs:
        field_path = f"{path}.{spec.name}" if path else spec.name
        if spec.when is not None and not spec.when.matches(values):
            continue
        if spec.align is not None:
            writer.align(spec.align.alignment)
        start = writer.tell()
        bit_start = writer.tell_bits()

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
        if spec.length_of is not None or spec.count_of is not None:
            target_name = (
                spec.length_of.field if spec.length_of else spec.count_of.field
            )  # type: ignore[union-attr]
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
        check_constraints(spec, value, field_path)
        encode_value(spec.btype, value, writer, byte_order, field_path, values)
        _record(spec.name, start, bit_start)

    # Patch offsets now that every target field is encoded. Offsets are
    # patched before checksums so a checksum covering an offset field
    # digests the final value. Flush any pending bits first so the
    # target positions recorded in `offsets` are byte positions.
    writer.flush_bits()
    data = writer.data
    for spec, pos, size in offset_placeholders:
        assert spec.offset is not None
        btype = unwrap(spec.btype)
        assert isinstance(btype, IntType)
        target_start, _ = offsets[spec.offset.target]
        if spec.offset.base == "self":
            own_start, _ = offsets[spec.name]
            value = target_start - own_start
        else:
            value = target_start
        check_int_range(btype, value, spec.name)
        order = btype.byte_order or byte_order
        data[pos : pos + size] = int(value).to_bytes(
            size, cast(Literal["big", "little"], order), signed=False
        )
        values[spec.name] = value

    # Patch checksums now that all target fields are encoded. Flush any
    # pending bits first so the digest is computed over complete bytes
    # and written at the recorded placeholder position.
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
        digest_bytes = int(digest).to_bytes(
            size, cast(Literal["big", "little"], order), signed=False
        )
        data[pos : pos + size] = digest_bytes
        values[spec.name] = digest
    return offsets


__all__ = ["encode_into", "encode_value"]
