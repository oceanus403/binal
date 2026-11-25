"""Encoding: Python objects -> binary.

Encoding is pure: it never mutates the instance. Derived values (lengths,
counts, checksums) are computed into a local map, so an instance compares
equal before and after encoding and a failed encode leaves it untouched.
"""

from __future__ import annotations

import math
from typing import Any, Literal, cast

from ..errors import BinalError, EncodeError, ValidationError
from ..types import IntegerCodec
from .buffer import Writer
from .compiler import FieldSpec, effective_byte_order, prefix_spec


def check_constraints(spec: FieldSpec, value: Any, path: str) -> None:
    for constraint in spec.constraints:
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


def int_range(spec: FieldSpec) -> tuple[int, int]:
    bits = spec.int_spec.bits if spec.int_spec else 8  # type: ignore[union-attr]
    signed = spec.int_spec.signed if spec.int_spec else False  # type: ignore[union-attr]
    if signed:
        return -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    return 0, (1 << bits) - 1


def _range_error(spec: FieldSpec, value: Any, path: str, lo: int, hi: int) -> None:
    raise ValidationError(
        "",
        path=path,
        expected=f"integer between {lo} and {hi}",
        received=value,
    )


def checkint_range(spec: FieldSpec, value: Any, path: str) -> None:
    if spec.int_spec is None:
        return
    lo, hi = int_range(spec)
    if not (lo <= value <= hi):
        _range_error(spec, value, path, lo, hi)


def check_bit_range(spec: FieldSpec, value: Any, path: str) -> None:
    width = spec.bits.width if spec.bits else 1
    signed = spec.bits.signed if spec.bits else False
    if signed:
        lo, hi = -(1 << (width - 1)), (1 << (width - 1)) - 1
    else:
        lo, hi = 0, (1 << width) - 1
    if not (lo <= value <= hi):
        _range_error(spec, value, path, lo, hi)


def check_varint_range(spec: FieldSpec, value: Any, path: str) -> None:
    if spec.varint_spec is None:
        return
    bits = spec.varint_spec.bits
    if spec.varint_spec.zigzag and bits is not None:
        lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
        if not (lo <= value <= hi):
            _range_error(spec, value, path, lo, hi)
    elif (
        spec.varint_spec.kind == "uleb128" and not spec.varint_spec.zigzag and value < 0
    ):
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


def check_float_range(spec: FieldSpec, value: Any, path: str) -> None:
    if spec.float_spec is None:
        return
    bits = spec.float_spec.bits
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


def derived_length(target_value: Any, target_spec: FieldSpec | None) -> int:
    if isinstance(target_value, (bytes, bytearray)):
        return len(target_value)
    if isinstance(target_value, str):
        encoding = "utf-8"
        if target_spec is not None:
            if target_spec.fixed is not None and target_spec.fixed.encoding:
                encoding = target_spec.fixed.encoding
            elif target_spec.prefixed is not None and target_spec.prefixed.encoding:
                encoding = target_spec.prefixed.encoding
            elif target_spec.null_terminated is not None:
                encoding = target_spec.null_terminated.encoding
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


def _encode_storage(
    value: Any,
    storage_spec: FieldSpec,
    writer: Writer,
    byte_order: str,
    path: str,
    offsets: dict[str, tuple[int, int]],
    specs_by_name: dict[str, FieldSpec],
    values: dict[str, Any],
) -> None:
    """Encode a storage value (for codecs) using a storage spec."""
    try:
        if storage_spec.kind in ("bytes", "str"):
            _encode_field(
                storage_spec,
                value,
                writer,
                byte_order,
                path,
                offsets,
                specs_by_name,
                values,
            )
            return
        if storage_spec.kind == "model" and storage_spec.nested is not None:
            if not isinstance(value, storage_spec.nested):
                raise _wrong_type(path, storage_spec.nested.__name__, value)
            _encode_model(storage_spec, value, writer, byte_order, path, {})
            return
        if storage_spec.int_spec is not None:
            if type(value) is not int:
                raise _wrong_type(path, "an integer", value)
            checkint_range(storage_spec, value, path)
            writer.write_int(
                value,
                storage_spec.int_spec.bits,
                storage_spec.int_spec.signed,
                effective_byte_order(storage_spec, byte_order),
            )
            return
        if storage_spec.float_spec is not None:
            if type(value) is bool or not isinstance(value, (int, float)):
                raise _wrong_type(path, "a float", value)
            check_float_range(storage_spec, value, path)
            writer.write_float(
                float(value),
                storage_spec.float_spec.bits,
                effective_byte_order(storage_spec, byte_order),
            )
            return
    except BinalError:
        raise
    except Exception as exc:
        raise EncodeError(
            f"Cannot encode storage value for {path}: {exc}", path=path
        ) from exc
    raise EncodeError(f"Unsupported codec storage type for {path}", path=path)


def _encode_element(
    value: Any,
    elem_spec: FieldSpec,
    writer: Writer,
    byte_order: str,
    path: str,
) -> None:
    if value is None:
        raise EncodeError(f"List element {path} is None", path=path)
    check_constraints(elem_spec, value, path)
    if elem_spec.kind == "codec" and elem_spec.codec is not None:
        codec = (
            elem_spec.codec
            if not isinstance(elem_spec.codec, type)
            else elem_spec.codec()
        )
        try:
            storage_value = codec.encode(value)
        except Exception as exc:
            raise EncodeError(
                f"Codec for {path} failed to encode {value!r}: {exc}", path=path
            ) from exc
        storage_spec = elem_spec.codec_storage_spec
        if storage_spec is None:
            raise EncodeError(f"Codec for {path} has no storage type", path=path)
        _encode_storage(
            storage_value, storage_spec, writer, byte_order, path, {}, {}, {}
        )
        return
    if elem_spec.kind == "model" and elem_spec.nested is not None:
        if not isinstance(value, elem_spec.nested):
            raise _wrong_type(path, elem_spec.nested.__name__, value)
        _encode_model(elem_spec, value, writer, byte_order, path, {})
        return
    if elem_spec.kind == "enum" and elem_spec.enum_type is not None:
        raw = _enum_raw(elem_spec, value, path)
        underlying = elem_spec.int_spec or IntegerCodec(bits=8, signed=False)
        checkint_range(elem_spec, raw, path)
        writer.write_int(
            raw,
            underlying.bits,
            underlying.signed,
            effective_byte_order(elem_spec, byte_order),
        )
        return
    if elem_spec.kind == "varint" and elem_spec.varint_spec is not None:
        if type(value) is not int:
            raise _wrong_type(path, "an integer", value)
        check_varint_range(elem_spec, value, path)
        writer.write_varint(
            value,
            elem_spec.varint_spec.kind,
            elem_spec.varint_spec.zigzag,
            bits=elem_spec.varint_spec.bits,
        )
        return
    if elem_spec.int_spec is not None:
        if type(value) is not int:
            raise _wrong_type(path, "an integer", value)
        checkint_range(elem_spec, value, path)
        writer.write_int(
            value,
            elem_spec.int_spec.bits,
            elem_spec.int_spec.signed,
            effective_byte_order(elem_spec, byte_order),
        )
        return
    if elem_spec.float_spec is not None:
        if type(value) is bool or not isinstance(value, (int, float)):
            raise _wrong_type(path, "a float", value)
        check_float_range(elem_spec, value, path)
        writer.write_float(
            float(value),
            elem_spec.float_spec.bits,
            effective_byte_order(elem_spec, byte_order),
        )
        return
    if elem_spec.kind == "bool":
        if type(value) is not bool:
            raise _wrong_type(path, "a bool", value)
        writer.write_bytes(b"\x01" if value else b"\x00")
        return
    if elem_spec.kind == "bit":
        width = elem_spec.bits.width if elem_spec.bits else 1
        if elem_spec.origin is bool:
            if type(value) is not bool:
                raise _wrong_type(path, "a bool", value)
            writer.write_bits(1 if value else 0, width)
        else:
            if type(value) is not int:
                raise _wrong_type(path, "an integer", value)
            check_bit_range(elem_spec, value, path)
            writer.write_bits(value, width)
        return
    if elem_spec.kind == "bytes":
        if not isinstance(value, (bytes, bytearray)):
            raise _wrong_type(path, "bytes", value)
        raw = bytes(value)
        if elem_spec.prefixed is not None:
            _write_prefix(
                writer, elem_spec.prefixed.prefix_type, len(raw), byte_order, path
            )
            writer.write_bytes(raw)
        elif elem_spec.fixed is not None:
            if len(raw) > elem_spec.fixed.length:
                raise ValidationError(
                    "",
                    path=path,
                    expected=f"length at most {elem_spec.fixed.length}",
                    received=len(raw),
                )
            writer.write_bytes(raw + b"\x00" * (elem_spec.fixed.length - len(raw)))
        else:
            raise EncodeError(f"Unsupported bytes array element for {path}", path=path)
        return
    if elem_spec.kind == "str":
        if type(value) is not str:
            raise _wrong_type(path, "a str", value)
        encoding = (
            (elem_spec.fixed.encoding if elem_spec.fixed else None)
            or (elem_spec.prefixed.encoding if elem_spec.prefixed else None)
            or (
                elem_spec.null_terminated.encoding
                if elem_spec.null_terminated
                else None
            )
            or "utf-8"
        )
        try:
            raw = value.encode(encoding)
        except (UnicodeError, LookupError) as exc:
            raise EncodeError(
                f"Cannot encode string for {path} with {encoding}: {exc}", path=path
            ) from exc
        if elem_spec.prefixed is not None:
            _write_prefix(
                writer, elem_spec.prefixed.prefix_type, len(raw), byte_order, path
            )
            writer.write_bytes(raw)
        elif elem_spec.fixed is not None:
            if len(raw) > elem_spec.fixed.length:
                raise ValidationError(
                    "",
                    path=path,
                    expected=f"length at most {elem_spec.fixed.length}",
                    received=len(raw),
                )
            writer.write_bytes(raw + b"\x00" * (elem_spec.fixed.length - len(raw)))
        elif elem_spec.null_terminated is not None:
            if b"\x00" in raw:
                raise ValidationError(
                    "",
                    path=path,
                    expected="a string without NUL bytes",
                    received=value,
                )
            writer.write_bytes(raw + b"\x00")
        else:
            raise EncodeError(f"Unsupported str array element for {path}", path=path)
        return
    raise EncodeError(f"Unsupported array element type for {path}", path=path)


def _enum_raw(spec: FieldSpec, value: Any, path: str) -> int:
    """Resolve an enum field value to its underlying integer.

    Members of the declared enum are accepted, as are raw integers in
    range -- decode with ``on_unknown="keep"`` produces raw ints, and
    those must round-trip. Members of a different enum are rejected.
    """
    if isinstance(value, spec.enum_type):
        return int(value.value)
    if type(value) is int:
        return value
    raise _wrong_type(path, f"a {spec.enum_type.__name__} member or integer", value)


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

        if spec.magic is not None:
            writer.write_bytes(spec.magic.value)
            _record(spec.name, start, bit_start)
            continue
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
            assert spec.int_spec is not None
            size = spec.fixed_size or (spec.int_spec.bits // 8)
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
            derived = derived_length(target_value, target_spec)
            # Derived values live in the local map only; the instance is
            # never mutated by encoding.
            values[spec.name] = derived
            if spec.int_spec is not None:
                checkint_range(spec, derived, field_path)
                writer.write_int(
                    derived,
                    spec.int_spec.bits,
                    spec.int_spec.signed,
                    effective_byte_order(spec, byte_order),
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
        _encode_field(
            spec,
            value,
            writer,
            byte_order,
            field_path,
            offsets,
            specs_by_name,
            values,
        )
        _record(spec.name, start, bit_start)

    # Patch offsets now that every target field is encoded. Offsets are
    # patched before checksums so a checksum covering an offset field
    # digests the final value. Flush any pending bits first so the
    # target positions recorded in `offsets` are byte positions.
    writer.flush_bits()
    data = writer.data
    for spec, pos, size in offset_placeholders:
        assert spec.offset is not None
        assert spec.int_spec is not None
        target_start, _ = offsets[spec.offset.target]
        if spec.offset.base == "self":
            own_start, _ = offsets[spec.name]
            value = target_start - own_start
        else:
            value = target_start
        checkint_range(spec, value, spec.name)
        order = effective_byte_order(spec, byte_order)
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
        order = effective_byte_order(spec, byte_order)
        digest_bytes = int(digest).to_bytes(
            size, cast(Literal["big", "little"], order), signed=False
        )
        data[pos : pos + size] = digest_bytes
        values[spec.name] = digest
    return offsets


def _encode_model(
    spec: FieldSpec,
    value: Any,
    writer: Writer,
    byte_order: str,
    path: str,
    values: dict[str, Any],
) -> None:
    """Encode a nested model field, honoring a Prefixed/Sized/Fixed frame.

    A bounded model is encoded to a temporary writer first, so its
    length is known before the frame is written; an unframed model
    encodes directly into the writer.
    """
    if spec.prefixed is None and spec.sized is None and spec.fixed is None:
        encode_into(value, writer, effective_byte_order(spec, byte_order), path, {})
        return
    sub_writer = Writer(bit_order=writer.bit_order, limits=writer.limits)
    sub_writer.depth = writer.depth
    encode_into(value, sub_writer, effective_byte_order(spec, byte_order), path, {})
    raw = bytes(sub_writer.data)
    if spec.prefixed is not None:
        _write_prefix(writer, spec.prefixed.prefix_type, len(raw), byte_order, path)
        writer.write_bytes(raw)
    elif spec.fixed is not None:
        if len(raw) != spec.fixed.length:
            raise ValidationError(
                "",
                path=path,
                expected=f"length {spec.fixed.length}",
                received=len(raw),
            )
        writer.write_bytes(raw)
    else:  # Sized
        expected_len = values.get(spec.sized.field)  # type: ignore[union-attr]
        if expected_len is not None and len(raw) != expected_len:
            raise ValidationError(
                "",
                path=path,
                expected=f"length {expected_len}",
                received=len(raw),
            )
        writer.write_bytes(raw)


def _encode_field(
    spec: FieldSpec,
    value: Any,
    writer: Writer,
    byte_order: str,
    path: str,
    offsets: dict[str, tuple[int, int]],
    specs_by_name: dict[str, FieldSpec],
    values: dict[str, Any],
) -> None:
    if value is None:
        # A present field with no value is an error, not an omission.
        # (Conditional-absent fields never reach this function: the
        # encoder skips them before _encode_field is called.)
        raise EncodeError(f"Field {path} is None", path=path)
    check_constraints(spec, value, path)

    # Custom codec.
    if spec.codec is not None:
        codec = spec.codec if not isinstance(spec.codec, type) else spec.codec()
        try:
            storage_value = codec.encode(value)
        except Exception as exc:
            raise EncodeError(
                f"Codec for {path} failed to encode {value!r}: {exc}", path=path
            ) from exc
        storage_spec = spec.codec_storage_spec
        if storage_spec is None:
            raise EncodeError(f"Codec for {path} has no storage type", path=path)
        _encode_storage(
            storage_value,
            storage_spec,
            writer,
            byte_order,
            path,
            offsets,
            specs_by_name,
            values,
        )
        return

    if spec.kind == "int" and spec.int_spec is not None:
        if type(value) is not int:
            raise _wrong_type(path, "an integer", value)
        checkint_range(spec, value, path)
        writer.write_int(
            value,
            spec.int_spec.bits,
            spec.int_spec.signed,
            effective_byte_order(spec, byte_order),
        )
        return
    if spec.kind == "varint" and spec.varint_spec is not None:
        if type(value) is not int:
            raise _wrong_type(path, "an integer", value)
        check_varint_range(spec, value, path)
        try:
            writer.write_varint(
                value,
                spec.varint_spec.kind,
                spec.varint_spec.zigzag,
                bits=spec.varint_spec.bits,
            )
        except ValueError as exc:
            raise EncodeError(str(exc), path=path) from exc
        return
    if spec.kind == "float" and spec.float_spec is not None:
        if type(value) is bool or not isinstance(value, (int, float)):
            raise _wrong_type(path, "a float", value)
        check_float_range(spec, value, path)
        try:
            writer.write_float(
                float(value),
                spec.float_spec.bits,
                effective_byte_order(spec, byte_order),
            )
        except ValueError as exc:
            raise EncodeError(str(exc), path=path) from exc
        return
    if spec.kind == "bool":
        if type(value) is not bool:
            raise _wrong_type(path, "a bool", value)
        writer.write_bytes(b"\x01" if value else b"\x00")
        return
    if spec.kind == "bit":
        width = spec.bits.width if spec.bits else 1
        if spec.origin is bool:
            if type(value) is not bool:
                raise _wrong_type(path, "a bool", value)
            bit_value = 1 if value else 0
        else:
            if type(value) is not int:
                raise _wrong_type(path, "an integer", value)
            check_bit_range(spec, value, path)
            bit_value = value
        writer.write_bits(bit_value, width)
        return
    if spec.kind == "bytes":
        if not isinstance(value, (bytes, bytearray)):
            raise _wrong_type(path, "bytes", value)
        raw = bytes(value)
        if spec.prefixed is not None:
            _write_prefix(writer, spec.prefixed.prefix_type, len(raw), byte_order, path)
            writer.write_bytes(raw)
        elif spec.fixed is not None:
            if len(raw) > spec.fixed.length:
                raise ValidationError(
                    "",
                    path=path,
                    expected=f"length at most {spec.fixed.length}",
                    received=len(raw),
                )
            writer.write_bytes(raw + b"\x00" * (spec.fixed.length - len(raw)))
        elif spec.sized is not None:
            expected_len = values.get(spec.sized.field)
            if expected_len is not None and len(raw) != expected_len:
                raise ValidationError(
                    "", path=path, expected=f"length {expected_len}", received=len(raw)
                )
            writer.write_bytes(raw)
        else:
            writer.write_bytes(raw)
        return
    if spec.kind == "str":
        if type(value) is not str:
            raise _wrong_type(path, "a str", value)
        encoding = (
            (spec.fixed.encoding if spec.fixed else None)
            or (spec.prefixed.encoding if spec.prefixed else None)
            or (spec.null_terminated.encoding if spec.null_terminated else None)
            or "utf-8"
        )
        try:
            raw = value.encode(encoding)
        except (UnicodeError, LookupError) as exc:
            raise EncodeError(
                f"Cannot encode string for {path} with {encoding}: {exc}", path=path
            ) from exc
        if spec.prefixed is not None:
            _write_prefix(writer, spec.prefixed.prefix_type, len(raw), byte_order, path)
            writer.write_bytes(raw)
        elif spec.fixed is not None:
            if len(raw) > spec.fixed.length:
                raise ValidationError(
                    "",
                    path=path,
                    expected=f"length at most {spec.fixed.length}",
                    received=len(raw),
                )
            writer.write_bytes(raw + b"\x00" * (spec.fixed.length - len(raw)))
        elif spec.null_terminated is not None:
            if b"\x00" in raw:
                raise ValidationError(
                    "",
                    path=path,
                    expected="a string without NUL bytes",
                    received=value,
                )
            writer.write_bytes(raw + b"\x00")
        elif spec.sized is not None:
            expected_len = values.get(spec.sized.field)
            if expected_len is not None and len(raw) != expected_len:
                raise ValidationError(
                    "", path=path, expected=f"length {expected_len}", received=len(raw)
                )
            writer.write_bytes(raw)
        else:
            writer.write_bytes(raw)
        return
    if spec.kind == "list":
        if not isinstance(value, (list, tuple)):
            raise _wrong_type(path, "a list", value)
        items: list[Any] = list(cast(Any, value))
        if spec.terminated is not None:
            # A value sentinel is appended when the list does not
            # already end with it; a predicate sentinel cannot be
            # synthesized, so the list must already end with one.
            sentinel = spec.terminated.sentinel
            if not callable(sentinel) and (not items or items[-1] != sentinel):
                items.append(sentinel)
        elif spec.array is not None and spec.array.count_prefix is not None:
            _write_prefix(
                writer,
                spec.array.count_prefix,
                len(items),
                byte_order,
                path,
            )
        elif spec.array is not None and isinstance(spec.array.count, int):
            if len(items) != spec.array.count:
                raise ValidationError(
                    "",
                    path=path,
                    expected=f"length {spec.array.count}",
                    received=len(items),
                )
        elif spec.array is not None and isinstance(spec.array.count, str):
            expected = values.get(spec.array.count)
            if expected is not None and len(items) != expected:
                raise ValidationError(
                    "", path=path, expected=f"length {expected}", received=len(items)
                )
        elem_spec = spec.element_spec
        if elem_spec is None:
            raise EncodeError(f"No element spec for {path}", path=path)
        for i, item in enumerate(items):
            _encode_element(item, elem_spec, writer, byte_order, f"{path}[{i}]")
        return
    if spec.kind == "model" and spec.nested is not None:
        if not isinstance(value, spec.nested):
            raise _wrong_type(path, spec.nested.__name__, value)
        _encode_model(spec, value, writer, byte_order, path, values)
        return
    if spec.kind == "enum" and spec.enum_type is not None:
        raw = _enum_raw(spec, value, path)
        underlying = spec.int_spec or IntegerCodec(bits=8, signed=False)
        checkint_range(spec, raw, path)
        writer.write_int(
            raw,
            underlying.bits,
            underlying.signed,
            effective_byte_order(spec, byte_order),
        )
        return
    if spec.kind == "union":
        if spec.tagged_union is not None:
            discriminator = values.get(spec.tagged_union.discriminator)
            variant = spec.tagged_union.variants.get(discriminator)
            if variant is None:
                raise EncodeError(
                    f"No union variant for discriminator {discriminator!r}", path=path
                )
            if not isinstance(value, variant):
                raise EncodeError(
                    f"Union value for {path} is a {type(value).__name__}, "
                    f"not the {variant.__name__} selected by discriminator "
                    f"{discriminator!r}",
                    path=path,
                )
            encode_into(value, writer, effective_byte_order(spec, byte_order), path, {})
            return
        raise EncodeError(
            f"Unsupported union field {path} (needs TaggedUnion)", path=path
        )
    raise EncodeError(f"Unsupported field kind {spec.kind!r} for {path}", path=path)


__all__ = ["encode_into"]
