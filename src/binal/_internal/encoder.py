"""Encoding: Python objects -> binary."""

from __future__ import annotations

import enum
from typing import Any, Literal, cast

from ..errors import EncodeError, ValidationError
from ..types import IntegerCodec
from .buffer import Writer
from .compiler import FieldSpec


def check_constraints(spec: FieldSpec, value: Any, path: str) -> None:
    for constraint in spec.constraints:
        try:
            ok = constraint.check(value)
        except (TypeError, ValueError):
            ok = False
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
    if storage_spec.kind == "model" and storage_spec.nested is not None:
        encode_into(value, writer, byte_order, path, offsets)
        return
    if storage_spec.int_spec is not None:
        checkint_range(storage_spec, value, path)
        writer.write_int(
            int(value),
            storage_spec.int_spec.bits,
            storage_spec.int_spec.signed,
            storage_spec.int_spec.byte_order or byte_order,
        )
        return
    if storage_spec.float_spec is not None:
        writer.write_float(float(value), storage_spec.float_spec.bits, byte_order)
        return
    raise EncodeError(f"Unsupported codec storage type for {path}", path=path)


def checkint_range(spec: FieldSpec, value: Any, path: str) -> None:
    if spec.int_spec is None:
        return
    lo, hi = int_range(spec)
    if not (lo <= int(value) <= hi):
        raise ValidationError(
            "",
            path=path,
            expected=f"integer between {lo} and {hi}",
            received=value,
        )


def _encode_element(
    value: Any,
    elem_spec: FieldSpec,
    writer: Writer,
    byte_order: str,
    path: str,
) -> None:
    if elem_spec.kind == "model" and elem_spec.nested is not None:
        encode_into(value, writer, byte_order, path, {})
        return
    if elem_spec.kind == "enum" and elem_spec.enum_type is not None:
        raw = value.value if isinstance(value, enum.Enum) else int(value)
        underlying = elem_spec.int_spec or IntegerCodec(bits=8, signed=False)
        writer.write_int(raw, underlying.bits, underlying.signed, byte_order)
        return
    if elem_spec.int_spec is not None:
        checkint_range(elem_spec, value, path)
        writer.write_int(
            int(value),
            elem_spec.int_spec.bits,
            elem_spec.int_spec.signed,
            elem_spec.int_spec.byte_order or byte_order,
        )
        return
    if elem_spec.float_spec is not None:
        writer.write_float(float(value), elem_spec.float_spec.bits, byte_order)
        return
    if elem_spec.kind == "bool":
        writer.write_bytes(b"\x01" if value else b"\x00")
        return
    if elem_spec.kind == "bytes":
        writer.write_bytes(bytes(value))
        return
    if elem_spec.kind == "str":
        writer.write_bytes(str(value).encode("utf-8"))
        return
    raise EncodeError(f"Unsupported array element type for {path}", path=path)


def encode_into(
    instance: Any,
    writer: Writer,
    byte_order: str,
    path: str = "",
    offsets: dict[str, tuple[int, int]] | None = None,
) -> dict[str, tuple[int, int]]:
    """Encode ``instance`` into ``writer``. Returns field byte offsets."""

    specs = instance.__class__._binal_specs()  # type: ignore[attr-defined]
    specs_by_name = {s.name: s for s in specs}
    values: dict[str, Any] = {}
    for spec in specs:
        if spec.is_derived and spec.magic is None and spec.padding is None:
            # Derived values are computed below from target fields.
            values[spec.name] = getattr(instance, spec.name, None)
        else:
            values[spec.name] = getattr(instance, spec.name, None)
    if offsets is None:
        offsets = {}
    checksum_placeholders: list[tuple[FieldSpec, int, int]] = []

    for spec in specs:
        field_path = f"{path}.{spec.name}" if path else spec.name
        if spec.when is not None:
            cond = values.get(spec.when.field)
            if cond != spec.when.equals:
                continue
        if spec.align is not None:
            writer.align(spec.align.alignment)
        start = writer.tell()

        if spec.magic is not None:
            writer.write_bytes(spec.magic.value)
            offsets[spec.name] = (start, writer.tell())
            continue
        if spec.padding is not None:
            writer.write_bytes(b"\x00" * spec.padding.length)
            offsets[spec.name] = (start, writer.tell())
            continue
        if spec.checksum is not None:
            size = spec.fixed_size or 4
            placeholder_pos = writer.tell()
            writer.write_bytes(b"\x00" * size)
            offsets[spec.name] = (start, writer.tell())
            checksum_placeholders.append((spec, placeholder_pos, size))
            continue
        if spec.length_of is not None or spec.count_of is not None:
            target_name = (
                spec.length_of.field if spec.length_of else spec.count_of.field
            )  # type: ignore[union-attr]
            target_spec = specs_by_name.get(target_name)
            target_value = values.get(target_name)
            derived = derived_length(target_value, target_spec)
            # Keep the instance attribute in sync.
            object.__setattr__(instance, spec.name, derived)
            values[spec.name] = derived
            if spec.int_spec is not None:
                checkint_range(spec, derived, field_path)
                writer.write_int(
                    derived,
                    spec.int_spec.bits,
                    spec.int_spec.signed,
                    spec.int_spec.byte_order or byte_order,
                )
            offsets[spec.name] = (start, writer.tell())
            continue

        value = values.get(spec.name)
        _encode_field(
            spec,
            value,
            writer,
            byte_order,
            field_path,
            offsets,
            specs_by_name,
            values,
            instance,
        )
        offsets[spec.name] = (start, writer.tell())

    # Patch checksums now that all target fields are encoded.
    data = writer.data
    for spec, pos, size in checksum_placeholders:
        assert spec.checksum is not None
        parts = b"".join(
            data[s:e] for name in spec.checksum.fields for (s, e) in [offsets[name]]
        )
        digest = spec.checksum.algorithm(parts)
        order = byte_order
        if spec.int_spec is not None and spec.int_spec.byte_order:
            order = spec.int_spec.byte_order
        digest_bytes = int(digest).to_bytes(
            size, cast(Literal["big", "little"], order), signed=False
        )
        data[pos : pos + size] = digest_bytes
        object.__setattr__(instance, spec.name, digest)
        values[spec.name] = digest
    return offsets


def _encode_field(
    spec: FieldSpec,
    value: Any,
    writer: Writer,
    byte_order: str,
    path: str,
    offsets: dict[str, tuple[int, int]],
    specs_by_name: dict[str, FieldSpec],
    values: dict[str, Any],
    instance: Any,
) -> None:
    if value is None:
        # Optional / conditional-absent field.
        return
    check_constraints(spec, value, path)

    # Custom codec.
    if spec.codec is not None:
        codec = spec.codec if not isinstance(spec.codec, type) else spec.codec()
        storage_value = codec.encode(value)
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
        checkint_range(spec, value, path)
        writer.write_int(
            int(value),
            spec.int_spec.bits,
            spec.int_spec.signed,
            spec.int_spec.byte_order or byte_order,
        )
        return
    if spec.kind == "varint" and spec.varint_spec is not None:
        writer.write_varint(
            int(value),
            spec.varint_spec.kind,
            spec.varint_spec.zigzag,
            bits=spec.varint_spec.bits,
        )
        return
    if spec.kind == "float" and spec.float_spec is not None:
        writer.write_float(float(value), spec.float_spec.bits, byte_order)
        return
    if spec.kind == "bool":
        writer.write_bytes(b"\x01" if value else b"\x00")
        return
    if spec.kind == "bit":
        width = spec.bits.width if spec.bits else 1
        if spec.origin is bool:
            bit_value = 1 if value else 0
        else:
            bit_value = int(value)
        writer.write_bits(bit_value, width)
        return
    if spec.kind == "bytes":
        raw = bytes(value)
        if spec.prefixed is not None:
            prefix_base, _prefix_meta = _prefix_int_spec(spec.prefixed.prefix_type)
            writer.write_int(len(raw), prefix_base.bits, prefix_base.signed, byte_order)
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
        encoding = (
            (spec.fixed.encoding if spec.fixed else None)
            or (spec.prefixed.encoding if spec.prefixed else None)
            or (spec.null_terminated.encoding if spec.null_terminated else None)
            or "utf-8"
        )
        raw = str(value).encode(encoding)
        if spec.prefixed is not None:
            prefix_base, _ = _prefix_int_spec(spec.prefixed.prefix_type)
            writer.write_int(len(raw), prefix_base.bits, prefix_base.signed, byte_order)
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
        items = list(value)
        if spec.array is not None and spec.array.count_prefix is not None:
            prefix_base, _ = _prefix_int_spec(spec.array.count_prefix)
            writer.write_int(
                len(items), prefix_base.bits, prefix_base.signed, byte_order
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
        encode_into(value, writer, byte_order, path, {})
        return
    if spec.kind == "enum" and spec.enum_type is not None:
        raw = value.value if isinstance(value, enum.Enum) else int(value)
        underlying = spec.int_spec or IntegerCodec(bits=8, signed=False)
        writer.write_int(raw, underlying.bits, underlying.signed, byte_order)
        return
    if spec.kind == "union":
        if spec.tagged_union is not None:
            discriminator = values.get(spec.tagged_union.discriminator)
            variant = spec.tagged_union.variants.get(discriminator)
            if variant is None:
                raise EncodeError(
                    f"No union variant for discriminator {discriminator!r}", path=path
                )
            # value should already be an instance of the variant.
            encode_into(value, writer, byte_order, path, {})
            return
        raise EncodeError(
            f"Unsupported union field {path} (needs TaggedUnion)", path=path
        )
    raise EncodeError(f"Unsupported field kind {spec.kind!r} for {path}", path=path)


def _prefix_int_spec(prefix_type: Any) -> tuple[IntegerCodec, Any]:
    from ..types import IntegerCodec as _IC
    from .compiler import split_annotated

    base, meta = split_annotated(prefix_type)
    for m in meta:
        if isinstance(m, _IC):
            return m, base
    # Plain int type as prefix defaults to UInt16? Caller passes a type alias.
    return _IC(bits=16, signed=False), base


__all__ = ["encode_into"]
