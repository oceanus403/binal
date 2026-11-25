"""Decoding: binary -> Python objects."""

from __future__ import annotations

from typing import Any

from ..errors import DecodeError, ValidationError
from ..types import IntegerCodec
from .buffer import Reader
from .compiler import FieldSpec, split_annotated
from .encoder import check_constraints, derived_length


def _prefix_int_spec(prefix_type: Any) -> IntegerCodec:
    _base, meta = split_annotated(prefix_type)
    for m in meta:
        if isinstance(m, IntegerCodec):
            return m
    return IntegerCodec(bits=16, signed=False)


def decode_into(
    cls: Any,
    reader: Reader,
    byte_order: str,
    path: str = "",
) -> Any:
    specs = cls._binal_specs()  # type: ignore[attr-defined]
    specs_by_name = {s.name: s for s in specs}
    values: dict[str, Any] = {}
    offsets: dict[str, tuple[int, int]] = {}
    checksum_specs: list[FieldSpec] = []

    for spec in specs:
        field_path = f"{path}.{spec.name}" if path else spec.name
        if spec.when is not None:
            cond = values.get(spec.when.field)
            if cond != spec.when.equals:
                values[spec.name] = None
                continue
        if spec.align is not None:
            reader.align_byte()
            while reader.pos % spec.align.alignment != 0:
                reader.read_bytes(1, field_path)
        start = reader.pos

        if spec.magic is not None:
            raw = reader.read_bytes(len(spec.magic.value), field_path)
            if raw != spec.magic.value:
                raise DecodeError(
                    "Magic bytes mismatch",
                    path=field_path,
                    offset=start,
                    expected=spec.magic.value,
                    reason="Magic bytes mismatch",
                )
            values[spec.name] = spec.magic.value
            offsets[spec.name] = (start, reader.pos)
            continue
        if spec.padding is not None:
            raw = reader.read_bytes(spec.padding.length, field_path)
            values[spec.name] = raw
            offsets[spec.name] = (start, reader.pos)
            continue
        if spec.checksum is not None:
            if spec.int_spec is None:
                raise DecodeError(
                    "Checksum field needs an integer type", path=field_path
                )
            raw_val = reader.read_int(
                spec.int_spec.bits,
                spec.int_spec.signed,
                spec.int_spec.byte_order or byte_order,
                field_path,
            )
            values[spec.name] = raw_val
            offsets[spec.name] = (start, reader.pos)
            checksum_specs.append(spec)
            continue
        if spec.length_of is not None or spec.count_of is not None:
            if spec.int_spec is None:
                raise DecodeError(
                    "Derived length field needs an integer type", path=field_path
                )
            raw_val = reader.read_int(
                spec.int_spec.bits,
                spec.int_spec.signed,
                spec.int_spec.byte_order or byte_order,
                field_path,
            )
            values[spec.name] = raw_val
            offsets[spec.name] = (start, reader.pos)
            continue

        value = _decode_field(
            spec, reader, byte_order, field_path, values, specs_by_name
        )
        values[spec.name] = value
        offsets[spec.name] = (start, reader.pos)

    # Verify derived lengths.
    for spec in specs:
        if spec.length_of is not None:
            target = values.get(spec.length_of.field)
            target_spec = specs_by_name.get(spec.length_of.field)
            expected = derived_length(target, target_spec)
            if values.get(spec.name) != expected:
                raise DecodeError(
                    "Derived length mismatch",
                    path=spec.name,
                    offset=None,
                    expected=expected,
                    available=values.get(spec.name),
                    reason="Derived length mismatch",
                )
        if spec.count_of is not None:
            target = values.get(spec.count_of.field)
            expected = len(target) if target is not None else 0
            if values.get(spec.name) != expected:
                raise DecodeError(
                    "Derived count mismatch",
                    path=spec.name,
                    expected=expected,
                    available=values.get(spec.name),
                    reason="Derived count mismatch",
                )

    # Verify checksums.
    for spec in checksum_specs:
        assert spec.checksum is not None
        parts = b"".join(
            reader.data[s:e]
            for name in spec.checksum.fields
            for (s, e) in [offsets[name]]
        )
        expected = spec.checksum.algorithm(parts)
        if values.get(spec.name) != expected:
            raise DecodeError(
                "Checksum mismatch",
                path=spec.name,
                expected=expected,
                available=values.get(spec.name),
                reason="Checksum mismatch",
            )

    # Validate constraints on decoded values.
    for spec in specs:
        if spec.name in values and values[spec.name] is not None:
            if spec.magic is not None or spec.padding is not None:
                continue
            check_constraints(spec, values[spec.name], spec.name)

    instance = object.__new__(cls)
    instance.__dict__.update(values)
    return instance


def _decode_field(
    spec: FieldSpec,
    reader: Reader,
    byte_order: str,
    path: str,
    values: dict[str, Any],
    specs_by_name: dict[str, FieldSpec],
) -> Any:
    # Custom codec.
    if spec.codec is not None:
        codec = spec.codec if not isinstance(spec.codec, type) else spec.codec()
        storage_spec = spec.codec_storage_spec
        if storage_spec is None:
            raise DecodeError(f"Codec for {path} has no storage type", path=path)
        storage_value = _decode_storage(storage_spec, reader, byte_order, path)
        return codec.decode(storage_value)

    if spec.kind == "int" and spec.int_spec is not None:
        value = reader.read_int(
            spec.int_spec.bits,
            spec.int_spec.signed,
            spec.int_spec.byte_order or byte_order,
            path,
        )
        _check_int_range(spec, value, path)
        return value
    if spec.kind == "varint" and spec.varint_spec is not None:
        return reader.read_varint(
            spec.varint_spec.kind,
            spec.varint_spec.zigzag,
            bits=spec.varint_spec.bits,
            path=path,
        )
    if spec.kind == "float" and spec.float_spec is not None:
        return reader.read_float(spec.float_spec.bits, byte_order, path)
    if spec.kind == "bool":
        raw = reader.read_bytes(1, path)
        if raw[0] not in (0, 1):
            raise DecodeError(
                "Invalid boolean byte", path=path, expected="0 or 1", available=raw[0]
            )
        return bool(raw[0])
    if spec.kind == "bit":
        width = spec.bits.width if spec.bits else 1
        raw = reader.read_bits(width, path)
        # bool bit fields decode to bool.
        if spec.origin is bool:
            return bool(raw)
        return raw
    if spec.kind == "bytes":
        if spec.prefixed is not None:
            prefix = _prefix_int_spec(spec.prefixed.prefix_type)
            length = reader.read_int(prefix.bits, prefix.signed, byte_order, path)
            return reader.read_bytes(length, path)
        if spec.fixed is not None:
            return reader.read_bytes(spec.fixed.length, path)
        if spec.sized is not None:
            length = values.get(spec.sized.field)
            if length is None:
                raise DecodeError(f"Sized field {path} has no length", path=path)
            return reader.read_bytes(int(length), path)
        # Greedy: read remaining bytes.
        remaining = reader.remaining()
        return reader.read_bytes(remaining, path)
    if spec.kind == "str":
        encoding = (
            (spec.fixed.encoding if spec.fixed else None)
            or (spec.prefixed.encoding if spec.prefixed else None)
            or (spec.null_terminated.encoding if spec.null_terminated else None)
            or "utf-8"
        )
        if spec.prefixed is not None:
            prefix = _prefix_int_spec(spec.prefixed.prefix_type)
            length = reader.read_int(prefix.bits, prefix.signed, byte_order, path)
            raw = reader.read_bytes(length, path)
            return raw.decode(encoding)
        if spec.fixed is not None:
            raw = reader.read_bytes(spec.fixed.length, path)
            return raw.split(b"\x00", 1)[0].decode(encoding)
        if spec.null_terminated is not None:
            buf = bytearray()
            while True:
                byte = reader.read_bytes(1, path)
                if byte == b"\x00":
                    break
                buf.extend(byte)
            return bytes(buf).decode(encoding)
        if spec.sized is not None:
            length = values.get(spec.sized.field)
            if length is None:
                raise DecodeError(f"Sized field {path} has no length", path=path)
            raw = reader.read_bytes(int(length), path)
            return raw.decode(encoding)
        raise DecodeError(f"String field {path} needs a length mechanism", path=path)
    if spec.kind == "list":
        if spec.array is not None and spec.array.count_prefix is not None:
            prefix = _prefix_int_spec(spec.array.count_prefix)
            count = reader.read_int(prefix.bits, prefix.signed, byte_order, path)
        elif spec.array is not None and isinstance(spec.array.count, int):
            count = spec.array.count
        elif spec.array is not None and isinstance(spec.array.count, str):
            count_val = values.get(spec.array.count)
            if count_val is None:
                raise DecodeError(f"Array {path} has no count", path=path)
            count = int(count_val)
        else:
            raise DecodeError(f"Array {path} has no count mechanism", path=path)
        elem_spec = spec.element_spec
        if elem_spec is None:
            raise DecodeError(f"No element spec for {path}", path=path)
        items: list[Any] = []
        for i in range(count):
            items.append(_decode_element(elem_spec, reader, byte_order, f"{path}[{i}]"))
        return items
    if spec.kind == "model" and spec.nested is not None:
        return decode_into(spec.nested, reader, byte_order, path)
    if spec.kind == "enum" and spec.enum_type is not None:
        underlying = spec.int_spec or IntegerCodec(bits=8, signed=False)
        raw = reader.read_int(underlying.bits, underlying.signed, byte_order, path)
        try:
            return spec.enum_type(raw)
        except ValueError:
            on_unknown = spec.enum_field.on_unknown if spec.enum_field else "raise"
            if on_unknown == "keep":
                return raw
            raise DecodeError(
                f"Unknown enum value {raw} for {spec.enum_type.__name__}",
                path=path,
                expected=f"a value of {spec.enum_type.__name__}",
                available=raw,
                reason="Unknown enum value",
            ) from None
    if spec.kind == "union":
        if spec.tagged_union is not None:
            discriminator = values.get(spec.tagged_union.discriminator)
            variant = spec.tagged_union.variants.get(discriminator)
            if variant is None:
                raise DecodeError(
                    f"No union variant for discriminator {discriminator!r}",
                    path=path,
                    reason="Unknown discriminator",
                )
            return decode_into(variant, reader, byte_order, path)
        raise DecodeError(
            f"Unsupported union field {path} (needs TaggedUnion)", path=path
        )
    raise DecodeError(f"Unsupported field kind {spec.kind!r} for {path}", path=path)


def _decode_storage(
    storage_spec: FieldSpec, reader: Reader, byte_order: str, path: str
) -> Any:
    if storage_spec.kind == "model" and storage_spec.nested is not None:
        return decode_into(storage_spec.nested, reader, byte_order, path)
    if storage_spec.int_spec is not None:
        return reader.read_int(
            storage_spec.int_spec.bits,
            storage_spec.int_spec.signed,
            storage_spec.int_spec.byte_order or byte_order,
            path,
        )
    if storage_spec.float_spec is not None:
        return reader.read_float(storage_spec.float_spec.bits, byte_order, path)
    raise DecodeError(f"Unsupported codec storage type for {path}", path=path)


def _decode_element(
    elem_spec: FieldSpec, reader: Reader, byte_order: str, path: str
) -> Any:
    if elem_spec.kind == "model" and elem_spec.nested is not None:
        return decode_into(elem_spec.nested, reader, byte_order, path)
    if elem_spec.kind == "enum" and elem_spec.enum_type is not None:
        underlying = elem_spec.int_spec or IntegerCodec(bits=8, signed=False)
        raw = reader.read_int(underlying.bits, underlying.signed, byte_order, path)
        try:
            return elem_spec.enum_type(raw)
        except ValueError as exc:
            raise DecodeError(f"Unknown enum value {raw}", path=path) from exc
    if elem_spec.int_spec is not None:
        return reader.read_int(
            elem_spec.int_spec.bits,
            elem_spec.int_spec.signed,
            elem_spec.int_spec.byte_order or byte_order,
            path,
        )
    if elem_spec.float_spec is not None:
        return reader.read_float(elem_spec.float_spec.bits, byte_order, path)
    if elem_spec.kind == "bool":
        return bool(reader.read_bytes(1, path)[0])
    if elem_spec.kind == "bytes":
        # Greedy element not supported; treat as error.
        raise DecodeError(f"Unsupported bytes array element for {path}", path=path)
    if elem_spec.kind == "str":
        raise DecodeError(f"Unsupported str array element for {path}", path=path)
    raise DecodeError(f"Unsupported array element type for {path}", path=path)


def _check_int_range(spec: FieldSpec, value: Any, path: str) -> None:
    if spec.int_spec is None:
        return
    bits = spec.int_spec.bits
    signed = spec.int_spec.signed
    lo, hi = (
        (-(1 << (bits - 1)), (1 << (bits - 1)) - 1) if signed else (0, (1 << bits) - 1)
    )
    if not (lo <= int(value) <= hi):
        raise ValidationError(
            "", path=path, expected=f"integer between {lo} and {hi}", received=value
        )


__all__ = ["decode_into"]
