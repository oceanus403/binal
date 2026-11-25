"""Decoding: binary -> Python objects."""

from __future__ import annotations

from typing import Any

from ..errors import BinalError, DecodeError, ValidationError
from ..types import IntegerCodec
from .buffer import Reader
from .compiler import FieldSpec, effective_byte_order, prefix_spec
from .encoder import check_constraints, derived_length


def _read_prefix(reader: Reader, prefix_type: Any, byte_order: str, path: str) -> int:
    """Read a length/count prefix using its declared integer/varint type."""
    codec = prefix_spec(prefix_type)
    if isinstance(codec, IntegerCodec):
        return reader.read_int(
            codec.bits, codec.signed, codec.byte_order or byte_order, path
        )
    return reader.read_varint(codec.kind, codec.zigzag, bits=codec.bits, path=path)


def _check_field_length(reader: Reader, length: int, path: str) -> None:
    if length < 0:
        raise DecodeError(
            f"Negative length {length}",
            path=path,
            offset=reader.pos,
            expected="a non-negative length",
            received=length,
            reason="Negative length",
        )
    if length > reader.limits.max_field_length:
        raise DecodeError(
            f"Field length {length} exceeds limit {reader.limits.max_field_length}",
            path=path,
            expected=f"at most {reader.limits.max_field_length}",
            received=length,
            reason="Field too large",
        )


def _decode_str(raw: bytes, encoding: str, path: str) -> str:
    try:
        return raw.decode(encoding)
    except (UnicodeDecodeError, LookupError) as exc:
        raise DecodeError(
            f"Cannot decode string with {encoding}: {exc}",
            path=path,
            received=raw,
            reason="Invalid string encoding",
        ) from exc


def _min_element_bytes(elem_spec: FieldSpec) -> int:
    """Minimum bytes one list element can occupy (0 if unknown)."""
    if elem_spec.kind == "bit":
        return 0
    if elem_spec.kind == "varint":
        return 1
    if elem_spec.int_spec is not None:
        return elem_spec.int_spec.bits // 8
    if elem_spec.float_spec is not None:
        return elem_spec.float_spec.bits // 8
    if elem_spec.kind == "bool":
        return 1
    if elem_spec.kind == "enum":
        if elem_spec.int_spec is not None:
            return elem_spec.int_spec.bits // 8
        return 1
    if elem_spec.kind == "model" and elem_spec.nested is not None:
        size = elem_spec.nested.fixed_size()
        return size if size is not None else 0
    if elem_spec.kind in ("bytes", "str"):
        if elem_spec.fixed is not None:
            return elem_spec.fixed.length
        if elem_spec.prefixed is not None:
            codec = prefix_spec(elem_spec.prefixed.prefix_type)
            if isinstance(codec, IntegerCodec):
                return codec.bits // 8
            return 1
        if elem_spec.null_terminated is not None:
            return 1
        return 0
    if elem_spec.kind == "codec" and elem_spec.codec_storage_spec is not None:
        return _min_element_bytes(elem_spec.codec_storage_spec)
    return 0


def _min_element_bits(elem_spec: FieldSpec) -> int | None:
    """Minimum bits one list element occupies, or None if unknown.

    Used to stop a greedy (count-less) array cleanly at padding bits:
    when fewer bits remain than a fixed-size element needs, the input
    has ended between elements rather than mid-element.
    """
    if elem_spec.kind == "bit" and elem_spec.bits is not None:
        return elem_spec.bits.width
    if elem_spec.kind == "varint":
        return None
    if elem_spec.int_spec is not None:
        return elem_spec.int_spec.bits
    if elem_spec.float_spec is not None:
        return elem_spec.float_spec.bits
    if elem_spec.kind == "bool":
        return 8
    if elem_spec.kind == "enum" and elem_spec.int_spec is not None:
        return elem_spec.int_spec.bits
    if elem_spec.kind == "model" and elem_spec.nested is not None:
        size = elem_spec.nested.fixed_size()
        return size * 8 if size is not None else None
    if elem_spec.kind in ("bytes", "str") and elem_spec.fixed is not None:
        return elem_spec.fixed.length * 8
    if elem_spec.kind == "codec" and elem_spec.codec_storage_spec is not None:
        return _min_element_bits(elem_spec.codec_storage_spec)
    return None


def _decode_greedy_array(
    spec: FieldSpec,
    reader: Reader,
    byte_order: str,
    path: str,
) -> list[Any]:
    """Decode an array with no count, reading elements to end of input.

    Used when the array's count field was skipped by its When
    condition. On a stream the total is unknown, so elements are read
    until the stream ends; in memory, a fixed-size element stops
    cleanly at padding bits that cannot form another element.
    """
    elem_spec = spec.element_spec
    if elem_spec is None:
        raise DecodeError(f"No element spec for {path}", path=path)
    min_bits = _min_element_bits(elem_spec)
    known_total = reader.remaining_total() is not None
    items: list[Any] = []
    while not reader.at_eof():
        if known_total and min_bits is not None and reader.bits_remaining() < min_bits:
            break
        if len(items) >= reader.limits.max_collection_size:
            raise DecodeError(
                f"Collection size exceeds limit {reader.limits.max_collection_size}",
                path=path,
                expected=f"at most {reader.limits.max_collection_size}",
                reason="Collection too large",
            )
        before = reader.bits_consumed()
        items.append(
            _decode_element(elem_spec, reader, byte_order, f"{path}[{len(items)}]")
        )
        if reader.bits_consumed() == before:
            raise DecodeError(
                f"Array {path} made no progress",
                path=path,
                reason="No progress reading array",
            )
    return items


def _decode_terminated_array(
    spec: FieldSpec,
    reader: Reader,
    byte_order: str,
    path: str,
) -> list[Any]:
    """Decode a sentinel-terminated array.

    Elements are read until one matches the sentinel (a value, or a
    predicate when the sentinel is callable). The terminator is
    consumed and included only when ``include`` is set. Reaching the
    end of the input without the terminator is a decode error, as is
    an element that consumes no bytes without terminating.
    """
    assert spec.terminated is not None
    elem_spec = spec.element_spec
    if elem_spec is None:
        raise DecodeError(f"No element spec for {path}", path=path)
    sentinel = spec.terminated.sentinel
    include = spec.terminated.include
    items: list[Any] = []
    while True:
        if reader.at_eof():
            raise DecodeError(
                f"Terminated array {path} ended without its terminator",
                path=path,
                reason="Missing terminator",
            )
        if len(items) >= reader.limits.max_collection_size:
            raise DecodeError(
                f"Collection size exceeds limit {reader.limits.max_collection_size}",
                path=path,
                expected=f"at most {reader.limits.max_collection_size}",
                reason="Collection too large",
            )
        before = reader.bits_consumed()
        try:
            item = _decode_element(
                elem_spec, reader, byte_order, f"{path}[{len(items)}]"
            )
        except DecodeError as exc:
            if exc.reason == "Unexpected end of input":
                raise DecodeError(
                    f"Terminated array {path} ended without its terminator",
                    path=path,
                    reason="Missing terminator",
                ) from exc
            raise
        if reader.bits_consumed() == before:
            raise DecodeError(
                f"Array {path} made no progress",
                path=path,
                reason="No progress reading array",
            )
        is_term = sentinel(item) if callable(sentinel) else item == sentinel
        if is_term:
            if include:
                items.append(item)
            return items
        items.append(item)


def decode_into(
    cls: Any,
    reader: Reader,
    byte_order: str,
    path: str = "",
) -> Any:
    if reader.depth >= reader.limits.max_nesting_depth:
        raise DecodeError(
            "Maximum nesting depth exceeded",
            path=path or cls.__name__,
            reason="Maximum nesting depth exceeded",
        )
    reader.depth += 1
    try:
        return _decode_into_inner(cls, reader, byte_order, path)
    finally:
        reader.depth -= 1


def _decode_into_inner(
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
    skipped: set[str] = set()
    # Offset fields point at their target by name; when the target is
    # decoded, the reader seeks to the recorded offset and restores.
    offset_by_target: dict[str, FieldSpec] = {
        s.offset.target: s for s in specs if s.offset is not None
    }

    for spec in specs:
        field_path = f"{path}.{spec.name}" if path else spec.name
        if spec.when is not None and not spec.when.matches(values):
            values[spec.name] = None
            skipped.add(spec.name)
            continue
        if spec.align is not None:
            reader.align_byte()
            while reader.pos % spec.align.alignment != 0:
                byte = reader.read_bytes(1, field_path)
                if byte != b"\x00":
                    raise DecodeError(
                        "Non-zero alignment padding",
                        path=field_path,
                        offset=reader.pos - 1,
                        expected="zero bytes",
                        received=byte,
                        reason="Non-zero alignment padding",
                    )
        start = reader.bytes_consumed()

        if spec.magic is not None:
            raw = reader.read_bytes(len(spec.magic.value), field_path)
            if raw != spec.magic.value:
                raise DecodeError(
                    "Magic bytes mismatch",
                    path=field_path,
                    offset=start,
                    expected=spec.magic.value,
                    received=raw,
                    reason="Magic bytes mismatch",
                )
            values[spec.name] = spec.magic.value
            offsets[spec.name] = (start, reader.bytes_consumed())
            continue
        if spec.padding is not None:
            raw = reader.read_bytes(spec.padding.length, field_path)
            if any(raw):
                raise DecodeError(
                    "Non-zero padding bytes",
                    path=field_path,
                    offset=start,
                    expected="zero bytes",
                    received=raw,
                    reason="Non-zero padding bytes",
                )
            values[spec.name] = raw
            offsets[spec.name] = (start, reader.bytes_consumed())
            continue
        if spec.checksum is not None:
            if spec.int_spec is None:
                raise DecodeError(
                    "Checksum field needs an integer type", path=field_path
                )
            raw_val = reader.read_int(
                spec.int_spec.bits,
                spec.int_spec.signed,
                effective_byte_order(spec, byte_order),
                field_path,
            )
            values[spec.name] = raw_val
            offsets[spec.name] = (start, reader.bytes_consumed())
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
                effective_byte_order(spec, byte_order),
                field_path,
            )
            values[spec.name] = raw_val
            offsets[spec.name] = (start, reader.bytes_consumed())
            continue
        if spec.offset is not None:
            if spec.int_spec is None:
                raise DecodeError("Offset field needs an integer type", path=field_path)
            raw_val = reader.read_int(
                spec.int_spec.bits,
                spec.int_spec.signed,
                effective_byte_order(spec, byte_order),
                field_path,
            )
            values[spec.name] = raw_val
            offsets[spec.name] = (start, reader.bytes_consumed())
            continue

        # A target of an Offset field is read from the recorded offset,
        # then the reader position is restored to the furthest of the
        # sequential position and the target's end, so the model's
        # consumed bytes cover both the sequential layout and data
        # placed ahead of it (overlap reads restore to the sequential
        # position, since that is further).
        offset_spec = offset_by_target.get(spec.name)
        if offset_spec is not None:
            assert offset_spec.offset is not None
            off_value = values.get(offset_spec.name)
            if not isinstance(off_value, int):
                raise DecodeError(
                    f"Offset field {offset_spec.name} has no value",
                    path=field_path,
                    reason="Offset field has no value",
                )
            base_pos = (
                0
                if offset_spec.offset.base == "start"
                else offsets[offset_spec.name][0]
            )
            target_pos = base_pos + off_value
            reader.seek(target_pos, field_path)
            value = _decode_field(
                spec, reader, byte_order, field_path, values, specs_by_name
            )
            target_size = reader.bytes_consumed() - target_pos
            reader.seek(max(start + target_size, target_pos + target_size), field_path)
        else:
            value = _decode_field(
                spec, reader, byte_order, field_path, values, specs_by_name
            )
        if spec.const is not None and value != spec.const.value:
            raise DecodeError(
                f"Constant field {field_path} mismatch",
                path=field_path,
                expected=spec.const.value,
                received=value,
                reason="Constant field mismatch",
            )
        values[spec.name] = value
        # bytes_consumed() counts a partially-read byte, so a bit
        # field's recorded range includes its final partial byte.
        offsets[spec.name] = (start, reader.bytes_consumed())

    # Verify derived lengths/counts. A derived field whose When
    # condition was false is absent, so there is nothing to verify.
    for spec in specs:
        if spec.name in skipped:
            continue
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
                    received=values.get(spec.name),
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
                    received=values.get(spec.name),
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
                received=values.get(spec.name),
                reason="Checksum mismatch",
            )

    # Validate constraints on decoded values.
    for spec in specs:
        if spec.name in values and values[spec.name] is not None:
            if spec.magic is not None or spec.padding is not None:
                continue
            field_path = f"{path}.{spec.name}" if path else spec.name
            check_constraints(spec, values[spec.name], field_path)

    instance = object.__new__(cls)
    instance.__dict__.update(values)
    run_model_validators(instance, path)
    return instance


def run_model_validators(instance: Any, path: str) -> None:
    """Run a model's cross-field validation hook, if it defines one.

    A model may define ``__binal_validate__(self)`` to check invariants
    spanning several fields; it raises ValidationError when the
    instance is invalid. It runs after construction and after decode.
    """
    hook = getattr(instance, "__binal_validate__", None)
    if hook is None:
        return
    try:
        hook()
    except ValidationError:
        raise
    except Exception as exc:
        raise ValidationError(
            f"Model validation failed for {type(instance).__name__}: {exc}",
            path=path or type(instance).__name__,
        ) from exc


def _decode_model(
    spec: FieldSpec,
    reader: Reader,
    byte_order: str,
    path: str,
    values: dict[str, Any],
) -> Any:
    """Decode a nested model field, honoring a Prefixed/Sized/Fixed frame.

    A bounded model is read as exactly the framed bytes and must
    consume all of them; an unframed model decodes directly from the
    reader.
    """
    if spec.prefixed is None and spec.sized is None and spec.fixed is None:
        return decode_into(
            spec.nested, reader, effective_byte_order(spec, byte_order), path
        )
    if spec.prefixed is not None:
        length = _read_prefix(reader, spec.prefixed.prefix_type, byte_order, path)
    elif spec.fixed is not None:
        length = spec.fixed.length
    else:  # Sized
        sized_len = values.get(spec.sized.field)  # type: ignore[union-attr]
        if sized_len is None:
            # The length field was skipped by its When condition.
            remaining = reader.remaining()
            _check_field_length(reader, remaining, path)
            sub = Reader(
                reader.read_to_end(path),
                bit_order=reader.bit_order,
                limits=reader.limits,
            )
            sub.depth = reader.depth
            return decode_into(
                spec.nested,
                sub,
                effective_byte_order(spec, byte_order),
                path,
            )
        length = int(sized_len)
    _check_field_length(reader, length, path)
    raw = reader.read_bytes(length, path)
    sub_reader = Reader(raw, bit_order=reader.bit_order, limits=reader.limits)
    sub_reader.depth = reader.depth
    inst = decode_into(
        spec.nested,
        sub_reader,
        effective_byte_order(spec, byte_order),
        path,
    )
    if sub_reader.bytes_consumed() != len(raw):
        raise DecodeError(
            "Bounded model did not consume its full frame",
            path=path,
            expected=f"{len(raw)} bytes",
            received=sub_reader.bytes_consumed(),
            reason="Bounded model did not consume its full frame",
        )
    return inst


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
        storage_value = _decode_storage(
            storage_spec, reader, byte_order, path, values, specs_by_name
        )
        try:
            return codec.decode(storage_value)
        except BinalError:
            raise
        except Exception as exc:
            raise DecodeError(
                f"Codec for {path} failed to decode {storage_value!r}: {exc}",
                path=path,
            ) from exc

    if spec.kind == "int" and spec.int_spec is not None:
        value = reader.read_int(
            spec.int_spec.bits,
            spec.int_spec.signed,
            effective_byte_order(spec, byte_order),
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
        return reader.read_float(
            spec.float_spec.bits, effective_byte_order(spec, byte_order), path
        )
    if spec.kind == "bool":
        raw = reader.read_bytes(1, path)
        if raw[0] not in (0, 1):
            raise DecodeError(
                "Invalid boolean byte",
                path=path,
                expected="0 or 1",
                received=raw[0],
                reason="Invalid boolean byte",
            )
        return bool(raw[0])
    if spec.kind == "bit":
        width = spec.bits.width if spec.bits else 1
        raw = reader.read_bits(width, path)
        # bool bit fields decode to bool.
        if spec.origin is bool:
            return bool(raw)
        if spec.bits is not None and spec.bits.signed and raw & (1 << (width - 1)):
            return raw - (1 << width)
        return raw
    if spec.kind == "bytes":
        if spec.prefixed is not None:
            length = _read_prefix(reader, spec.prefixed.prefix_type, byte_order, path)
            _check_field_length(reader, length, path)
            return reader.read_bytes(length, path)
        if spec.fixed is not None:
            raw = reader.read_bytes(spec.fixed.length, path)
            # Fixed bytes are zero-padded on encode; strip the padding
            # so decode(encode(x)) == x. Values with meaningful trailing
            # zero bytes need Prefixed or Sized instead.
            return raw.rstrip(b"\x00")
        if spec.sized is not None:
            length = values.get(spec.sized.field)
            if length is None:
                # The length field was skipped by its When condition,
                # so there is no size to read: the field takes the
                # rest of the input (it is the last field; the
                # compiler enforces that).
                remaining = reader.remaining()
                _check_field_length(reader, remaining, path)
                return reader.read_to_end(path)
            _check_field_length(reader, int(length), path)
            return reader.read_bytes(int(length), path)
        # Greedy: read remaining bytes.
        remaining = reader.remaining()
        _check_field_length(reader, remaining, path)
        return reader.read_to_end(path)
    if spec.kind == "str":
        encoding = (
            (spec.fixed.encoding if spec.fixed else None)
            or (spec.prefixed.encoding if spec.prefixed else None)
            or (spec.null_terminated.encoding if spec.null_terminated else None)
            or "utf-8"
        )
        if spec.prefixed is not None:
            length = _read_prefix(reader, spec.prefixed.prefix_type, byte_order, path)
            _check_field_length(reader, length, path)
            raw = reader.read_bytes(length, path)
            return _decode_str(raw, encoding, path)
        if spec.fixed is not None:
            raw = reader.read_bytes(spec.fixed.length, path)
            if encoding in (
                "utf-16",
                "utf-16-le",
                "utf-16-be",
                "utf-32",
                "utf-32-le",
                "utf-32-be",
            ):
                # Multi-byte encodings contain NUL bytes inside ordinary
                # characters; strip trailing NUL characters instead.
                return _decode_str(raw, encoding, path).rstrip("\x00")
            head, sep, tail = raw.partition(b"\x00")
            if sep and any(tail):
                raise DecodeError(
                    "Non-zero bytes after NUL in fixed string",
                    path=path,
                    expected="zero padding after the terminating NUL",
                    received=raw,
                    reason="Non-zero bytes after NUL in fixed string",
                )
            return _decode_str(head, encoding, path)
        if spec.null_terminated is not None:
            buf = bytearray()
            while True:
                byte = reader.read_bytes(1, path)
                if byte == b"\x00":
                    break
                buf.extend(byte)
            return _decode_str(bytes(buf), encoding, path)
        if spec.sized is not None:
            length = values.get(spec.sized.field)
            if length is None:
                # The length field was skipped by its When condition:
                # the field takes the rest of the input.
                raw = reader.read_to_end(path)
                return _decode_str(raw, encoding, path)
            _check_field_length(reader, int(length), path)
            raw = reader.read_bytes(int(length), path)
            return _decode_str(raw, encoding, path)
        raise DecodeError(f"String field {path} needs a length mechanism", path=path)
    if spec.kind == "list":
        if spec.terminated is not None:
            return _decode_terminated_array(spec, reader, byte_order, path)
        if spec.greedy is not None:
            return _decode_greedy_array(spec, reader, byte_order, path)
        if spec.array is not None and spec.array.count_prefix is not None:
            count = _read_prefix(reader, spec.array.count_prefix, byte_order, path)
        elif spec.array is not None and isinstance(spec.array.count, int):
            count = spec.array.count
        elif spec.array is not None and isinstance(spec.array.count, str):
            count_val = values.get(spec.array.count)
            if count_val is None:
                # The count field was skipped by its When condition,
                # so there is no count to read: the array takes the
                # rest of the input, element by element (it is the
                # last field; the compiler enforces that).
                return _decode_greedy_array(spec, reader, byte_order, path)
            count = int(count_val)
        else:
            raise DecodeError(f"Array {path} has no count mechanism", path=path)
        if count < 0:
            raise DecodeError(
                f"Negative count {count}",
                path=path,
                offset=reader.pos,
                expected="a non-negative count",
                received=count,
                reason="Negative count",
            )
        if count > reader.limits.max_collection_size:
            raise DecodeError(
                f"Collection size {count} exceeds limit "
                f"{reader.limits.max_collection_size}",
                path=path,
                expected=f"at most {reader.limits.max_collection_size}",
                received=count,
                reason="Collection too large",
            )
        elem_spec = spec.element_spec
        if elem_spec is None:
            raise DecodeError(f"No element spec for {path}", path=path)
        # A claimed count that cannot possibly fit in the remaining
        # input fails fast instead of looping (this also bounds
        # zero-size elements, which consume no input at all). A
        # streaming reader does not know its total remaining input, so
        # the check is skipped there; the per-element reads fail at EOF
        # and max_collection_size still bounds zero-size elements.
        min_size = _min_element_bytes(elem_spec)
        total = reader.remaining_total()
        if total is not None and min_size and count * min_size > total:
            raise DecodeError(
                f"Collection {path} of {count} elements does not fit in "
                f"the remaining input",
                path=path,
                expected=f"at least {count * min_size} bytes",
                available=total,
                reason="Collection too large for input",
            )
        items: list[Any] = []
        for i in range(count):
            items.append(_decode_element(elem_spec, reader, byte_order, f"{path}[{i}]"))
        return items
    if spec.kind == "model" and spec.nested is not None:
        return _decode_model(spec, reader, byte_order, path, values)
    if spec.kind == "enum" and spec.enum_type is not None:
        underlying = spec.int_spec or IntegerCodec(bits=8, signed=False)
        raw = reader.read_int(
            underlying.bits,
            underlying.signed,
            effective_byte_order(spec, byte_order),
            path,
        )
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
                received=raw,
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
            return decode_into(
                variant, reader, effective_byte_order(spec, byte_order), path
            )
        raise DecodeError(
            f"Unsupported union field {path} (needs TaggedUnion)", path=path
        )
    raise DecodeError(f"Unsupported field kind {spec.kind!r} for {path}", path=path)


def _decode_storage(
    storage_spec: FieldSpec,
    reader: Reader,
    byte_order: str,
    path: str,
    values: dict[str, Any],
    specs_by_name: dict[str, FieldSpec],
) -> Any:
    try:
        if storage_spec.kind in ("bytes", "str"):
            return _decode_field(
                storage_spec, reader, byte_order, path, values, specs_by_name
            )
        if storage_spec.kind == "model" and storage_spec.nested is not None:
            return _decode_model(storage_spec, reader, byte_order, path, values)
        if storage_spec.int_spec is not None:
            return reader.read_int(
                storage_spec.int_spec.bits,
                storage_spec.int_spec.signed,
                effective_byte_order(storage_spec, byte_order),
                path,
            )
        if storage_spec.float_spec is not None:
            return reader.read_float(
                storage_spec.float_spec.bits,
                effective_byte_order(storage_spec, byte_order),
                path,
            )
    except BinalError:
        raise
    except Exception as exc:
        raise DecodeError(
            f"Cannot decode storage value for {path}: {exc}", path=path
        ) from exc
    raise DecodeError(f"Unsupported codec storage type for {path}", path=path)


def _decode_element(
    elem_spec: FieldSpec, reader: Reader, byte_order: str, path: str
) -> Any:
    if elem_spec.kind == "codec" and elem_spec.codec is not None:
        codec = (
            elem_spec.codec
            if not isinstance(elem_spec.codec, type)
            else elem_spec.codec()
        )
        storage_spec = elem_spec.codec_storage_spec
        if storage_spec is None:
            raise DecodeError(f"Codec for {path} has no storage type", path=path)
        storage_value = _decode_storage(storage_spec, reader, byte_order, path, {}, {})
        try:
            return codec.decode(storage_value)
        except BinalError:
            raise
        except Exception as exc:
            raise DecodeError(
                f"Codec for {path} failed to decode {storage_value!r}: {exc}",
                path=path,
            ) from exc
    if elem_spec.kind == "model" and elem_spec.nested is not None:
        return _decode_model(elem_spec, reader, byte_order, path, {})
    if elem_spec.kind == "enum" and elem_spec.enum_type is not None:
        underlying = elem_spec.int_spec or IntegerCodec(bits=8, signed=False)
        raw = reader.read_int(
            underlying.bits,
            underlying.signed,
            effective_byte_order(elem_spec, byte_order),
            path,
        )
        try:
            return elem_spec.enum_type(raw)
        except ValueError:
            on_unknown = (
                elem_spec.enum_field.on_unknown if elem_spec.enum_field else "raise"
            )
            if on_unknown == "keep":
                return raw
            raise DecodeError(
                f"Unknown enum value {raw} for {elem_spec.enum_type.__name__}",
                path=path,
                expected=f"a value of {elem_spec.enum_type.__name__}",
                received=raw,
                reason="Unknown enum value",
            ) from None
    if elem_spec.kind == "varint" and elem_spec.varint_spec is not None:
        return reader.read_varint(
            elem_spec.varint_spec.kind,
            elem_spec.varint_spec.zigzag,
            bits=elem_spec.varint_spec.bits,
            path=path,
        )
    if elem_spec.int_spec is not None:
        value = reader.read_int(
            elem_spec.int_spec.bits,
            elem_spec.int_spec.signed,
            effective_byte_order(elem_spec, byte_order),
            path,
        )
        _check_int_range(elem_spec, value, path)
        return value
    if elem_spec.float_spec is not None:
        return reader.read_float(
            elem_spec.float_spec.bits, effective_byte_order(elem_spec, byte_order), path
        )
    if elem_spec.kind == "bool":
        raw = reader.read_bytes(1, path)
        if raw[0] not in (0, 1):
            raise DecodeError(
                "Invalid boolean byte",
                path=path,
                expected="0 or 1",
                received=raw[0],
                reason="Invalid boolean byte",
            )
        return bool(raw[0])
    if elem_spec.kind == "bit":
        width = elem_spec.bits.width if elem_spec.bits else 1
        raw = reader.read_bits(width, path)
        if elem_spec.origin is bool:
            return bool(raw)
        if (
            elem_spec.bits is not None
            and elem_spec.bits.signed
            and raw & (1 << (width - 1))
        ):
            return raw - (1 << width)
        return raw
    if elem_spec.kind == "bytes":
        if elem_spec.prefixed is not None:
            length = _read_prefix(
                reader, elem_spec.prefixed.prefix_type, byte_order, path
            )
            _check_field_length(reader, length, path)
            return reader.read_bytes(length, path)
        if elem_spec.fixed is not None:
            raw = reader.read_bytes(elem_spec.fixed.length, path)
            return raw.rstrip(b"\x00")
        raise DecodeError(f"Unsupported bytes array element for {path}", path=path)
    if elem_spec.kind == "str":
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
        if elem_spec.prefixed is not None:
            length = _read_prefix(
                reader, elem_spec.prefixed.prefix_type, byte_order, path
            )
            _check_field_length(reader, length, path)
            raw = reader.read_bytes(length, path)
            return _decode_str(raw, encoding, path)
        if elem_spec.fixed is not None:
            raw = reader.read_bytes(elem_spec.fixed.length, path)
            head, sep, tail = raw.partition(b"\x00")
            if sep and any(tail):
                raise DecodeError(
                    "Non-zero bytes after NUL in fixed string",
                    path=path,
                    expected="zero padding after the terminating NUL",
                    received=raw,
                    reason="Non-zero bytes after NUL in fixed string",
                )
            return _decode_str(head, encoding, path)
        if elem_spec.null_terminated is not None:
            buf = bytearray()
            while True:
                byte = reader.read_bytes(1, path)
                if byte == b"\x00":
                    break
                buf.extend(byte)
            return _decode_str(bytes(buf), encoding, path)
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
