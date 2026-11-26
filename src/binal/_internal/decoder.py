"""Decoding: binary -> Python objects.

There is one decoding function, :func:`decode_value`: it dispatches on
the field's :class:`~binal._internal.btype.BinaryType` (``match btype:``)
and is used for fields, list elements, and codec storages alike -- the
old field/element/storage tables were three copies of the same dispatch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from ..errors import BinalError, DecodeError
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
from .buffer import Reader
from .compiler import prefix_spec
from .encoder import check_int_range, derived_length
from .spec import FieldSpec
from .validate import validate_model, validate_value

if TYPE_CHECKING:
    from ..model import BinaryModel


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


def _min_element_bytes(btype: BinaryType) -> int:
    """Minimum bytes one list element can occupy (0 if unknown)."""
    match unwrap(btype):
        case BitType():
            return 0
        case VarIntType():
            return 1
        case IntType(bits=bits):
            return bits // 8
        case FloatType(bits=bits):
            return bits // 8
        case BoolType():
            return 1
        case EnumType(underlying=underlying):
            return underlying.bits // 8
        case ModelType(cls=cls):
            size = cls.fixed_size()
            return size if size is not None else 0
        case BytesType(frame=frame) | StrType(frame=frame):
            match frame:
                case FixedFrame(length=length):
                    return length
                case PrefixedFrame(prefix=prefix):
                    codec = prefix_spec(prefix)
                    if isinstance(codec, IntegerCodec):
                        return codec.bits // 8
                    return 1
                case NullTerminatedFrame():
                    return 1
                case _:
                    return 0
        case CodecType(storage=storage):
            return _min_element_bytes(storage)
        case _:
            return 0


def _min_element_bits(btype: BinaryType) -> int | None:
    """Minimum bits one list element occupies, or None if unknown.

    Used to stop a greedy (count-less) array cleanly at padding bits:
    when fewer bits remain than a fixed-size element needs, the input
    has ended between elements rather than mid-element.
    """
    match unwrap(btype):
        case BitType(width=width):
            return width
        case VarIntType():
            return None
        case IntType(bits=bits):
            return bits
        case FloatType(bits=bits):
            return bits
        case BoolType():
            return 8
        case EnumType(underlying=underlying):
            return underlying.bits
        case ModelType(cls=cls):
            size = cls.fixed_size()
            return size * 8 if size is not None else None
        case (
            BytesType(frame=FixedFrame(length=length))
            | StrType(frame=FixedFrame(length=length))
        ):
            return length * 8
        case CodecType(storage=storage):
            return _min_element_bits(storage)
        case _:
            return None


def _decode_greedy_array(
    btype: ListType,
    reader: Reader,
    byte_order: str,
    path: str,
    values: dict[str, Any],
) -> list[Any]:
    """Decode an array with no count, reading elements to end of input.

    Used when the array's count field was skipped by its When
    condition. On a stream the total is unknown, so elements are read
    until the stream ends; in memory, a fixed-size element stops
    cleanly at padding bits that cannot form another element.
    """
    min_bits = _min_element_bits(btype.element)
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
            decode_value(
                btype.element, reader, byte_order, f"{path}[{len(items)}]", values
            )
        )
        if reader.bits_consumed() == before:
            raise DecodeError(
                f"Array {path} made no progress",
                path=path,
                reason="No progress reading array",
            )
    return items


def _decode_terminated_array(
    btype: ListType,
    reader: Reader,
    byte_order: str,
    path: str,
    values: dict[str, Any],
) -> list[Any]:
    """Decode a sentinel-terminated array.

    Elements are read until one matches the sentinel (a value, or a
    predicate when the sentinel is callable). The terminator is
    consumed and included only when ``include`` is set. Reaching the
    end of the input without the terminator is a decode error, as is
    an element that consumes no bytes without terminating.
    """
    assert isinstance(btype.count, CountTerminated)
    sentinel = btype.count.sentinel
    include = btype.count.include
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
            item = decode_value(
                btype.element, reader, byte_order, f"{path}[{len(items)}]", values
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


def _decode_list(
    btype: ListType,
    reader: Reader,
    byte_order: str,
    path: str,
    values: dict[str, Any],
) -> list[Any]:
    match btype.count:
        case CountTerminated():
            return _decode_terminated_array(btype, reader, byte_order, path, values)
        case CountGreedy():
            return _decode_greedy_array(btype, reader, byte_order, path, values)
        case CountPrefix(prefix=prefix):
            count = _read_prefix(reader, prefix, byte_order, path)
        case CountFixed(n=n):
            count = n
        case CountRef(field=field_name):
            count_val = values.get(field_name)
            if count_val is None:
                # The count field was skipped by its When condition,
                # so there is no count to read: the array takes the
                # rest of the input, element by element (it is the
                # last field; the compiler enforces that).
                return _decode_greedy_array(btype, reader, byte_order, path, values)
            count = int(count_val)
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
    # A claimed count that cannot possibly fit in the remaining
    # input fails fast instead of looping (this also bounds
    # zero-size elements, which consume no input at all). A
    # streaming reader does not know its total remaining input, so
    # the check is skipped there; the per-element reads fail at EOF
    # and max_collection_size still bounds zero-size elements.
    min_size = _min_element_bytes(btype.element)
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
        items.append(
            decode_value(btype.element, reader, byte_order, f"{path}[{i}]", values)
        )
    return items


def _decode_nested_model[ModelT: "BinaryModel"](
    cls: type[ModelT],
    reader: Reader,
    byte_order: str,
    path: str,
) -> ModelT:
    """Decode a nested model value with the model's own bit order.

    The mirror of :func:`encoder._encode_nested_model`: the reader's
    bit order switches to the nested model's bit order around the
    call -- aligning to the next byte boundary on entry and exit
    when the order changes -- and is restored afterwards.
    """
    bit_order = getattr(cls, "_binal_bit_order", "msb")
    previous = reader.bit_order
    reader.set_bit_order(bit_order)
    try:
        return decode_into(cls, reader, byte_order, path)
    finally:
        reader.set_bit_order(previous)


def _decode_model_value(
    btype: ModelType,
    reader: Reader,
    byte_order: str,
    path: str,
    values: dict[str, Any],
) -> Any:
    """Decode a nested model value, honoring a Prefixed/Sized/Exact frame.

    A bounded model is read as exactly the framed bytes and must
    consume all of them; an unframed model decodes directly from the
    reader. The nested model's own class-level orders win over the
    parent's; a field-level ``ByteOrder`` marker wins over both. The
    frame prefix itself is read with the parent's byte order (it
    belongs to the parent field); the framed content uses the nested
    model's orders.
    """
    order = btype.byte_order or getattr(btype.cls, "_binal_byte_order", "big")
    # The compiler only builds ModelType for BinaryModel subclasses;
    # the Protocol type exists to keep btype free of the model import.
    cls = cast("type[BinaryModel]", btype.cls)
    if btype.frame is None:
        # Fast path: the nested model's bit order agrees with the
        # reader's, so no switch is needed -- and no extra stack
        # frame, which matters for deeply nested models (each level
        # already costs several frames against the recursion limit).
        if getattr(cls, "_binal_bit_order", "msb") == reader.bit_order:
            return decode_into(cls, reader, order, path)
        return _decode_nested_model(cls, reader, order, path)
    match btype.frame:
        case PrefixedFrame(prefix=prefix):
            length = _read_prefix(reader, prefix, byte_order, path)
        case FixedFrame(length=length):
            pass
        case SizedFrame(field=field_name):
            sized_len = values.get(field_name)
            if sized_len is None:
                # The length field was skipped by its When condition.
                remaining = reader.remaining()
                _check_field_length(reader, remaining, path)
                sub = Reader(
                    reader.read_to_end(path),
                    bit_order=getattr(cls, "_binal_bit_order", "msb"),
                    limits=reader.limits,
                )
                sub.depth = reader.depth
                return decode_into(cls, sub, order, path)
            length = int(sized_len)
        case NullTerminatedFrame():
            # Unreachable: the compiler rejects NullTerminated on models.
            raise DecodeError(f"Unsupported model frame for {path}", path=path)
    _check_field_length(reader, length, path)
    raw = reader.read_bytes(length, path)
    sub_reader = Reader(
        raw, bit_order=getattr(cls, "_binal_bit_order", "msb"), limits=reader.limits
    )
    sub_reader.depth = reader.depth
    inst = decode_into(cls, sub_reader, order, path)
    if sub_reader.bytes_consumed() != len(raw):
        raise DecodeError(
            "Bounded model did not consume its full frame",
            path=path,
            expected=f"{len(raw)} bytes",
            received=sub_reader.bytes_consumed(),
            reason="Bounded model did not consume its full frame",
        )
    return inst


def decode_value(
    btype: BinaryType,
    reader: Reader,
    byte_order: str,
    path: str,
    values: dict[str, Any],
) -> Any:
    """Decode one value of the given binary type.

    The single decoding dispatch, used for fields, list elements, and
    codec storages alike. ``values`` is the enclosing model's values
    decoded so far, which ``Sized`` frames, list counts, and union
    discriminators resolve against -- elements and storages receive
    the same map as fields, so a ``Sized`` element resolves exactly
    like a ``Sized`` field (an element is a field in a different
    position).
    """
    if isinstance(btype, ConstrainedType):
        # Element/storage constraints are checked by the single
        # validation pass at the end of decoding (validate_model),
        # which walks every field's type including its elements --
        # decoding the value itself needs no constraint check here.
        return decode_value(btype.inner, reader, byte_order, path, values)
    match btype:
        case CodecType(codec=codec, storage=storage):
            storage_start = reader.bytes_consumed()
            storage_value = decode_value(storage, reader, byte_order, path, values)
            # The storage value against the storage type's
            # constraints, before the codec sees it.
            validate_value(storage, storage_value, path, offset=storage_start)
            codec_obj = codec if not isinstance(codec, type) else codec()
            try:
                return codec_obj.decode(storage_value)
            except BinalError:
                raise
            except Exception as exc:
                raise DecodeError(
                    f"Codec for {path} failed to decode {storage_value!r}: {exc}",
                    path=path,
                ) from exc
        case IntType() as t:
            value = reader.read_int(t.bits, t.signed, t.byte_order or byte_order, path)
            check_int_range(t, value, path)
            return value
        case VarIntType() as t:
            return reader.read_varint(t.kind, t.zigzag, bits=t.bits, path=path)
        case FloatType() as t:
            return reader.read_float(t.bits, t.byte_order or byte_order, path)
        case BoolType():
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
        case BitType() as t:
            raw = reader.read_bits(t.width, path)
            # bool bit fields decode to bool.
            if t.is_bool:
                return bool(raw)
            value = raw
            if t.signed and raw & (1 << (t.width - 1)):
                value = raw - (1 << t.width)
            if t.enum_cls is not None:
                try:
                    return t.enum_cls(value)
                except ValueError:
                    if t.on_unknown == "keep":
                        return value
                    raise DecodeError(
                        f"Unknown enum value {value} for {t.enum_cls.__name__}",
                        path=path,
                        expected=f"a value of {t.enum_cls.__name__}",
                        received=value,
                        reason="Unknown enum value",
                    ) from None
            return value
        case BytesType(frame=frame):
            match frame:
                case PrefixedFrame(prefix=prefix):
                    length = _read_prefix(reader, prefix, byte_order, path)
                    _check_field_length(reader, length, path)
                    return reader.read_bytes(length, path)
                case FixedFrame(length=length, exact=exact, pad=pad, strip=strip):
                    raw = reader.read_bytes(length, path)
                    if exact:
                        # Exact bytes are data: no stripping, no
                        # validation of trailing bytes.
                        return raw
                    return raw.rstrip(pad) if strip else raw
                case SizedFrame(field=field_name):
                    length = values.get(field_name)
                    if length is None:
                        # The length field was skipped by its When
                        # condition, so there is no size to read: the
                        # field takes the rest of the input (it is the
                        # last field; the compiler enforces that).
                        remaining = reader.remaining()
                        _check_field_length(reader, remaining, path)
                        return reader.read_to_end(path)
                    _check_field_length(reader, int(length), path)
                    return reader.read_bytes(int(length), path)
                case None:
                    # Greedy: read remaining bytes.
                    remaining = reader.remaining()
                    _check_field_length(reader, remaining, path)
                    return reader.read_to_end(path)
                case NullTerminatedFrame():
                    # Unreachable: the compiler rejects NullTerminated
                    # on bytes.
                    raise DecodeError(f"Unsupported bytes frame for {path}", path=path)
        case StrType(frame=frame, encoding=encoding):
            match frame:
                case PrefixedFrame(prefix=prefix):
                    length = _read_prefix(reader, prefix, byte_order, path)
                    _check_field_length(reader, length, path)
                    raw = reader.read_bytes(length, path)
                    return _decode_str(raw, encoding, path)
                case FixedFrame(length=length, exact=exact, pad=pad, strip=strip):
                    raw = reader.read_bytes(length, path)
                    if exact:
                        # Exact strings decode exactly `length` bytes:
                        # no NUL splitting, no stripping.
                        return _decode_str(raw, encoding, path)
                    if not strip:
                        # Padded with strip=False preserves the field
                        # as decoded, padding included.
                        return _decode_str(raw, encoding, path)
                    if pad != b"\x00":
                        # A non-NUL pad strips trailing pad characters
                        # (the compiler guarantees the pad decodes to
                        # exactly one character).
                        return _decode_str(raw, encoding, path).rstrip(
                            pad.decode(encoding)
                        )
                    if encoding in (
                        "utf-16",
                        "utf-16-le",
                        "utf-16-be",
                        "utf-32",
                        "utf-32-le",
                        "utf-32-be",
                    ):
                        # Multi-byte encodings contain NUL bytes inside
                        # ordinary characters; strip trailing NUL
                        # characters instead.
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
                case NullTerminatedFrame():
                    buf = bytearray()
                    while True:
                        byte = reader.read_bytes(1, path)
                        if byte == b"\x00":
                            break
                        buf.extend(byte)
                    return _decode_str(bytes(buf), encoding, path)
                case SizedFrame(field=field_name):
                    length = values.get(field_name)
                    if length is None:
                        # The length field was skipped by its When
                        # condition: the field takes the rest of the
                        # input.
                        raw = reader.read_to_end(path)
                        return _decode_str(raw, encoding, path)
                    _check_field_length(reader, int(length), path)
                    raw = reader.read_bytes(int(length), path)
                    return _decode_str(raw, encoding, path)
                case None:
                    raise DecodeError(
                        f"String field {path} needs a length mechanism",
                        path=path,
                    )
        case ListType() as t:
            return _decode_list(t, reader, byte_order, path, values)
        case ModelType() as t:
            return _decode_model_value(t, reader, byte_order, path, values)
        case EnumType() as t:
            raw = reader.read_int(
                t.underlying.bits,
                t.underlying.signed,
                t.underlying.byte_order or byte_order,
                path,
            )
            try:
                return t.enum_cls(raw)
            except ValueError:
                if t.on_unknown == "keep":
                    return raw
                raise DecodeError(
                    f"Unknown enum value {raw} for {t.enum_cls.__name__}",
                    path=path,
                    expected=f"a value of {t.enum_cls.__name__}",
                    received=raw,
                    reason="Unknown enum value",
                ) from None
        case UnionType() as t:
            discriminator = values.get(t.tagged_union.discriminator)
            variant = t.tagged_union.variants.get(discriminator)
            if variant is None:
                raise DecodeError(
                    f"No union variant for discriminator {discriminator!r}",
                    path=path,
                    reason="Unknown discriminator",
                )
            # A union variant uses its own class-level orders.
            # Fast path when the bit order agrees, to keep deeply
            # nested unions within the recursion limit.
            variant_order = getattr(variant, "_binal_byte_order", "big")
            if getattr(variant, "_binal_bit_order", "msb") == reader.bit_order:
                return decode_into(variant, reader, variant_order, path)
            return _decode_nested_model(variant, reader, variant_order, path)
    raise DecodeError(f"Unsupported binary type for {path}", path=path)


def decode_into[ModelT: "BinaryModel"](
    cls: type[ModelT],
    reader: Reader,
    byte_order: str,
    path: str = "",
) -> ModelT:
    if reader.depth >= reader.limits.max_nesting_depth:
        raise DecodeError(
            "Maximum nesting depth exceeded",
            path=path or cls.__name__,
            reason="Maximum nesting depth exceeded",
        )
    reader.depth += 1
    try:
        if getattr(cls, "_binal_bit_storage_bits", None) is not None:
            return _decode_storage_model(cls, reader, byte_order, path)
        return _decode_into_inner(cls, reader, byte_order, path)
    finally:
        reader.depth -= 1


def _decode_storage_model[ModelT: "BinaryModel"](
    cls: type[ModelT],
    reader: Reader,
    byte_order: str,
    path: str = "",
) -> ModelT:
    """Decode a ``BitModel`` with storage.

    The mirror of :func:`encoder._encode_storage_model`: the storage
    bytes are read whole (``read_bytes`` aligns to the next byte
    boundary first), the storage byte order is undone, and the fields
    are decoded from a sub-reader carrying the model's bit order.
    Validation error offsets inside the model are relative to the
    start of the storage, since the fields were decoded from the
    sub-reader.
    """
    storage_bits = getattr(cls, "_binal_bit_storage_bits", None)
    assert storage_bits is not None
    nbytes = storage_bits // 8
    raw = reader.read_bytes(nbytes, path)
    storage_order = getattr(cls, "_binal_bit_storage_order", None) or byte_order
    bit_order = getattr(cls, "_binal_bit_order", "msb")
    if (bit_order == "msb") != (storage_order == "big"):
        raw = raw[::-1]
    sub = Reader(
        raw,
        bit_order=bit_order,
        limits=reader.limits,
    )
    sub.depth = reader.depth
    instance = _decode_into_inner(cls, sub, byte_order, path)
    if sub.bytes_consumed() != nbytes:
        raise DecodeError(
            f"BitModel {cls.__name__} storage not fully consumed",
            path=path or cls.__name__,
            expected=f"{nbytes} bytes",
            received=sub.bytes_consumed(),
            reason="BitModel storage not fully consumed",
        )
    return instance


def _decode_into_inner[ModelT: "BinaryModel"](
    cls: type[ModelT],
    reader: Reader,
    byte_order: str,
    path: str = "",
) -> ModelT:
    specs = cls._binal_specs()  # type: ignore[reportPrivateUsage]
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
            btype = unwrap(spec.btype)
            if not isinstance(btype, IntType):
                raise DecodeError(
                    "Checksum field needs an integer type", path=field_path
                )
            raw_val = reader.read_int(
                btype.bits,
                btype.signed,
                btype.byte_order or byte_order,
                field_path,
            )
            values[spec.name] = raw_val
            offsets[spec.name] = (start, reader.bytes_consumed())
            checksum_specs.append(spec)
            continue
        if spec.length_of is not None or spec.count_of is not None:
            btype = unwrap(spec.btype)
            if not isinstance(btype, IntType):
                raise DecodeError(
                    "Derived length field needs an integer type", path=field_path
                )
            raw_val = reader.read_int(
                btype.bits,
                btype.signed,
                btype.byte_order or byte_order,
                field_path,
            )
            values[spec.name] = raw_val
            offsets[spec.name] = (start, reader.bytes_consumed())
            continue
        if spec.offset is not None:
            btype = unwrap(spec.btype)
            if not isinstance(btype, IntType):
                raise DecodeError("Offset field needs an integer type", path=field_path)
            raw_val = reader.read_int(
                btype.bits,
                btype.signed,
                btype.byte_order or byte_order,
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
            value = decode_value(spec.btype, reader, byte_order, field_path, values)
            target_size = reader.bytes_consumed() - target_pos
            reader.seek(max(start + target_size, target_pos + target_size), field_path)
        else:
            value = decode_value(spec.btype, reader, byte_order, field_path, values)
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
            expected = derived_length(
                target, target_spec.btype if target_spec is not None else None
            )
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

    instance = object.__new__(cls)
    instance.__dict__.update(values)
    # One validation pass for the whole decoded instance: field
    # types, field and element constraints, nested models, derived
    # consistency, then __binal_validate__. Checksums and derived
    # lengths/counts were already verified above, so a corrupt wire
    # raises DecodeError before any semantic error.
    validate_model(
        instance,
        path=path or cls.__name__,
        phase="decode",
        field_offsets=offsets,
    )
    return instance


__all__ = ["decode_into", "decode_value"]
