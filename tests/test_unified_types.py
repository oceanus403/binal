"""Field/element/storage matrix for the unified BinaryType representation.

Every binary type must compile and round-trip in all three positions --
as a field, as a list element, and as a codec storage -- through the
single ``compile_binary_type`` / ``encode_value`` / ``decode_value``
path. Cells that used to fail in one position are covered explicitly:

- ``Bool8`` storage compiled but encode/decode raised "Unsupported
  codec storage type";
- ``ULEB128`` storage failed at class definition;
- ``list[UInt8]`` and ``Annotated[int, Bits(4)]`` storage failed at
  compile;
- a codec as a list element lost the enclosing ``values``, so a
  ``Sized`` storage silently misbehaved;
- a ``Sized`` bytes/str/model element was a compile-time SchemaError
  while the same spelling worked as a field (defect D9).

Unsupported combinations must still fail, at class-definition time,
with ``SchemaError`` -- never with an "Unsupported ..." error at
encode/decode time for something that compiled.
"""

from __future__ import annotations

import dataclasses
import enum
from pathlib import Path
from typing import Annotated, Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from binal import (
    SLEB128,
    ULEB128,
    Array,
    BinaryModel,
    Bits,
    Bool8,
    Codec,
    EnumField,
    EvalScope,
    Float32,
    Greedy,
    IncrementalParser,
    Integer,
    NullTerminated,
    Padded,
    Prefixed,
    Sized,
    TaggedUnion,
    UInt8,
    UInt16,
    ZigZag32,
)
from binal._internal.spec import specs_of
from binal._internal.stream import has_greedy_bytes
from binal.errors import SchemaError


class _Inner(BinaryModel):
    a: UInt8
    b: UInt16


class _Color(enum.IntEnum):
    RED = 1
    GREEN = 2


class _ShapeA(BinaryModel):
    x: UInt8


class _ShapeB(BinaryModel):
    x: UInt16


def _identity_codec(storage_ann: Any) -> Codec[Any, Any]:
    """A codec that passes its storage value through unchanged."""

    class _Codec(Codec[Any, Any]):
        storage = storage_ann

        def encode(self, value: Any, scope: EvalScope, /) -> Any:
            return value

        def decode(self, value: Any, scope: EvalScope, /) -> Any:
            return value

    return _Codec()


def _make_model(name: str, annotations: dict[str, Any]) -> type[BinaryModel]:
    return type(
        name,
        (BinaryModel,),
        {"__annotations__": annotations, "__module__": __name__},
    )


def _field_model(ann: Any) -> type[BinaryModel]:
    return _make_model("MatrixField", {"x": ann})


def _element_model(ann: Any) -> type[BinaryModel]:
    return _make_model("MatrixElement", {"xs": Annotated[list[ann], Array(count=1)]})


def _storage_model(ann: Any, py_type: Any) -> type[BinaryModel]:
    return _make_model("MatrixStorage", {"x": Annotated[py_type, _identity_codec(ann)]})


# (label, annotation, sample value, field Python type, positions)
ROWS: list[tuple[str, Any, Any, Any, tuple[str, ...]]] = [
    ("uint8", UInt8, 5, int, ("field", "element", "storage")),
    ("int24", Annotated[int, Integer(24)], 1000, int, ("field", "element", "storage")),
    ("float32", Float32, 1.5, float, ("field", "element", "storage")),
    ("bool8", Bool8, True, bool, ("field", "element", "storage")),
    ("uleb128", ULEB128, 300, int, ("field", "element", "storage")),
    ("sleb128", SLEB128, -5, int, ("field", "element", "storage")),
    ("zigzag32", ZigZag32, -7, int, ("field", "element", "storage")),
    ("bit4", Annotated[int, Bits(4)], 7, int, ("field", "element", "storage")),
    ("bitbool", Annotated[bool, Bits(1)], True, bool, ("field", "element", "storage")),
    (
        "bytes-exact",
        Annotated[bytes, Sized(3)],
        b"abc",
        bytes,
        ("field", "element", "storage"),
    ),
    (
        "bytes-padded",
        Annotated[bytes, Padded(3)],
        b"ab",
        bytes,
        ("field", "element", "storage"),
    ),
    (
        "bytes-prefixed",
        Annotated[bytes, Prefixed(UInt8)],
        b"ab",
        bytes,
        ("field", "element", "storage"),
    ),
    (
        "str-exact",
        Annotated[str, Sized(3)],
        "abc",
        str,
        ("field", "element", "storage"),
    ),
    (
        "str-padded",
        Annotated[str, Padded(3)],
        "ab",
        str,
        ("field", "element", "storage"),
    ),
    (
        "str-prefixed",
        Annotated[str, Prefixed(UInt8)],
        "hi",
        str,
        ("field", "element", "storage"),
    ),
    (
        "str-nullterm",
        Annotated[str, NullTerminated()],
        "hi",
        str,
        ("field", "element", "storage"),
    ),
    (
        "list-uint8",
        Annotated[list[UInt8], Array(count=2)],
        [1, 2],
        list,
        ("field", "storage"),
    ),
    (
        "list-greedy",
        Annotated[list[UInt8], Greedy()],
        [1, 2, 3],
        list,
        ("field", "storage"),
    ),
    ("model", _Inner, _Inner(1, 2), _Inner, ("field", "element", "storage")),
    (
        "model-prefixed",
        Annotated[_Inner, Prefixed(UInt8)],
        _Inner(1, 2),
        _Inner,
        ("field", "element", "storage"),
    ),
    ("enum", _Color, _Color.RED, _Color, ("field", "element", "storage")),
    (
        "enum-field",
        Annotated[_Color, EnumField(UInt16)],
        _Color.GREEN,
        _Color,
        ("field", "element", "storage"),
    ),
    # A bare bytes field is greedy (reads to end of input); bare bytes
    # is not expressible as an element or a storage, so field only.
    ("bytes-greedy", bytes, b"abc", bytes, ("field",)),
]

ROW_BY_LABEL = {label: (ann, value, py_type) for label, ann, value, py_type, _ in ROWS}
CELLS = [
    (label, position) for label, _, _, _, positions in ROWS for position in positions
]


@pytest.mark.parametrize(
    "label,position",
    CELLS,
    ids=[f"{label}-{position}" for label, position in CELLS],
)
def test_matrix_cell(label: str, position: str) -> None:
    ann, value, py_type = ROW_BY_LABEL[label]
    if position == "field":
        cls = _field_model(ann)
        instance = cls(x=value)
    elif position == "element":
        cls = _element_model(ann)
        instance = cls(xs=[value])
    else:
        cls = _storage_model(ann, py_type)
        instance = cls(x=value)
    assert cls.decode(instance.encode()) == instance


# --- Sized (D9): the same spelling in all three positions -----------

SIZED_ROWS: list[tuple[Any, Any, Any]] = [
    (Annotated[bytes, Sized("n")], b"ab", bytes),
    (Annotated[str, Sized("n")], "ab", str),
    (Annotated[_Inner, Sized("n")], _Inner(1, 2), _Inner),
]


@pytest.mark.parametrize("ann,value,py_type", SIZED_ROWS)
def test_sized_field(ann: Any, value: Any, py_type: Any) -> None:
    cls = _make_model("SizedField", {"n": UInt8, "x": ann})
    instance = cls(n=2 if py_type is not _Inner else 3, x=value)
    assert cls.decode(instance.encode()) == instance


@pytest.mark.parametrize("ann,value,py_type", SIZED_ROWS)
def test_sized_element(ann: Any, value: Any, py_type: Any) -> None:
    cls = _make_model(
        "SizedElement",
        {"n": UInt8, "xs": Annotated[list[ann], Array(count=1)]},
    )
    instance = cls(n=2 if py_type is not _Inner else 3, xs=[value])
    assert cls.decode(instance.encode()) == instance


@pytest.mark.parametrize("ann,value,py_type", SIZED_ROWS)
def test_sized_storage(ann: Any, value: Any, py_type: Any) -> None:
    cls = _make_model(
        "SizedStorage",
        {"n": UInt8, "x": Annotated[py_type, _identity_codec(ann)]},
    )
    instance = cls(n=2 if py_type is not _Inner else 3, x=value)
    assert cls.decode(instance.encode()) == instance


# --- Codec as a list element -----------------------------------------


class _PlusOneCodec(Codec[int, int]):
    storage = UInt8

    def encode(self, value: int, scope: EvalScope, /) -> int:
        return value + 1

    def decode(self, value: int, scope: EvalScope, /) -> int:
        return value - 1


class _CodecElements(BinaryModel):
    xs: Annotated[list[Annotated[int, _PlusOneCodec()]], Array(count=2)]


def test_codec_as_list_element() -> None:
    instance = _CodecElements(xs=[1, 2])
    assert instance.encode() == b"\x02\x03"
    assert _CodecElements.decode(b"\x02\x03") == instance


class _SizedStrCodec(Codec[str, bytes]):
    storage = Annotated[bytes, Sized("n")]

    def encode(self, value: str, scope: EvalScope, /) -> bytes:
        return value.encode()

    def decode(self, value: bytes, scope: EvalScope, /) -> str:
        return value.decode()


class _CodecSizedElements(BinaryModel):
    n: UInt8
    xs: Annotated[list[Annotated[str, _SizedStrCodec()]], Array(count=2)]


def test_codec_element_with_sized_storage_gets_enclosing_values() -> None:
    # Two elements: the first must read exactly n bytes, not to the
    # end of the input. Before the unification the element decoder
    # received empty values, so the Sized storage read to end and the
    # second element decoded from nothing.
    instance = _CodecSizedElements(n=2, xs=["ab", "cd"])
    assert instance.encode() == b"\x02abcd"
    assert _CodecSizedElements.decode(b"\x02abcd") == instance


# --- Combinations that must fail at class definition -----------------


@pytest.mark.parametrize(
    "storage,py_type",
    [
        (int, int),
        (str, str),
        (bytes, bytes),
        (list, list),
        (list[UInt8], list),
        (Annotated[bytes, Sized("missing")], bytes),
    ],
)
def test_unsupported_storage_rejected(storage: Any, py_type: Any) -> None:
    with pytest.raises(SchemaError):
        _storage_model(storage, py_type)


@pytest.mark.parametrize("ann", [int, str, bytes, list, list[list[UInt8]]])
def test_unsupported_element_rejected(ann: Any) -> None:
    with pytest.raises(SchemaError):
        _element_model(ann)


def test_union_element_rejected() -> None:
    with pytest.raises(SchemaError):
        _element_model(
            Annotated[
                _ShapeA | _ShapeB,
                TaggedUnion(discriminator="kind", variants={1: _ShapeA, 2: _ShapeB}),
            ]
        )


def test_union_storage_rejected() -> None:
    with pytest.raises(SchemaError):
        _storage_model(
            Annotated[
                _ShapeA | _ShapeB,
                TaggedUnion(discriminator="kind", variants={1: _ShapeA, 2: _ShapeB}),
            ],
            _ShapeA,
        )


def test_bare_int_field_rejected() -> None:
    with pytest.raises(SchemaError):
        _field_model(int)


def test_callable_count_compiles_and_round_trips() -> None:
    """A callable count is a computed expression (§5), not a schema
    error: it used to be rejected at class definition, and now it
    evaluates against the scope like any other expression."""
    model = _make_model(
        "CallableCount",
        {"xs": Annotated[list[UInt8], Array(count=lambda values: 2)]},
    )
    assert model(xs=[1, 2]).encode() == b"\x01\x02"
    assert model.decode(b"\x01\x02").xs == [1, 2]


# --- Codec StorageT check --------------------------------------------


class _BadStorageCodec(Codec[int, str]):
    storage = UInt8

    def encode(self, value: int, scope: EvalScope, /) -> str:
        return str(value)

    def decode(self, value: str, scope: EvalScope, /) -> int:
        return int(value)


def test_codec_storage_type_mismatch_rejected() -> None:
    with pytest.raises(SchemaError):
        _make_model("BadStorage", {"x": Annotated[int, _BadStorageCodec()]})


class _OkStorageCodec(Codec[int, int]):
    storage = UInt8

    def encode(self, value: int, scope: EvalScope, /) -> int:
        return value

    def decode(self, value: int, scope: EvalScope, /) -> int:
        return value


def test_codec_storage_type_match_passes() -> None:
    cls = _make_model("OkStorage", {"x": Annotated[int, _OkStorageCodec()]})
    assert cls.decode(cls(x=7).encode()) == cls(x=7)


# --- FieldSpec is frozen; no new type: ignore comments ---------------


def test_field_spec_is_frozen() -> None:
    specs = specs_of(_field_model(UInt8))
    assert len(specs) == 1
    with pytest.raises(dataclasses.FrozenInstanceError):
        specs[0].name = "other"  # type: ignore[misc]


def test_no_new_type_ignores() -> None:
    src = Path(__file__).resolve().parents[1] / "src"
    count = sum(path.read_text().count("# type: ignore") for path in src.rglob("*.py"))
    assert count == 0


# --- has_greedy_bytes over BinaryType --------------------------------


class _GreedyInner(BinaryModel):
    payload: bytes


class _NestedGreedy(BinaryModel):
    head: UInt8
    inner: _GreedyInner


class _FramedGreedy(BinaryModel):
    head: UInt8
    inner: Annotated[_GreedyInner, Prefixed(UInt8)]


class _GreedyListModel(BinaryModel):
    items: Annotated[list[UInt8], Greedy()]


class _FramedGreedyList(BinaryModel):
    inner: Annotated[_GreedyListModel, Prefixed(UInt8)]


def test_has_greedy_bytes_nested() -> None:
    assert has_greedy_bytes(_NestedGreedy) is True
    assert has_greedy_bytes(_GreedyInner) is True


def test_has_greedy_bytes_framed_ends_at_frame() -> None:
    assert has_greedy_bytes(_FramedGreedy) is False
    assert has_greedy_bytes(_FramedGreedyList) is False


def test_has_greedy_bytes_greedy_list() -> None:
    assert has_greedy_bytes(_GreedyListModel) is True


def test_incremental_parser_nested_greedy_round_trip() -> None:
    instance = _NestedGreedy(head=1, inner=_GreedyInner(payload=b"abc"))
    data = instance.encode()
    parser: IncrementalParser[_NestedGreedy] = IncrementalParser(_NestedGreedy, "big")
    # A greedy record only completes at EOF: feed yields nothing.
    assert parser.feed(data[:2]) == []
    assert parser.feed(data[2:]) == []
    assert parser.close() == instance


# --- Hypothesis round-trips over the matrix --------------------------


@given(st.integers(0, 255))
def test_hypothesis_uint8_field(value: int) -> None:
    cls = _field_model(UInt8)
    assert cls.decode(cls(x=value).encode()) == cls(x=value)


@given(st.integers(0, 2**64 - 1))
def test_hypothesis_uleb128_field(value: int) -> None:
    cls = _field_model(ULEB128)
    assert cls.decode(cls(x=value).encode()) == cls(x=value)


@given(st.binary(min_size=0, max_size=16))
def test_hypothesis_prefixed_bytes_field(value: bytes) -> None:
    cls = _field_model(Annotated[bytes, Prefixed(UInt8)])
    assert cls.decode(cls(x=value).encode()) == cls(x=value)


@given(st.lists(st.integers(0, 255), min_size=0, max_size=8))
def test_hypothesis_list_uint8_field(values: list[int]) -> None:
    cls = _make_model(
        "HypList", {"xs": Annotated[list[UInt8], Array(count_prefix=UInt8)]}
    )
    assert cls.decode(cls(xs=values).encode()) == cls(xs=values)


@given(st.booleans())
def test_hypothesis_bool8_storage(value: bool) -> None:
    cls = _storage_model(Bool8, bool)
    assert cls.decode(cls(x=value).encode()) == cls(x=value)
