"""Unit tests for the unified binary-type representation (btype)."""

import enum
from dataclasses import FrozenInstanceError

import pytest

from binal import BinaryModel, UInt8, UInt16
from binal._internal.btype import (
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
    PrefixedFrame,
    StrType,
    TerminatedFrame,
    UnionType,
    VarIntType,
    fixed_bits,
    is_unbounded_greedy,
    kind_name,
    referenced_fields,
    unwrap,
)
from binal.fields import TaggedUnion
from binal.types import Integer


def nested_specs(cls):
    return [spec.btype for spec in cls._binal_specs()]


class Color(enum.IntEnum):
    RED = 1


class _Inner(BinaryModel):
    x: UInt16


class _IntCodec:
    """A minimal stand-in codec for CodecType tests."""

    storage = UInt8

    def encode(self, value):
        return value

    def decode(self, value):
        return value


def test_kind_name():
    assert kind_name(IntType(8, False)) == "int"
    assert kind_name(FloatType("binary32")) == "float"
    assert kind_name(BoolType()) == "bool"
    assert kind_name(VarIntType("uleb128", False)) == "varint"
    assert kind_name(BitType(4)) == "bit"
    assert kind_name(BytesType()) == "bytes"
    assert kind_name(StrType(FixedFrame(2))) == "str"
    assert kind_name(ListType(IntType(8, False), CountFixed(2))) == "list"
    assert kind_name(ModelType(_Inner)) == "model"
    assert kind_name(EnumType(Color, IntType(8, False))) == "enum"
    assert kind_name(CodecType(_IntCodec(), IntType(8, False))) == "codec"
    assert kind_name(UnionType((_Inner,), TaggedUnion("k", {1: _Inner}))) == "union"


def test_fixed_bits():
    assert fixed_bits(IntType(24, False)) == 24
    assert fixed_bits(FloatType("binary64")) == 64
    assert fixed_bits(BoolType()) == 8
    assert fixed_bits(VarIntType("uleb128", False)) is None
    assert fixed_bits(BitType(5)) == 5
    assert fixed_bits(BytesType(FixedFrame(4))) == 32
    assert fixed_bits(BytesType(PrefixedFrame(Integer(8)))) is None
    assert fixed_bits(BytesType(FixedFrame("n", exact=True))) is None
    assert fixed_bits(BytesType()) is None
    assert fixed_bits(StrType(FixedFrame(3))) == 24
    assert (
        fixed_bits(StrType(TerminatedFrame(b"StrType(NullTerminatedFrame())"))) is None
    )
    assert fixed_bits(ListType(IntType(8, False), CountFixed(3))) == 24
    assert fixed_bits(ListType(IntType(8, False), CountPrefix(Integer(8)))) is (None)
    assert fixed_bits(ListType(BitType(12), CountFixed(2))) == 24
    assert fixed_bits(EnumType(Color, IntType(16, False))) == 16
    assert fixed_bits(UnionType((_Inner,), TaggedUnion("k", {1: _Inner}))) is None
    assert fixed_bits(ConstrainedType(IntType(8, False), ())) == 8
    assert fixed_bits(CodecType(_IntCodec(), IntType(8, False))) == 8


def test_fixed_bits_model_frames():
    assert fixed_bits(ModelType(_Inner)) == 16
    assert fixed_bits(ModelType(_Inner, FixedFrame(4))) == 32
    assert fixed_bits(ModelType(_Inner, PrefixedFrame(Integer(16)))) == 32
    assert fixed_bits(ModelType(_Inner, PrefixedFrame(Integer(8)))) == 24
    assert fixed_bits(ModelType(_Inner, FixedFrame("n", exact=True))) is None


def test_unwrap_and_frozen():
    inner = IntType(8, False)
    wrapped = ConstrainedType(inner, ())
    assert unwrap(wrapped) is inner
    assert unwrap(inner) is inner
    with pytest.raises(FrozenInstanceError):
        inner.bits = 16  # frozen dataclass
    with pytest.raises(FrozenInstanceError):
        wrapped.constraints = ()


def test_referenced_fields():
    assert referenced_fields(BytesType(FixedFrame("n", exact=True))) == frozenset({"n"})
    assert referenced_fields(StrType(FixedFrame("m", exact=True))) == frozenset({"m"})
    assert referenced_fields(
        ModelType(_Inner, FixedFrame("s", exact=True))
    ) == frozenset({"s"})
    assert referenced_fields(
        ListType(BytesType(FixedFrame("n", exact=True)), CountRef("c"))
    ) == frozenset({"n", "c"})
    assert referenced_fields(ListType(IntType(8, False), CountFixed(2))) == frozenset()
    assert referenced_fields(
        CodecType(_IntCodec(), BytesType(FixedFrame("n", exact=True)))
    ) == frozenset({"n"})
    assert referenced_fields(
        UnionType((_Inner,), TaggedUnion("kind", {1: _Inner}))
    ) == frozenset({"kind"})
    assert referenced_fields(IntType(8, False)) == frozenset()
    assert (
        referenced_fields(ListType(IntType(8, False), CountTerminated(0)))
        == frozenset()
    )


def test_is_unbounded_greedy():
    assert is_unbounded_greedy(BytesType(), nested_specs)
    assert not is_unbounded_greedy(BytesType(FixedFrame(2)), nested_specs)
    assert not is_unbounded_greedy(BytesType(PrefixedFrame(Integer(8))), nested_specs)
    assert is_unbounded_greedy(ListType(IntType(8, False), CountGreedy()), nested_specs)
    assert not is_unbounded_greedy(
        ListType(IntType(8, False), CountFixed(2)), nested_specs
    )
    assert not is_unbounded_greedy(IntType(8, False), nested_specs)


def test_is_unbounded_greedy_nested_and_framed():
    # Nested models are supplied as stubs here: the predicate only
    # needs the field types, and the compiled-model integration is
    # covered by the has_greedy_bytes tests in test_unified_types.py.
    class InnerGreedy:
        pass

    class Outer:
        pass

    class Framed:
        pass

    def specs(cls):
        return {
            Outer: [ModelType(InnerGreedy)],
            InnerGreedy: [BytesType()],
            Framed: [ModelType(InnerGreedy, PrefixedFrame(Integer(16)))],
        }[cls]

    # Nested greedy bytes are visible through an unframed model...
    assert is_unbounded_greedy(ModelType(Outer), specs)
    # ...but a greedy field inside a Prefixed frame ends at the frame.
    assert not is_unbounded_greedy(ModelType(Framed), specs)


def test_is_unbounded_greedy_recursive_model():
    # A recursive model must terminate (the recursion is visited once).
    class Node:
        pass

    def specs(cls):
        return [IntType(8, False), ModelType(Node)]

    assert not is_unbounded_greedy(ModelType(Node), specs)
