"""P3: advanced conditions, recursive unions, cross-field validation."""

from typing import Annotated

import pytest

from binal import (
    Array,
    BinaryModel,
    DecodeError,
    Format,
    Limits,
    TaggedUnion,
    UInt8,
    UInt16,
    ValidationError,
    When,
)


class Pred(BinaryModel):
    a: UInt8
    b: UInt8
    x: Annotated[UInt16 | None, When(lambda v: v["a"] == 1 and v["b"] == 2)] = None


def test_when_predicate_compound():
    m = Pred(a=1, b=2, x=0x1234)
    enc = m.encode()
    assert enc == bytes.fromhex("01021234")
    assert Pred.decode(enc) == m
    assert Pred(a=1, b=3).encode() == bytes.fromhex("0103")
    assert Pred.decode(bytes.fromhex("0103")).x is None


def test_when_predicate_custom():
    class M(BinaryModel):
        a: UInt8
        y: Annotated[UInt16 | None, When(lambda v: v["a"] > 10)] = None

    assert M(a=11, y=7).encode() == bytes.fromhex("0b0007")
    assert M(a=5).encode() == bytes.fromhex("05")
    assert M.decode(bytes.fromhex("0b0007")) == M(a=11, y=7)


class Rng(BinaryModel):
    lo: UInt8
    hi: UInt8

    def __binal_validate__(self) -> None:
        if self.lo > self.hi:
            raise ValidationError("lo must be <= hi", path="Rng")


def test_model_level_validation_on_init():
    with pytest.raises(ValidationError):
        Rng(lo=5, hi=3)
    assert Rng(lo=1, hi=9) == Rng(lo=1, hi=9)


def test_model_level_validation_on_decode():
    with pytest.raises(ValidationError):
        Rng.decode(bytes([5, 3]))
    assert Rng.decode(bytes([1, 9])) == Rng(lo=1, hi=9)


class Leaf(BinaryModel):
    value: UInt8


class Branch(BinaryModel):
    left: "Node"
    right: "Node"


class Node(BinaryModel):
    kind: UInt8
    payload: Annotated[
        Leaf | Branch, TaggedUnion(discriminator="kind", variants={1: Leaf, 2: Branch})
    ]


def test_recursive_union_round_trips():
    n = Node(
        kind=2,
        payload=Branch(
            left=Node(kind=1, payload=Leaf(value=5)),
            right=Node(kind=1, payload=Leaf(value=6)),
        ),
    )
    enc = n.encode()
    assert enc == bytes.fromhex("0201050106")
    assert Node.decode(enc) == n


def test_recursive_union_string_variants():
    # String variants resolve against the module namespace, so the
    # recursive classes must live at module level (SLeaf/SBranch/SNode).
    n = SNode(
        kind=2,
        payload=SBranch(
            left=SNode(kind=1, payload=SLeaf(value=7)),
            right=SNode(kind=1, payload=SLeaf(value=8)),
        ),
    )
    assert SNode.decode(n.encode()) == n


class SLeaf(BinaryModel):
    value: UInt8


class SBranch(BinaryModel):
    left: "SNode"
    right: "SNode"


class SNode(BinaryModel):
    kind: UInt8
    payload: Annotated[
        SLeaf | SBranch,
        TaggedUnion(discriminator="kind", variants={1: SLeaf, 2: SBranch}),
    ]


def test_recursive_union_depth_limit():
    # A deeply nested tree exceeds the nesting depth limit on encode.
    from binal.errors import EncodeError

    def nest(depth: int) -> Node:
        if depth == 0:
            return Node(kind=1, payload=Leaf(value=0))
        return Node(kind=2, payload=Branch(left=nest(depth - 1), right=nest(0)))

    deep = nest(600)
    with pytest.raises(EncodeError):
        deep.encode()
    shallow = nest(5)
    assert Node.decode(shallow.encode()) == shallow


def test_values_nested_thousands_deep_round_trip():
    fmt = Format("""
    struct Node { kind: u8, payload: match kind { 1 => Leaf, 2 => Branch } }
    struct Leaf { value: u8 }
    struct Branch { left: Node, right: Node }
    """)
    leaf = {"kind": 1, "payload": {"value": 0}}
    value = leaf
    for _ in range(5000):
        value = {"kind": 2, "payload": {"left": value, "right": leaf}}
    limits = Limits(max_nesting_depth=20_000)
    data = fmt.encode("Node", value, limits=limits)
    assert data == b"\x02" * 5000 + b"\x01\x00" * 5001
    decoded = fmt.decode("Node", data, limits=limits)
    again = fmt.encode("Node", decoded, limits=limits)
    assert again == data


def test_equality_of_deeply_nested_values():
    fmt = Format("""
    struct Pair { a: Node, b: Node, same: u8 = a == b ? 1 : 0 }
    struct Node { more: u8, next: Node if more == 1 }
    """)
    node = b"\x01" * 50_000 + b"\x00"
    limits = Limits(max_nesting_depth=60_000)
    pair = fmt.decode("Pair", node + node + b"\x01", limits=limits)
    assert pair["same"] == 1


LINKED = Format("struct Node { next: ref(u32le, null 0) Node }")


def _linked_list(length: int) -> bytes:
    nexts = [*range(4, 4 * length, 4), 0]
    return b"".join(n.to_bytes(4, "little") for n in nexts)


def test_expanding_references_counts_as_nesting():
    LINKED.decode("Node", _linked_list(513))
    for length in (514, 100_000):
        with pytest.raises(DecodeError) as info:
            LINKED.decode("Node", _linked_list(length))
        assert info.value.reason == "Limit exceeded"


def test_shared_objects_do_not_evade_the_nesting_limit():
    # Each entry is expanded before the next, which points to it.
    fmt = Format("""
    struct Root { entries: [ref(u16le) Node; 3] }
    struct Node { next: ref(u16le, null 0) Node }
    """)
    data = b"".join(n.to_bytes(2, "little") for n in (6, 8, 10, 0, 6, 8))
    assert fmt.decode("Root", data, limits=Limits(max_nesting_depth=3))
    with pytest.raises(DecodeError):
        fmt.decode("Root", data, limits=Limits(max_nesting_depth=2))


def test_long_chains_of_references_expand_under_a_raised_limit():
    limits = Limits(max_nesting_depth=10_000)
    value = LINKED.decode("Node", _linked_list(5000), limits=limits)
    for _ in range(4999):
        value = value["next"]
    assert value == {"next": None}


# A recursive list: the element type is a nested forward reference
# (list["Tree"]), resolved when the class is first used -- Tree is
# not bound yet at class definition, so compilation defers.
class Tree(BinaryModel):
    value: UInt8
    children: Annotated[list["Tree"], Array(count_prefix=UInt8)]


def test_recursive_list_of_models() -> None:
    tree = Tree(
        value=1, children=[Tree(value=2, children=[]), Tree(value=3, children=[])]
    )
    encoded = tree.encode()
    assert encoded == b"\x01\x02\x02\x00\x03\x00"
    assert Tree.decode(encoded) == tree
