"""Acceptance: recursive structure (audit SS11f).

A tree of nodes referencing itself: each node carries a value, a
child count, and that many child nodes. The count is a plain field
reference (``Array(count="child_count")``); the recursion itself is
a forward reference resolved at first use.

Evaluation: 1 model, ~5 lines of declaration. The manual equivalent
is a recursive descent parser with an explicit stack or recursion
(~20 lines) plus the matching writer -- and the manual version must
decide its own depth policy, while the model inherits the library's
``Limits.max_nesting_depth``. Wire bytes are pinned by a
hand-computed vector. A child count claiming more children than the
input holds fails; input nested past the depth limit fails instead
of exhausting the stack; a wide tree (many children) round-trips.
No manual binary operations survive in the tree path.
"""

from __future__ import annotations

from typing import Annotated

import pytest

from binal import Array, BinaryModel, UInt8
from binal.errors import BinalError


class TreeNode(BinaryModel):
    value: UInt8
    child_count: UInt8
    children: Annotated[list[TreeNode], Array(count="child_count")]


def _sample() -> TreeNode:
    return TreeNode(
        value=1,
        child_count=2,
        children=[
            TreeNode(value=2, child_count=0, children=[]),
            TreeNode(
                value=3,
                child_count=1,
                children=[TreeNode(value=4, child_count=0, children=[])],
            ),
        ],
    )


def test_known_vector() -> None:
    # value, count, then children depth-first:
    # 01 02 | 02 00 | 03 01 | 04 00
    assert _sample().encode() == bytes.fromhex("0102020003010400")
    assert TreeNode.decode(bytes.fromhex("0102020003010400")) == _sample()


def test_wide_and_deep_trees() -> None:
    wide = TreeNode(
        value=0,
        child_count=10,
        children=[TreeNode(value=i, child_count=0, children=[]) for i in range(10)],
    )
    assert TreeNode.decode(wide.encode()) == wide
    node: TreeNode = TreeNode(value=0, child_count=0, children=[])
    for depth in range(1, 20):
        node = TreeNode(value=depth, child_count=1, children=[node])
    assert TreeNode.decode(node.encode()) == node


def test_malformed() -> None:
    # Child count claims children the input does not hold.
    with pytest.raises(BinalError):
        TreeNode.decode(bytes.fromhex("01020200"))
    # Truncated mid-child.
    with pytest.raises(BinalError):
        TreeNode.decode(_sample().encode()[:-1])
    # Trailing byte after a complete tree.
    with pytest.raises(BinalError):
        TreeNode.decode(_sample().encode() + b"\x00")


def test_depth_limit_rejects_stack_exhaustion() -> None:
    """600 nested nodes exceed the default nesting depth (512)."""
    data = bytearray()
    for _ in range(600):
        data += bytes([1, 1])  # value=1, one child
    data += bytes([0, 0])  # leaf
    with pytest.raises(BinalError):
        TreeNode.decode(bytes(data))
