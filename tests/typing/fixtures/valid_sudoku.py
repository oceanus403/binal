"""Valid consumer code: the Sudoku acceptance fixture's models.

The same shapes as ``tests/test_acceptance_sudoku.py`` -- a
``BitModel`` with storage, a computed clue count from the mask
popcount, and a context field -- written using only the public API
(``binal``). Checked by Pyright.
"""

import enum
from typing import Annotated, reveal_type

from binal import (
    Array,
    BinaryModel,
    BitModel,
    Bits,
    Context,
    Range,
    Sized,
    UInt8,
    UInt16,
    UInt64,
    When,
)


class RecordFlags(enum.IntFlag):
    HAS_SOLUTION = 1
    HAS_TRACE = 2


class TraceOp(enum.IntEnum):
    SET = 0
    ELIMINATE = 1
    GUESS = 2
    BACKTRACK = 3


class TraceStep(BitModel, storage=UInt16, byte_order="little"):
    op: Annotated[TraceOp, Bits(2)]
    cell: Annotated[int, Bits(7)]
    digit: Annotated[int, Bits(4)]
    tech: Annotated[int, Bits(3)]


class IndexEntry(BitModel, storage=UInt64, byte_order="little"):
    offset: Annotated[int, Bits(48)]
    flags: Annotated[RecordFlags, Bits(16)]


class Puzzle(BinaryModel, byte_order="little"):
    flags: Annotated[RecordFlags, Context()]
    length: UInt16
    mask: Annotated[list[Annotated[bool, Bits(1)]], Array(count=81)]
    clues: Annotated[
        list[Annotated[UInt8, Range(1, 9)]],
        Array(count=lambda values: sum(values["mask"])),
    ]
    solution: Annotated[
        bytes | None,
        When(lambda values: values["flags"] & RecordFlags.HAS_SOLUTION),
        Sized(81),
    ]
    trace: Annotated[
        list[TraceStep] | None,
        When(lambda values: values["flags"] & RecordFlags.HAS_TRACE),
        Array(count_prefix=UInt16),
    ]
    # The payload size as an inline lambda, so Pyright infers the
    # scope type from Sized. A named function would need its
    # parameter annotated, and the scope type (EvalScope) is not
    # exported from binal -- a gap the phase report flags for a
    # follow-up (see tests/test_acceptance_sudoku.py, which uses the
    # named-function form at runtime).
    payload: Annotated[
        bytes,
        Sized(
            lambda scope: (
                scope["length"]
                - 2
                - 11
                - sum(scope["mask"])
                - (81 if scope["flags"] & RecordFlags.HAS_SOLUTION else 0)
                - (2 + 2 * len(scope["trace"]) if scope["trace"] else 0)
            )
        ),
    ]


step = TraceStep(op=TraceOp.SET, cell=0, digit=5, tech=0)
reveal_type(step)
reveal_type(step.op)

mask = [i % 3 == 0 for i in range(81)]
puzzle = Puzzle(
    flags=RecordFlags.HAS_SOLUTION | RecordFlags.HAS_TRACE,
    length=131,
    mask=mask,
    clues=[5] * sum(mask),
    solution=bytes(range(81)),
    trace=[TraceStep(op=TraceOp.GUESS, cell=80, digit=9, tech=7)],
    payload=b"note\x00\x00",
)
reveal_type(puzzle)
reveal_type(puzzle.flags)
reveal_type(puzzle.mask)
reveal_type(puzzle.clues)

decoded = Puzzle.decode(
    puzzle.encode(), context={"flags": RecordFlags.HAS_SOLUTION | RecordFlags.HAS_TRACE}
)
reveal_type(decoded)

entry = IndexEntry(offset=100, flags=RecordFlags.HAS_SOLUTION)
reveal_type(entry)
reveal_type(entry.flags)
