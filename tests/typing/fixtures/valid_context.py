"""Valid consumer code: context fields are constructor arguments.

A ``Context()`` field takes a constructor argument, occupies zero
bytes on the wire, and is supplied to ``decode``/``encode`` as a
keyword argument or a ``context={...}`` mapping. A context field
with a default is optional. Uses only the public API (``binal``).
Checked by Pyright.
"""

from enum import IntFlag
from typing import Annotated, reveal_type

from binal import BinaryModel, Context, Sized, UInt8, When


class RecordFlags(IntFlag):
    HAS_PAYLOAD = 1


class Record(BinaryModel):
    flags: Annotated[RecordFlags, Context()]
    kind: UInt8
    payload: Annotated[
        bytes | None,
        When(lambda values: values["flags"] & RecordFlags.HAS_PAYLOAD),
        Sized(4),
    ]
    mode: Annotated[int, Context()] = 0


record = Record(flags=RecordFlags.HAS_PAYLOAD, kind=1, payload=b"data")
reveal_type(record)
reveal_type(record.flags)
reveal_type(record.mode)

decoded = Record.decode(b"\x01data", flags=RecordFlags.HAS_PAYLOAD)
reveal_type(decoded)
decoded_mapped = Record.decode(b"\x01data", context={"flags": RecordFlags.HAS_PAYLOAD})
reveal_type(decoded_mapped)

encoded = record.encode(flags=RecordFlags.HAS_PAYLOAD)
reveal_type(encoded)
