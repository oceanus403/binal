"""Invalid consumer code: wrong type for a context field.

``flags`` is a ``RecordFlags``; a ``str`` must be rejected. Uses only
the public API (``binal``). Checked by Pyright; this file must
produce an error.
"""

from enum import IntFlag
from typing import Annotated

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


Record(flags="invalid", kind=1, payload=None)
