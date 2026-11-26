"""Invalid consumer code: a required context field is missing.

``Record()`` supplies neither ``flags`` nor the other required
fields; it must be rejected. Uses only the public API (``binal``).
Checked by Pyright; this file must produce an error.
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


Record()
