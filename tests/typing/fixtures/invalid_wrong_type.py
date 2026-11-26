"""Invalid consumer code: wrong type for a field.

``version`` is a ``UInt8`` (an ``int``); a ``str`` must be rejected.
Uses only the public API (``binal``). Checked by Pyright; this file
must produce an error.
"""

from typing import Annotated

from binal import BinaryModel, Prefixed, UInt8, UInt16


class Packet(BinaryModel):
    version: UInt8
    payload: Annotated[bytes, Prefixed(UInt16)]


Packet(version="invalid", payload=b"Hello")
