"""Invalid consumer code: required fields missing.

``Packet()`` supplies neither ``version`` nor ``payload``; it must be
rejected. Uses only the public API (``binal``). Checked by Pyright;
this file must produce an error.
"""

from typing import Annotated

from binal import BinaryModel, Prefixed, UInt8, UInt16


class Packet(BinaryModel):
    version: UInt8
    payload: Annotated[bytes, Prefixed(UInt16)]


Packet()
