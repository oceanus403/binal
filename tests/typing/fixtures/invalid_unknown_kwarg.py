"""Invalid consumer code: unknown keyword argument.

``unknown`` is not a field of ``Packet``; it must be rejected. Uses
only the public API (``binal``). Checked by Pyright; this file must
produce an error.
"""

from typing import Annotated

from binal import BinaryModel, Prefixed, UInt8, UInt16


class Packet(BinaryModel):
    version: UInt8
    payload: Annotated[bytes, Prefixed(UInt16)]


Packet(version=1, payload=b"Hello", unknown=True)
