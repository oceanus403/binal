"""Invalid consumer code: derived field passed to the constructor.

``length`` is derived (``LengthOf``) and takes no constructor
argument; passing it must be rejected. Uses only the public API
(``binal``) plus ``dataclasses.field``. Checked by Pyright; this file
must produce an error.
"""

from dataclasses import field
from typing import Annotated

from binal import BinaryModel, LengthOf, Prefixed, UInt8, UInt16


class Framed(BinaryModel):
    version: UInt8
    length: Annotated[UInt16, LengthOf("payload")] = field(init=False)
    payload: Annotated[bytes, Prefixed(UInt16)]


Framed(version=1, length=5, payload=b"Hello")
