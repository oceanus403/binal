"""Valid consumer code: When-guarded fields are optional.

A ``When``-guarded (or ``Optional``) field defaults to ``None`` at
runtime; giving it an explicit ``= None`` default makes the
synthesized constructor treat it as optional too. Uses only the
public API (``binal``). Checked by Pyright.
"""

from typing import Annotated, reveal_type

from binal import BinaryModel, Bool8, UInt32, When


class Conditional(BinaryModel):
    flag: Bool8
    timestamp: Annotated[UInt32 | None, When("flag", equals=True)] = None


absent = Conditional(flag=False)
reveal_type(absent)
reveal_type(absent.timestamp)
absent_typed: Conditional = Conditional.decode(absent.encode())

present = Conditional(flag=True, timestamp=42)
reveal_type(present)
present_typed: Conditional = Conditional.decode(present.encode())
