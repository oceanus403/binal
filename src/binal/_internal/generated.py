"""Codecs behind the types that compile to a generated model.

A ``tuple[...]`` field and a byte-bounded list each compile to a model
generated from their item types; these codecs convert between the
Python value and an instance of that model.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from ..codecs import Codec
from ..errors import ValidationError
from .expr import EvalScope

if TYPE_CHECKING:
    from ..model import BinaryModel


class TupleCodec(Codec[tuple[Any, ...], Any]):
    """A fixed-shape tuple, stored as a generated model of its items."""

    def __init__(self, model: type[BinaryModel], size: int) -> None:
        self.storage = model
        self.names = tuple(f"item{i}" for i in range(size))

    def encode(self, value: object, scope: EvalScope, /) -> Any:
        items = cast(tuple[object, ...], value) if isinstance(value, tuple) else None
        if items is None or len(items) != len(self.names):
            raise ValueError(f"expected a tuple of {len(self.names)} items")
        try:
            return self.storage(*items)
        except ValidationError as exc:
            # Report the item index, not the generated model's name.
            item = exc.path.rpartition(".")[2].removeprefix("item")
            detail = "; ".join(str(exc).splitlines()[1:])
            raise ValueError(f"item [{item}]: {detail}") from None

    def decode(self, value: Any, scope: EvalScope, /) -> tuple[Any, ...]:
        return tuple(getattr(value, name) for name in self.names)

    def __repr__(self) -> str:
        return f"TupleCodec({len(self.names)} items)"


class BoundedListCodec(Codec[list[Any], Any]):
    """A list whose byte length is framed; elements fill the frame."""

    def __init__(self, model: type[BinaryModel]) -> None:
        self.storage = model

    def encode(self, value: list[Any], scope: EvalScope, /) -> Any:
        return self.storage(value)

    def decode(self, value: Any, scope: EvalScope, /) -> list[Any]:
        items: list[Any] = value.items
        return items

    def __repr__(self) -> str:
        return "BoundedListCodec()"


__all__ = ["BoundedListCodec", "TupleCodec"]
