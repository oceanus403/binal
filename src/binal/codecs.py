"""Custom codecs: separate a Python representation from its binary storage."""

from __future__ import annotations

from typing import Any, Generic, TypeVar

PyT = TypeVar("PyT")
StorageT = TypeVar("StorageT")


class Codec(Generic[PyT, StorageT]):
    """Base class for custom codecs.

    Subclasses declare ``storage`` (the binary type used on the wire) and
    implement :meth:`encode` (Python -> storage) and :meth:`decode`
    (storage -> Python).

    Example::

        class TimestampCodec(Codec[datetime, int]):
            storage = UInt64

            def encode(self, value: datetime) -> int:
                return int(value.timestamp())

            def decode(self, value: int) -> datetime:
                return datetime.fromtimestamp(value, tz=timezone.utc)
    """

    storage: Any = None

    def encode(self, value: PyT) -> StorageT:
        raise NotImplementedError

    def decode(self, value: StorageT) -> PyT:
        raise NotImplementedError


__all__ = ["Codec", "PyT", "StorageT"]
