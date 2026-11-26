"""Custom codecs: separate a Python representation from its binary storage."""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from typing import Any

__all__ = ["Codec", "decode_with_context", "encode_with_context"]


class Codec[PyT, StorageT]:
    """Base class for custom codecs.

    Subclasses declare ``storage`` (the binary type used on the wire) and
    implement :meth:`encode` (Python -> storage) and :meth:`decode`
    (storage -> Python).

    A codec may see the external context: declare an optional
    ``context`` parameter -- ``def encode(self, value, context=None)``
    / ``def decode(self, value, context=None)`` -- and the
    encoder/decoder pass the context mapping supplied to the entry
    point (or ``None`` when no context was supplied). A codec that
    does not declare the parameter keeps working: the dispatcher
    calls it without context.

    Example::

        class TimestampCodec(Codec[datetime, int]):
            storage = UInt64

            def encode(self, value: datetime) -> int:
                return int(value.timestamp())

            def decode(self, value: int) -> datetime:
                return datetime.fromtimestamp(value, tz=timezone.utc)
    """

    storage: Any = None

    def encode(self, value: PyT, context: Mapping[str, Any] | None = None) -> StorageT:
        raise NotImplementedError

    def decode(self, value: StorageT, context: Mapping[str, Any] | None = None) -> PyT:
        raise NotImplementedError


# -- Context dispatch ---------------------------------------------------------
# A codec written before context existed declares encode(value) /
# decode(value); calling it with ``context=...`` would raise
# TypeError. The dispatcher therefore checks, once per codec class
# and method, whether the method accepts a ``context`` parameter (or
# ``**kwargs``) and calls it accordingly. The check is by signature,
# not by try/except, so a TypeError raised *inside* a codec is never
# mistaken for a missing parameter.

_accepts_context_cache: dict[tuple[type[Any], str], bool] = {}


def _accepts_context(
    codec_obj: Codec[Any, Any] | type[Codec[Any, Any]], method: str
) -> bool:
    key: tuple[type[Any], str] = (type(codec_obj), method)
    cached = _accepts_context_cache.get(key)
    if cached is not None:
        return cached
    try:
        params = inspect.signature(getattr(codec_obj, method)).parameters
    except (TypeError, ValueError):
        result = False
    else:
        result = "context" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
    _accepts_context_cache[key] = result
    return result


def encode_with_context(
    codec_obj: Any, value: Any, context: Mapping[str, Any] | None
) -> Any:
    """Encode with a codec, passing context only if it declares it."""
    if _accepts_context(codec_obj, "encode"):
        return codec_obj.encode(value, context=context)
    return codec_obj.encode(value)


def decode_with_context(
    codec_obj: Any, value: Any, context: Mapping[str, Any] | None
) -> Any:
    """Decode with a codec, passing context only if it declares it."""
    if _accepts_context(codec_obj, "decode"):
        return codec_obj.decode(value, context=context)
    return codec_obj.decode(value)
