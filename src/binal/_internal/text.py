"""Text helpers shared by the encoder and decoder."""

from __future__ import annotations

import codecs

from ..errors import DecodeError


def unpad_str(raw: bytes, encoding: str, pad: bytes, path: str) -> str:
    """The text of a stripped ``Padded`` string field."""
    if pad != b"\x00":
        # A non-NUL pad strips trailing pad characters (the compiler
        # guarantees the pad decodes to exactly one character).
        return decode_str(raw, encoding, path).rstrip(pad.decode(encoding))
    if codecs.lookup(encoding).name.startswith(("utf-16", "utf-32")):
        # Multi-byte encodings contain NUL bytes inside ordinary
        # characters; strip trailing NUL characters instead.
        return decode_str(raw, encoding, path).rstrip("\x00")
    head, sep, tail = raw.partition(b"\x00")
    if sep and any(tail):
        raise DecodeError(
            "Non-zero bytes after NUL in fixed string",
            path=path,
            expected="zero padding after the terminating NUL",
            received=raw,
            reason="Non-zero bytes after NUL in fixed string",
        )
    return decode_str(head, encoding, path)


def decode_str(raw: bytes, encoding: str, path: str) -> str:
    try:
        return raw.decode(encoding)
    except (UnicodeDecodeError, LookupError) as exc:
        raise DecodeError(
            f"Cannot decode string with {encoding}: {exc}",
            path=path,
            received=raw,
            reason="Invalid string encoding",
        ) from exc
