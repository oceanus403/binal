"""Structured errors for Binal.

Every error carries the field path, byte/bit offset, expected value and
actual value where they are known, so failures are actionable.
"""

from __future__ import annotations


def _render(path: str, message: str, details: list[tuple[str, str | None]]) -> str:
    """Render an error as lines: path, message, then labeled details.

    A detail is included only when its text is not None, so callers
    format each value (``f"{offset} bytes"``, ``repr(received)``, ...)
    and let this helper own the line assembly.
    """
    lines: list[str] = []
    if path:
        lines.append(path)
    if message:
        lines.append(message)
    for label, text in details:
        if text is not None:
            lines.append(f"{label}: {text}")
    return "\n".join(lines)


class BinalError(Exception):
    """Base class for all Binal errors."""


class SchemaError(BinalError):
    """Raised when a model definition is invalid."""


class ValidationError(BinalError):
    """Raised when a value violates a declared constraint."""

    def __init__(
        self,
        message: str = "",
        *,
        path: str = "",
        offset: int | None = None,
        expected: object = None,
        received: object = None,
    ) -> None:
        self.path = path
        self.offset = offset
        self.expected = expected
        self.received = received
        # Whether the message was auto-generated from the fields (as
        # opposed to supplied by the caller): ``__str__`` renders an
        # auto-generated message from the current field values, so an
        # offset attached later (e.g. by ``decode_partial``) shows up.
        self._auto_message = not message
        if message:
            super().__init__(message)
        else:
            parts: list[str] = []
            if path:
                parts.append(path)
            if expected is not None:
                parts.append(f"Expected: {expected}")
            if received is not None:
                parts.append(f"Received: {received!r}")
            super().__init__("\n".join(parts) if parts else "Validation failed")

    def __str__(self) -> str:
        # Preserve a custom message if one was supplied.
        base = super().__str__()
        if self._auto_message:
            details: list[tuple[str, str | None]] = [
                (
                    "Offset",
                    f"{self.offset} bytes" if self.offset is not None else None,
                ),
                (
                    "Expected",
                    str(self.expected) if self.expected is not None else None,
                ),
                (
                    "Received",
                    repr(self.received) if self.received is not None else None,
                ),
            ]
            if not self.path and all(text is None for _, text in details):
                return "Validation failed"
            return _render(self.path, "", details)
        if base and base != self.path and ("Expected:" in base or "Received:" in base):
            # If the message already contains Expected/Received lines,
            # keep it as-is.
            return base
        return _render(
            self.path,
            "" if base == self.path else base,
            [
                (
                    "Offset",
                    f"{self.offset} bytes" if self.offset is not None else None,
                ),
                (
                    "Expected",
                    str(self.expected) if self.expected is not None else None,
                ),
                (
                    "Received",
                    repr(self.received) if self.received is not None else None,
                ),
            ],
        )


class EncodeError(BinalError):
    """Raised when a value cannot be encoded."""

    def __init__(
        self,
        message: str = "",
        *,
        path: str = "",
        offset: int | None = None,
        expected: object = None,
        received: object = None,
    ) -> None:
        self.path = path
        self.offset = offset
        self.expected = expected
        self.received = received
        super().__init__(message or "Encoding failed")

    def __str__(self) -> str:
        return _render(
            self.path,
            super().__str__(),
            [
                (
                    "Offset",
                    f"{self.offset} bytes" if self.offset is not None else None,
                ),
                (
                    "Expected",
                    str(self.expected) if self.expected is not None else None,
                ),
                (
                    "Received",
                    repr(self.received) if self.received is not None else None,
                ),
            ],
        )


class DecodeError(BinalError):
    """Raised when binary data cannot be decoded.

    ``is_incomplete`` marks an error that means "the input ended
    mid-field" -- more data may complete the record. Every other
    ``DecodeError`` is malformed input, however it reads. Streaming
    code branches on this attribute, never on ``reason`` text:
    an incomplete error is buffered and retried with more data,
    a malformed error is raised immediately. ``claimed`` is the
    number of bytes the failing read needed, when it is known
    (e.g. a length-prefixed payload's claimed length), so a
    streaming reader can fail fast when the claim alone exceeds
    ``Limits.max_field_length`` instead of waiting for EOF.
    ``reason`` stays a human-readable string with the same text as
    before; user code that checks it keeps working.
    """

    def __init__(
        self,
        message: str = "",
        *,
        path: str = "",
        offset: int | None = None,
        expected: object = None,
        available: int | None = None,
        received: object = None,
        reason: str = "",
        is_incomplete: bool = False,
        claimed: int | None = None,
    ) -> None:
        self.path = path
        self.offset = offset
        self.expected = expected
        self.available = available
        self.received = received
        self.reason = reason
        self.is_incomplete = is_incomplete
        self.claimed = claimed
        super().__init__(message or reason or "Decoding failed")

    def __str__(self) -> str:
        # ``available`` is always a byte count; a received *value* (a
        # checksum, a length, an offending byte) goes in ``received``.
        return _render(
            self.path,
            super().__str__(),
            [
                (
                    "Offset",
                    f"{self.offset} bytes" if self.offset is not None else None,
                ),
                (
                    "Expected",
                    str(self.expected) if self.expected is not None else None,
                ),
                (
                    "Available",
                    f"{self.available} bytes" if self.available is not None else None,
                ),
                (
                    "Received",
                    repr(self.received) if self.received is not None else None,
                ),
                ("Reason", self.reason if self.reason else None),
            ],
        )


__all__ = [
    "BinalError",
    "DecodeError",
    "EncodeError",
    "SchemaError",
    "ValidationError",
]
