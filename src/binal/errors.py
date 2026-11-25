"""Structured errors for Binal.

Every error carries the field path, byte/bit offset, expected value and
actual value where they are known, so failures are actionable.
"""

from __future__ import annotations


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
        expected: object = None,
        received: object = None,
    ) -> None:
        self.path = path
        self.expected = expected
        self.received = received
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
        lines: list[str] = []
        if self.path:
            lines.append(self.path)
        # Preserve a custom message if one was supplied.
        base = super().__str__()
        if base and base != self.path:
            # If the message already contains Expected/Received lines,
            # keep it as-is.
            if "Expected:" in base or "Received:" in base:
                return base
            lines.append(base)
        if self.expected is not None:
            lines.append(f"Expected: {self.expected}")
        if self.received is not None:
            lines.append(f"Received: {self.received!r}")
        return "\n".join(lines) if lines else super().__str__()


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
        lines: list[str] = []
        if self.path:
            lines.append(self.path)
        base = super().__str__()
        if base:
            lines.append(base)
        if self.offset is not None:
            lines.append(f"Offset: {self.offset} bytes")
        if self.expected is not None:
            lines.append(f"Expected: {self.expected}")
        if self.received is not None:
            lines.append(f"Received: {self.received!r}")
        return "\n".join(lines)


class DecodeError(BinalError):
    """Raised when binary data cannot be decoded."""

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
    ) -> None:
        self.path = path
        self.offset = offset
        self.expected = expected
        self.available = available
        self.received = received
        self.reason = reason
        super().__init__(message or reason or "Decoding failed")

    def __str__(self) -> str:
        lines: list[str] = []
        if self.path:
            lines.append(self.path)
        base = super().__str__()
        if base:
            lines.append(base)
        if self.offset is not None:
            lines.append(f"Offset: {self.offset} bytes")
        if self.expected is not None:
            lines.append(f"Expected: {self.expected}")
        # ``available`` is always a byte count; a received *value* (a
        # checksum, a length, an offending byte) goes in ``received``.
        if self.available is not None:
            lines.append(f"Available: {self.available} bytes")
        if self.received is not None:
            lines.append(f"Received: {self.received!r}")
        if self.reason:
            lines.append(f"Reason: {self.reason}")
        return "\n".join(lines)


__all__ = [
    "BinalError",
    "DecodeError",
    "EncodeError",
    "SchemaError",
    "ValidationError",
]
