"""One choke point for resource-limit enforcement.

Every entry point that accepts untrusted input calls these helpers
instead of inlining its own limit check, so a limit means the same
thing everywhere it applies:

- :func:`check_input_size` -- a record's size against
  ``Limits.max_model_size``. For streams this is per record (the
  bytes one record consumed), not per whole input; for ``encode``
  the same bound applies to the output, via
  :func:`check_output_size`.
- :func:`check_field_length` -- a claimed field length against
  ``Limits.max_field_length``.
- :func:`check_collection_size` -- a claimed element count against
  ``Limits.max_collection_size``.
- :func:`check_buffered_input` -- buffered bytes against
  ``Limits.max_buffered_input``.

Each check runs *before* the allocation or loop it guards, so a
wire value that claims 1 GiB fails without allocating it.
"""

from __future__ import annotations

from ..errors import DecodeError, EncodeError
from ..limits import Limits


def check_input_size(n: int, limits: Limits, *, path: str = "") -> None:
    """Reject a record of ``n`` bytes larger than ``max_model_size``."""
    if n > limits.max_model_size:
        raise DecodeError(
            f"{n} exceeds the limit max_model_size = {limits.max_model_size}",
            path=path,
            expected=f"at most {limits.max_model_size}",
            available=n,
            reason="Limit exceeded",
        )


def check_output_size(n: int, limits: Limits, *, path: str = "") -> None:
    """Reject an encoding of ``n`` bytes larger than ``max_model_size``.

    The same bound as :func:`check_input_size`, applied to the
    output direction: ``max_model_size`` bounds a single model in
    either direction.
    """
    if n > limits.max_model_size:
        raise EncodeError(
            f"{n} exceeds the limit max_model_size = {limits.max_model_size}",
            path=path,
            expected=f"at most {limits.max_model_size}",
            received=n,
        )


def check_field_length(
    n: int, limits: Limits, *, path: str = "", offset: int | None = None
) -> None:
    """Reject a claimed field length larger than ``max_field_length``."""
    if n < 0:
        raise DecodeError(
            f"Negative length {n}",
            path=path,
            offset=offset,
            expected="a non-negative length",
            received=n,
            reason="Negative length",
        )
    if n > limits.max_field_length:
        raise DecodeError(
            f"{n} exceeds the limit max_field_length = {limits.max_field_length}",
            path=path,
            offset=offset,
            expected=f"at most {limits.max_field_length}",
            received=n,
            reason="Limit exceeded",
        )


def check_collection_size(
    n: int, limits: Limits, *, path: str = "", offset: int | None = None
) -> None:
    """Reject a claimed element count larger than ``max_collection_size``."""
    if n < 0:
        raise DecodeError(
            f"Negative count {n}",
            path=path,
            offset=offset,
            expected="a non-negative count",
            received=n,
            reason="Negative count",
        )
    if n > limits.max_collection_size:
        raise DecodeError(
            f"{n} exceeds the limit max_collection_size = {limits.max_collection_size}",
            path=path,
            offset=offset,
            expected=f"at most {limits.max_collection_size}",
            received=n,
            reason="Limit exceeded",
        )


def check_buffered_input(n: int, limits: Limits, *, path: str = "") -> None:
    """Reject buffered input larger than ``max_buffered_input``."""
    if n > limits.max_buffered_input:
        raise DecodeError(
            f"the buffered input exceeds the limit max_buffered_input = {limits.max_buffered_input}",
            path=path,
            expected=f"at most {limits.max_buffered_input}",
            received=n,
            reason="Limit exceeded",
        )


__all__ = [
    "check_buffered_input",
    "check_collection_size",
    "check_field_length",
    "check_input_size",
    "check_output_size",
]
