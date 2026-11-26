"""Configurable resource limits for decoding untrusted input.

Decoding must never allocate in proportion to a value read from the wire
without first checking it against a bound. :class:`Limits` carries those
bounds; a model can override them per class::

    class Packet(BinaryModel, byte_order="big",
                 limits=Limits(max_field_length=1_000_000)):
        ...

Every bound is validated before any allocation it guards.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Limits:
    """Bounds applied while decoding.

    - ``max_field_length``: largest single field (bytes/str payload) in
      bytes. A wire length above this is rejected before any bytes are
      read for the field.
    - ``max_collection_size``: largest number of elements in one
      collection. A wire count above this is rejected before the first
      element is decoded.
    - ``max_model_size``: largest input accepted by :meth:`decode` for a
      single model, in bytes. The same bound applies to the output of
      :meth:`encode`, and per record to ``read`` / ``iter_read`` /
      ``IncrementalParser.feed`` -- a stream may hold many records,
      but no single record may exceed it.
    - ``max_nesting_depth``: deepest nesting of models inside models.
      Deeper input is rejected instead of exhausting the Python stack.
    - ``max_varint_bytes``: longest variable-length integer encoding in
      bytes. Width-bound varints (``ZigZag32``/``ZigZag64``) have their
      own tighter caps derived from their width.
    - ``max_buffered_input``: most bytes a streaming reader may buffer
      while waiting for a complete record.
    """

    max_field_length: int = 16_777_216  # 16 MiB
    max_collection_size: int = 1_000_000
    max_model_size: int = 67_108_864  # 64 MiB
    max_nesting_depth: int = 512
    max_varint_bytes: int = 1024
    max_buffered_input: int = 67_108_864  # 64 MiB

    def __post_init__(self) -> None:
        for name in (
            "max_field_length",
            "max_collection_size",
            "max_model_size",
            "max_nesting_depth",
            "max_varint_bytes",
            "max_buffered_input",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(
                    f"Limits.{name} must be a positive integer, got {value!r}"
                )


__all__ = ["Limits"]
