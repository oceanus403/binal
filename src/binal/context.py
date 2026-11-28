"""External context: field values that come from outside the wire.

A *context field* is declared with the :class:`Context` marker::

    class Record(BinaryModel):
        flags: Annotated[RecordFlags, Context()]
        payload: Annotated[bytes | None, When(lambda s: s["flags"].has_payload), Sized(...)]

It occupies zero bytes. Like any field it is a constructor argument
and an instance attribute, so encoding needs nothing extra. When
decoding, its value is supplied by name through ``context=``::

    Record.decode(data, context={"flags": index.flags})

Rules:

- Every key in ``context`` must name a context field declared in the
  model or in a model nested inside it; other keys are rejected.
- A nested model's context field takes the supplied value, else the
  value of the enclosing model's field of the same name, else its
  default (a class-level default, as for any field).
- A missing required context field, or a value of the wrong type
  (checked element by element for generic types), raises
  :class:`~binal.ValidationError` before any byte is read.
- Context is visible to ``When`` predicates, computed lengths and
  counts, validators, and codecs through the evaluation scope.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Context:
    """Marker: this field's value is supplied from outside the wire."""


__all__ = ["Context"]
