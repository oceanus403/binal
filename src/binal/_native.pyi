"""Type stub for the Rust runtime extension (crates/binal-python)."""

from collections.abc import Iterable, Mapping
from typing import Any, final

from .errors import BinalError
from .limits import Limits

@final
class Format:
    """A compiled schema: decodes and encodes its types."""

    def __init__(self, source: str) -> None: ...
    @staticmethod
    def from_json(
        json: str,
        *,
        classes: Mapping[str, object] | None = None,
        host: object = None,
    ) -> Format: ...
    @property
    def types(self) -> list[str]: ...
    def to_source(self) -> str: ...
    def to_json(self) -> str: ...
    def decode(
        self,
        type_name: str,
        data: bytes | bytearray | memoryview,
        *args: object,
        limits: Limits | None = None,
        offset: int = 0,
    ) -> Any: ...
    def decode_prefix(
        self,
        type_name: str,
        data: bytes | bytearray | memoryview,
        *args: object,
        limits: Limits | None = None,
        offset: int = 0,
    ) -> tuple[Any, int]: ...
    def decode_many(
        self,
        type_name: str,
        data: bytes | bytearray | memoryview,
        *args: object,
        limits: Limits | None = None,
        offset: int = 0,
    ) -> tuple[list[Any], list[int], int]: ...
    def encode_many(
        self,
        type_name: str,
        values: Iterable[object],
        *args: object,
        limits: Limits | None = None,
    ) -> tuple[bytes, list[int]]: ...
    def decode_prefix_spans(
        self,
        type_name: str,
        data: bytes | bytearray | memoryview,
        *args: object,
        limits: Limits | None = None,
        offset: int = 0,
    ) -> tuple[Any, int, dict[str, tuple[int, int]]]: ...
    def inspect(
        self,
        type_name: str,
        data: bytes | bytearray | memoryview,
        *args: object,
        limits: Limits | None = None,
    ) -> tuple[
        list[tuple[str, str, int, int, int, Any, str | None]],
        list[tuple[int, int, int]],
        str,
        BinalError | None,
        str | None,
    ]: ...
    def encode(
        self, type_name: str, value: object, *args: object, limits: Limits | None = None
    ) -> bytes: ...
    def encode_with_layout(
        self, type_name: str, value: object, *args: object, limits: Limits | None = None
    ) -> tuple[bytes, list[tuple[str, int, int]]]: ...
    def encode_over(
        self,
        type_name: str,
        base: bytes | bytearray | memoryview,
        value: object,
        *args: object,
        limits: Limits | None = None,
    ) -> bytes: ...
    def fixed_size(self, type_name: str) -> int | None: ...
    def host_parts(self) -> list[tuple[str, str, str, int]]: ...
    def open(
        self,
        type_name: str,
        data: bytes | bytearray | memoryview,
        *args: object,
        limits: Limits | None = None,
        offset: int = 0,
    ) -> Document: ...

@final
class Document:
    """A decoded file whose references keep their identity."""

    root: Any
    @property
    def extent(self) -> int: ...
    def __getitem__(self, reference: Reference) -> Any: ...
    def __setitem__(self, reference: Reference, value: object) -> None: ...
    def same(self, a: Reference, b: Reference) -> bool: ...
    def location(self, reference: Reference) -> tuple[str, int, int, int]: ...
    def resolve_all(self) -> None: ...
    def objects(self) -> list[tuple[Reference, Any]]: ...
    def encode(self) -> bytes: ...

@final
class Reference:
    """A handle to an object of a document; equal when it names the same object."""

    @property
    def document(self) -> Document: ...
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...
