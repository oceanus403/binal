"""Type stub for the Rust runtime extension (crates/binal-python)."""

from collections.abc import Mapping
from typing import Any, final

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
    def decode_prefix_spans(
        self,
        type_name: str,
        data: bytes | bytearray | memoryview,
        *args: object,
        limits: Limits | None = None,
        offset: int = 0,
    ) -> tuple[Any, int, dict[str, tuple[int, int]]]: ...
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
