"""Binal: declarative, type-safe binary modeling for Python."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from ._internal.stream import IncrementalParser
from .bits import BitModel, Bits
from .checksum import CRC16, CRC32, Adler32, Checksum, ChecksumAlgorithm
from .codecs import Codec
from .collections import Array
from .constraints import Custom, MaxLength, MinLength, Pattern, Range
from .context import Context
from .errors import BinalError, DecodeError, EncodeError, SchemaError, ValidationError
from .fields import (
    Align,
    ByteOrder,
    Const,
    CountOf,
    EnumField,
    Exact,
    Greedy,
    LengthOf,
    NullTerminated,
    Offset,
    Padded,
    Padding,
    Prefixed,
    Sized,
    TaggedUnion,
    Terminated,
    When,
)
from .io import BinaryReader, BinaryWriter
from .layout import FieldLayout, ModelLayout
from .limits import Limits
from .model import AsyncReader, AsyncWriter, BinaryModel
from .schema import FieldInfo, Schema
from .types import (
    SLEB128,
    ULEB128,
    Bool8,
    BoolCodec,
    Float16,
    Float32,
    Float64,
    FloatCodec,
    Int8,
    Int16,
    Int24,
    Int32,
    Int64,
    Integer,
    IntegerCodec,
    Signed,
    UInt8,
    UInt16,
    UInt24,
    UInt32,
    UInt64,
    Unsigned,
    VarInt,
    VarIntCodec,
    VarUInt,
    ZigZag32,
    ZigZag64,
)

# The version is declared once, in pyproject.toml. __version__ is derived
# from the installed distribution metadata so the two cannot drift apart.
try:
    __version__ = version("binal")
except PackageNotFoundError:  # source checkout without installed metadata
    __version__ = "0.0.0+unknown"

# `from __future__ import annotations` binds the name `annotations` in this
# module's namespace; remove it so it does not leak into the public API.
del annotations

__all__ = [
    "CRC16",
    "CRC32",
    "SLEB128",
    "ULEB128",
    "Adler32",
    "Align",
    "Array",
    "AsyncReader",
    "AsyncWriter",
    "BinalError",
    "BinaryModel",
    "BinaryReader",
    "BinaryWriter",
    "BitModel",
    "Bits",
    "Bool8",
    "BoolCodec",
    "ByteOrder",
    "Checksum",
    "ChecksumAlgorithm",
    "Codec",
    "Const",
    "Context",
    "CountOf",
    "Custom",
    "DecodeError",
    "EncodeError",
    "EnumField",
    "Exact",
    "FieldInfo",
    "FieldLayout",
    "Float16",
    "Float32",
    "Float64",
    "FloatCodec",
    "Greedy",
    "IncrementalParser",
    "Int8",
    "Int16",
    "Int24",
    "Int32",
    "Int64",
    "Integer",
    "IntegerCodec",
    "LengthOf",
    "Limits",
    "MaxLength",
    "MinLength",
    "ModelLayout",
    "NullTerminated",
    "Offset",
    "Padded",
    "Padding",
    "Pattern",
    "Prefixed",
    "Range",
    "Schema",
    "SchemaError",
    "Signed",
    "Sized",
    "TaggedUnion",
    "Terminated",
    "UInt8",
    "UInt16",
    "UInt24",
    "UInt32",
    "UInt64",
    "Unsigned",
    "ValidationError",
    "VarInt",
    "VarIntCodec",
    "VarUInt",
    "When",
    "ZigZag32",
    "ZigZag64",
    "__version__",
]
