"""The public API surface: ``binal.__all__`` is deliberate, not accreted.

Every name in ``binal.__all__`` must be importable from ``binal``,
be a public API (no leading underscore, not an internal-module
re-export), and appear here explicitly -- so adding a public name
requires updating this list on purpose. Every public name a
submodule declares in its own ``__all__`` must either appear in
``binal.__all__`` or be listed in ``MODULE_ONLY`` as a deliberate
module-level helper, so a new public name cannot leak in (or stay
out) unnoticed.
"""

from __future__ import annotations

import importlib
import types

import pytest

import binal

#: The exact public surface. ``__version__`` is the one dunder the
#: package exports. The test pins the list exactly, so the order is
#: covered too.
EXPECTED_ALL = [
    "BCD",
    "CRC8",
    "CRC16",
    "CRC32",
    "CRC32C",
    "CRC64",
    "GUID",
    "MAC",
    "SLEB128",
    "ULEB128",
    "UUID",
    "VLQ",
    "Adler32",
    "Align",
    "Args",
    "Array",
    "AsyncReader",
    "AsyncWriter",
    "BFloat16",
    "BinalError",
    "BinaryModel",
    "BinaryReader",
    "BinaryWriter",
    "Bit",
    "BitModel",
    "Bits",
    "Bool1",
    "Bool8",
    "ByteOrder",
    "ByteOrderMark",
    "CRC16Modbus",
    "Checksum",
    "ChecksumAlgorithm",
    "Codec",
    "Complex64",
    "Complex128",
    "ComplexCodec",
    "Const",
    "Context",
    "CountOf",
    "Custom",
    "Date",
    "DateTime",
    "Decimal32BID",
    "Decimal32DPD",
    "Decimal64BID",
    "Decimal64DPD",
    "Decimal128BID",
    "Decimal128DPD",
    "DecimalFixed",
    "DecimalFloat",
    "DecodeError",
    "Document",
    "Duration",
    "EncodeError",
    "EnumField",
    "EvalScope",
    "FieldInfo",
    "FieldLayout",
    "FixedPoint",
    "Float",
    "Float8E4M3",
    "Float8E5M2",
    "Float16",
    "Float32",
    "Float64",
    "Float80",
    "Float128",
    "Follow",
    "Format",
    "Greedy",
    "HostPart",
    "HostPartKind",
    "IPv4",
    "IPv4Codec",
    "IPv6",
    "IPv6Codec",
    "IncrementalParser",
    "InspectedField",
    "Inspection",
    "Int8",
    "Int16",
    "Int24",
    "Int32",
    "Int48",
    "Int64",
    "Int128",
    "Integer",
    "LengthOf",
    "Limits",
    "MACCodec",
    "MaxLength",
    "MinLength",
    "ModelLayout",
    "NotPortableError",
    "NullTerminated",
    "Offset",
    "Padded",
    "Padding",
    "Pattern",
    "PortableSchema",
    "Prefixed",
    "Q",
    "Range",
    "Rational",
    "Ref",
    "Reference",
    "Schema",
    "SchemaError",
    "Sized",
    "Space",
    "TaggedUnion",
    "Terminated",
    "Time",
    "Timestamp",
    "UInt8",
    "UInt16",
    "UInt24",
    "UInt32",
    "UInt48",
    "UInt64",
    "UInt128",
    "UUIDCodec",
    "ValidationError",
    "VarInt",
    "When",
    "WritableStream",
    "ZigZag",
    "ZigZag32",
    "ZigZag64",
    "__version__",
    "export_schema",
    "host_parts",
]

#: Public submodules whose ``__all__`` is the source of truth for
#: what the package exposes (``binal._internal`` is excluded: it is
#: private by construction).
PUBLIC_MODULES = [
    "checksum",
    "codecs",
    "constraints",
    "context",
    "errors",
    "fields",
    "format",
    "io",
    "layout",
    "limits",
    "model",
    "portable",
    "schema",
    "types",
]

#: Names a submodule declares public that are deliberately not
#: top-level API: the ``Literal`` aliases for annotating string
#: arguments (byte and bit order, float format, varint kind, time
#: unit, UUID layout) live in their modules.
MODULE_ONLY = {
    "SpaceCodec",
    "BitOrderName",
    "ByteOrderName",
    "FloatFormat",
    "VarIntKind",
    "TimeUnit",
    "UUIDLayout",
}

#: Names whose implementation lives in ``binal._internal`` but that
#: are public top-level API by design: ``IncrementalParser`` is
#: implemented in ``_internal/stream.py`` (the streaming machinery)
#: and re-exported from ``binal``.
INTERNAL_IMPLEMENTED = {"IncrementalParser", "EvalScope"}
REMOVED_NAMES = [
    "Exact",
    "layout_of",
    "BoolCodec",
    "FloatCodec",
    "VarIntCodec",
    "VarUInt",
    "Signed",
    "Unsigned",
]


def test_all_is_the_explicit_expected_list() -> None:
    # The order is the historical one, preserved from 0.3.0 with new
    # names inserted in place; the pin is the list itself, not a sort.
    assert binal.__all__ == EXPECTED_ALL
    assert len(binal.__all__) == len(set(binal.__all__))


def test_every_export_is_importable_and_public() -> None:
    for name in binal.__all__:
        value = getattr(binal, name)
        assert name == "__version__" or not name.startswith("_"), name
        assert not isinstance(value, types.ModuleType), name
        module = getattr(value, "__module__", None)
        if module is not None and str(module).startswith("binal._internal"):
            # An internal implementation is a leak unless the name is
            # a deliberate public re-export (see INTERNAL_IMPLEMENTED).
            assert name in INTERNAL_IMPLEMENTED, (name, module)


def test_submodule_public_names_are_registered() -> None:
    top = set(binal.__all__)
    declared: set[str] = set()
    for module_name in PUBLIC_MODULES:
        module = importlib.import_module(f"binal.{module_name}")
        declared |= set(getattr(module, "__all__", []))
    unregistered = declared - top - MODULE_ONLY
    assert not unregistered, (
        "public names declared by a submodule but missing from "
        f"binal.__all__ (add them, or list them in MODULE_ONLY): "
        f"{sorted(unregistered)}"
    )
    # The other direction: every top-level export (other than
    # __version__, which __init__ defines itself, and the internal
    # implementations in INTERNAL_IMPLEMENTED) must be declared
    # public by exactly the submodule it comes from.
    stray = top - declared - {"__version__"} - INTERNAL_IMPLEMENTED
    assert not stray, f"top-level exports with no declaring submodule: {sorted(stray)}"


def test_removed_names_stay_removed() -> None:
    for name in REMOVED_NAMES:
        assert not hasattr(binal, name), name
        with pytest.raises(ImportError):
            # The test asserts the import fails; exec is the direct
            # way to spell a dynamic from-import.
            exec(f"from binal import {name}")  # noqa: S102
