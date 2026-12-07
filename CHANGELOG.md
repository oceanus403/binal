# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.7.1] - 2026-12-07

Version bump only.

## [0.7.0] - 2026-11-30

### Added

- `Format.inspect` and `binal inspect` show where every field and object
  of an input was read, and the bytes no field describes.
- For data that does not decode, they and `binal decode` show the field
  it failed on, as the schema declares it, and the bytes of it.
- `editors/vscode`: syntax highlighting and diagnostics for `.binal`
  schemas in Visual Studio Code.

### Documentation

- The `.binal` schema language has a page, as does inspection. The front
  page lists what a format can need, and examples use real protocols and
  file formats.
- Links between pages work on the published site.

## [0.6.2] - 2026-11-30

### Fixed

- A checksum over a reference is computed from the address the reference
  gets. It was computed before the address was known, so the encoded
  data failed its own check.
- Encoding a document keeps objects inside gathered spaces, references
  inside values with a varint length prefix, and varints stored in a
  longer form than needed. The first two were errors, and the last were
  shortened.
- Encoding an unedited document no longer moves an object that overlaps
  a reference or a computed field. An edit that would change bytes they
  share is an error.
- Encoding a value with a varint length prefix no longer panics when a
  type argument in it reads the bytes of an earlier field.
- A schema that ends in a backslash inside a string literal is an error;
  compiling it never returned. A malformed escape next to a non-ASCII
  character no longer panics when the error is rendered, and `\x` no
  longer accepts a sign as a digit.
- An `until` condition can read fields the value leaves out, such as
  computed lengths; encoding such an array failed.

## [0.6.1] - 2026-11-30

### Fixed

- Decoding a long chain of references no longer overflows the stack,
  which a small input could use to end the process. Objects nested by
  expanding references now count toward `max_nesting_depth`; open a
  document to read longer chains.
- Comparing deeply nested values no longer overflows the
  stack.
- Encoding nested structs takes time proportional to their depth; it
  grew with the square of the depth. Only the first clone of a `StructValue`
  copies its fields; later ones share them.

## [0.6.0] - 2026-11-29

### Added

- `ByteOrderMark({b"II": "little", b"MM": "big"})`: a field whose value
  chooses the byte order of the fields after it, including nested
  models and referenced objects, as TIFF and ELF headers do. A value
  the mark does not name fails validation and decoding.
- Typed model parameters: `class Chunk(BinaryModel, params={"size": int})`
  declares parameters its fields read by name, and `Args(size="length")`
  passes them from the enclosing model to a nested model, a list
  element, or a `Ref` target. Names and literals lower to the portable
  schema's type parameters.
- Gathered spaces: `Space(gather=("head", Follow("chain", "content",
  "next", chunk)))` reads a nested model from pieces stored elsewhere --
  earlier `bytes` fields and chains of objects -- as SQLite overflow
  pages and FAT cluster chains require. The pieces are derived fields
  that encoding fills from the model.
- A `Ref` may point to bytes, a string, or a list, described by the
  field's other markers (`Annotated[bytes, Ref(UInt32), Sized("count")]`),
  without a wrapper model.
- The SQLite schema reads index b-trees: interior and leaf index pages,
  with index keys that spill into overflow pages, checked against
  sqlite3.
- Format schemas for PNG, GIF, WAV, tar, and gzip, each checked against
  an independent reader and re-encoded to the original bytes.
- `octal(bytes)` in schema expressions: the number written in ASCII
  octal digits, as tar headers store sizes.
- `Model.decode_many(data)` and `Model.encode_many(records)` decode and
  encode records stored back to back in one call, each validated as
  `decode()` and `encode()` validate one; `Format.decode_many` and
  `Format.encode_many` do the same for a schema's types. A failure's
  path names the record (`Point[3].x`).

### Changed

- Building from source needs Rust 1.88 or newer.
- Engine values are 48 bytes instead of 64: struct and enum values are
  boxed and text is shared (`Value::Str` holds an `Arc<str>`). Build
  them with `Value::from` and `Value::str`.
- Expressions are compiled once into closures instead of being
  interpreted from their tree on every evaluation: decoding real
  formats is up to 10% faster.
- Decoding arrays of records is about 5x faster, encoding them about
  1.7x: a decoded model whose every rule the decoder already enforced is
  not walked again, nested models whose checks are only per field are
  checked without the validation walk, and field names are not created
  again for every element.

### Fixed

- A size, check, or position resolved only once the whole input is
  written (`bytes size input_size() - here() - 8`) read `here()` at the
  end of the struct instead of where the field starts, so encoding
  failed.

## [0.5.1] - 2026-11-28

### Changed

- Faster construction, encoding, and decoding: validation compiles one check per field and builds error paths and offsets only when a check fails, decoding no longer re-validates nested models it just decoded, and lists of whole-byte integers are packed and unpacked in one pass. Validation rules, error messages, paths, and offsets are unchanged.

## [0.5.0] - 2026-11-28

### Changed

- Python 3.13 is the minimum supported version.
- Models are not hashable: they compare by value and are mutable.
- Context is decode-only and passed as `context={...}`; context
  keyword arguments are gone. `encode()`, `write()`, `write_file()`,
  `write_async()`, and `BinaryWriter.write_at()` take no context,
  since an instance already holds its context fields' values. An
  unknown context key, or a context that is not a mapping, is a
  `ValidationError`.
- A context field is required unless it has a class-level default;
  `Context(default=...)` is removed and allowing `None` in the
  annotation no longer makes the field optional.
- Codecs have one signature, `encode(value, scope, /)` and
  `decode(value, scope, /)`, where `scope` is the `EvalScope` of
  earlier fields and context. A codec must be used as an instance.
- Derived fields (`Const`, `LengthOf`, `CountOf`, `Checksum`,
  `Offset`, `Padding`) must be declared `= field(init=False)`. Their
  values are read-only and computed from the instance on every
  access, so `LengthOf`/`CountOf` never go stale and `Checksum`/
  `Offset` report the encoded value instead of `0`.
- A `When` field must be annotated `X | None`; it is `None` exactly
  when its condition is false, has no implicit `None` default, and a
  value given while the condition is false is a `ValidationError`. A
  `When(predicate)` field is present when the predicate's result is
  truthy.
- A field whose size or count comes from a conditional field must
  share that field's `When`; the implicit "read to the end of the
  input when the length is absent" fallback is removed.
- A field without a default cannot follow a field with one.
- `Integer` is public field metadata (`Annotated[int, Integer(24)]`)
  with an optional `byte_order`.
- An enum field only accepts members. `on_unknown="keep"` requires an
  `Enum | int` annotation, since unknown values decode as `int`.
- `TaggedUnion` variants must be exactly the union's members, given as
  classes; string variant names are removed.
- `Terminated` rejects a list that would not decode back to itself: a
  sentinel inside a list without `include=True`, or a list with
  `include=True` that does not end with exactly one sentinel. A
  predicate sentinel requires `include=True`.
- A stripped `Padded` value that decoding would not give back
  unchanged (for example one ending with the pad byte) is a
  `ValidationError`.
- `Pattern` matches the whole string (`re.fullmatch`).
- Field markers validate their arguments when constructed and raise
  `SchemaError`.
- `BinaryModel.write()` retries short writes, raises
  `BlockingIOError` when the stream returns `None` and `OSError` when
  it returns `0`, and no longer flushes the stream.
- `read_async()` requests no byte past the record, so the stream can
  be handed on after it.
- `Schema` and `FieldInfo` are frozen; `Schema.fields` is a tuple.
- Binal depends on `fastcrc`, which computes every built-in CRC, and
  `tibs`, which encodes bfloat16 and the 8-bit float formats.
- `BinaryReader.read_float()` / `BinaryWriter.write_float()` take a
  float format name (`"binary32"`, `"bfloat16"`, ...) instead of a
  bit width, and `read_varint()` / `write_varint()` accept the
  `"vlq"` kind.
- A union field without `TaggedUnion` is an untagged union instead of
  a `SchemaError`.
- `Sized` / `Prefixed` on a list bound it by byte length instead of
  being rejected.
- `NullTerminated` and `Terminated(delimiter)` apply to `bytes` and
  `str` fields, and `Greedy()` to `str` fields.
- The varint representation is `VarInt`, and `Float` takes a format
  name instead of a bit width (`Float(format, byte_order=None)`);
  both are public.

### Added

- `BinaryReader.read_model()` and `BinaryWriter.write_model()` read
  and write one model record at the current position.
- `WritableStream`, the protocol `BinaryModel.write()` accepts.
- `binal.types.ByteOrderName` and `binal.types.BitOrderName`.
- Integers: `UInt48`, `Int48`, `UInt128`, `Int128`.
- Floats: `Float8E4M3`, `Float8E5M2`, `BFloat16`, `Float80` (x87
  extended), and `Float128` (binary128).
- Decimal floating point: `Decimal32BID`, `Decimal32DPD`,
  `Decimal64BID`, `Decimal64DPD`, `Decimal128BID`, `Decimal128DPD`,
  and `DecimalFloat(bits, encoding)`; encoding is exact.
- Varints: `VLQ` and the arbitrary-precision `ZigZag`.
- Fixed point: `FixedPoint(bits, fraction_bits, signed=True)`,
  `Q(m, n)`, and `DecimalFixed(bits, scale, signed=True)`.
- `BCD(digits, packed=True, signed=False)`, packed and unpacked.
- `Bit` and `Bool1`, one-bit integer and boolean aliases.
- `tuple[A, B, ...]` fields.
- Recursive models defined inside a function.
- Semantic types: `UUID`, `GUID`, `IPv4`, `IPv6`, `MAC`, `Complex64`,
  `Complex128`, `Timestamp`, `DateTime`, `Date`, `Time`, `Duration`,
  and `Rational`, with their codec classes (`UUIDCodec`,
  `IPv4Codec`, `IPv6Codec`, `MACCodec`, `ComplexCodec`).
- Checksums: `CRC8`, `CRC16Modbus`, `CRC32C`, and `CRC64`.

### Removed

- `Exact`, `layout_of`, and `ModelLayout.total_bits_padded`.
- The `binal.bits` and `binal.collections` modules.

### Fixed

- Inherited fields are ordered base first, and `byte_order`,
  `bit_order`, and `limits` are inherited by subclasses.
- `NullTerminated` writes and reads a NUL code unit of the encoding's
  width (two bytes for UTF-16), rejects a string containing NUL, and
  rejects encodings whose NUL is not a run of zero bytes.
- `None` for a required field is rejected at construction.

## [0.4.0] - 2026-11-26

### Added

- Models are hashable: `__hash__` is consistent with `__eq__` over
  the init fields. Models stay mutable, so a hash is only stable
  while the instance is not mutated — do not mutate a model while
  it is a dict key or a set member.
- `ValidationError` now carries `offset`, the byte offset when it is
  known.
- `Float(bits)` factory for custom-width floating-point types
  (e.g. `Float(24)`), mirroring `Integer(bits, signed=...)`: the
  replacement for constructing a `FloatCodec` directly, which is
  no longer public.
- `EvalScope` is exported from the top level
  (`from binal import EvalScope`): the scope type seen by computed
  expressions (`Sized`, `Array(count=...)`, `Offset`, `Align`,
  `Bits` width) and `When` predicates, so a named function can
  annotate its parameter instead of using an inline lambda or
  importing from `binal._internal`.
- `layout_of(instance)` is now exported from the top level
  (`from binal import layout_of`): it was already public in
  `binal.layout` but missing from `binal.__all__`.
- Random-access I/O: `BinaryReader.open(path)` returns a reader
  that owns its file (closed by the context manager or `close()`)
  and reads through `os.pread` without loading the file, and
  `BinaryReader.read_at(model, offset, size=None, context=None)`
  decodes one record at an absolute offset -- reading exactly
  `size` bytes, or, for `size=None`, a self-delimiting record
  bounded by `Limits.max_model_size` and EOF -- with the
  supplied context, with offset/size bounds validated before
  reading as a structured `DecodeError`, and with the reader's
  position restored afterwards on success and on failure. A
  record in a sized window must consume exactly `size` bytes
  (trailing bytes are an error; needing more is a truncation
  error). `BinaryWriter.open(path, "wb" / "r+b")` and
  `write_at(instance | bytes, offset)` are the symmetric write
  side (buffered sequential writes, flushed before an
  out-of-order write, position restored). `Reader.checkpoint()`
  / `restore()` is the single save/restore mechanism, shared
  with `Offset` decoding -- an `Offset` target that fails
  mid-decode now restores the reader position. Indexed records
  need no framework: read an index model, then `read_at` per
  entry (see `examples/indexed_file.py`).
- Typed incomplete-input signal: `DecodeError.is_incomplete`
  (plus `claimed`, the byte count the failing read needed) marks
  an error that means "the input ended mid-field". Streaming
  code branches on the flag, never on the `reason` string, so a
  malformed input that happens to raise "Unexpected end of
  input" is no longer buffered until EOF, and a truncated varint
  is no longer treated as malformed. `reason` text is unchanged.
- Uniform resource limits: `_internal/limits_check.py` is the
  one choke point (`check_input_size`, `check_output_size`,
  `check_field_length`, `check_collection_size`,
  `check_buffered_input`). `decode_partial` and `read` /
  `iter_read` now enforce `max_model_size` per record,
  `encode()` enforces it on the output (the same bound, both
  directions), and `IncrementalParser.feed` / `close` and
  `AsyncRecordReader` fail a single record larger than
  `max_model_size` even when the buffer is under
  `max_buffered_input`. A claimed field length above
  `max_field_length` fails fast without waiting for EOF.
- Offset-based streaming buffers: `IncrementalParser` and
  `AsyncRecordReader` keep the buffer as a `bytearray` with a
  start offset and decode from a `memoryview` over the
  unconsumed bytes (the `Reader` keeps a `memoryview` without
  copying), instead of copying the whole buffer and memmoving
  it on every attempt; `StreamReader.compact` advances a start
  offset and only memmoves past 64 KiB. A 1 MiB record fed 1
  byte at a time went from 26.17s to 10.04s, scaling linearly
  (256 KiB: 2.47s). The decoder is still not resumable -- each
  attempt re-decodes from the buffer start, failing fast at the
  first missing byte -- by design for 0.4.0.
- One zero-progress guard (`ensure_progress`) for `read`,
  `iter_read`, `read_async`, `iter_read_async`,
  `IncrementalParser.feed` / `close`: a zero-size record raises
  `DecodeError` in a streaming context. `decode_partial`
  returning `consumed == 0` stays legitimate for a single call;
  looping on it is the caller's bug.
- `BinaryModel.write` loops on short writes (a `write` returning
  0 raises `OSError`; one returning `None` is assumed to have
  taken the whole buffer). `write_async` documents that
  cancellation may leave a partial record on the wire (no
  atomicity guarantee); `AsyncRecordReader` stays usable after
  `CancelledError` -- a cancelled fill appends nothing, so the
  next read resumes from the buffered bytes.
- External context: `Annotated[RecordFlags, Context()]` declares a
  field that takes a constructor argument, occupies zero bytes on the
  wire, and is not derived. Its value is supplied to every entry
  point (`decode`, `decode_partial`, `read`, `iter_read`,
  `read_async`, `iter_read_async`, `incremental_parser`, `read_file`,
  `encode`, `write`, `write_file`, `write_async`) as
  `context={...}` or as keyword arguments named after the fields
  (keyword arguments win on a duplicate name). Context is passed down
  the nesting tree by default; a nested model may declare its own
  context fields, satisfied from the same context by name, with an
  explicitly supplied value beating an inherited one from the
  enclosing model's values, which beats the field's default. A missing
  required context field raises `ValidationError` before any byte is
  read or written. Context is visible to `When` predicates, computed
  expressions, `LengthOf`/`CountOf` targets, validators, and codecs
  (`Codec.encode`/`decode` gain an optional `context` parameter;
  codecs written without it keep working). A context field is
  required unless the annotation is `Optional` or a default is given
  (`Context(default=...)` or a class-level default); a class-level
  default is what makes it optional in the statically-checked
  constructor. Context fields are init fields, so they appear in the
  synthesized constructor signature and are statically checked.
- Computed field dependencies: a size, count, offset, bit width, or
  alignment may be a literal, a field name, or a plain Python callable
  over the evaluation scope -- `Sized`, `Array(count=...)`, `Offset`,
  `Align`, `Exact`/`Padded` length, and `Bits` width all accept
  `int | str | Callable[[EvalScope], int]`, and `When` predicates are
  unified onto the same scope (decoded values so far plus context).
  Evaluation order is declaration order; an expression may only read
  fields declared before the field that uses it, plus context fields
  (available from the start). The computed value is validated before
  anything acts on it: it must be a non-negative `int` (rejecting
  `bool`, `float`, `str`, `None`) and satisfy `Limits`
  (`max_collection_size` for counts, `max_field_length` for lengths)
  before allocation or looping; a computed offset is verified
  against the wire on decode and the target's actual position on
  encode. A computed count that disagrees with the list length on
  encode raises `ValidationError`. A callable may declare
  `depends_on=(...)` so the compiler checks its references at class
  definition; cycles among derived/computed values are rejected with
  the cycle path. A callable reading a missing key raises a structured
  error naming the field, never a bare `KeyError`. A computed size is
  dynamic: `fixed_size()` is `None` when any expression is present.
- Exact-length binary data: `Exact(length)` for values that are
  always exactly `length` bytes (decode returns them as-is, with no
  stripping; encode requires `len(value) == length`) and
  `Padded(length, pad=b"\x00", strip=True)` for explicitly padded
  data (encode pads with the pad pattern, decode strips trailing
  pad bytes when `strip` is True). The same marker means the same
  thing for `bytes` and `str`. `Const` now infers `Exact`, so a
  constant such as `Const(b"\x01\x00")` round-trips.
- Parameterised bit models: `BitModel(storage=UInt16)` (or
  `storage=UInt64`, or any integer type) declares the model's
  storage width. The sum of the fields' bit widths must equal the
  storage width, or class definition fails with `SchemaError`;
  trailing padding bits must be an explicitly named field (e.g. a
  `Const(0)` bit field, zero on encode and verified zero on
  decode). Multi-byte storage layout: the fields pack into one
  integer of the storage width (first field most significant for
  `bit_order="msb"`, least significant for `"lsb"`) serialized with
  the storage byte order. A `BitModel` without `storage` keeps the
  open-ended packing.
- Enum and flag bit fields: `Annotated[TraceOp, Bits(2)]` now
  compiles to a 2-bit field carrying the enum (converting via the
  enum on decode and via `int(value.value)` on encode, with the
  `EnumField` `on_unknown` semantics), instead of silently widening
  to an 8-bit `UInt8` field. The same separation applies to plain
  enums: an `IntegerCodec` representation on an enum field
  (e.g. `Annotated[Color, UInt16]`) is now its underlying type
  instead of being ignored in favour of the default `UInt8`.
- Nested-order precedence: a nested model's own class-level
  `byte_order`/`bit_order` now win over its parent's, and a
  field-level `ByteOrder` marker on the field that holds the nested
  model wins over both; an explicit `storage` byte order wins for
  that storage. Standalone and nested encodings are now identical
  under equivalent configuration. A nested `BitModel` with a fixed
  storage width is byte-aligned on exit; one without storage ends
  at its bit position and the parent continues packing (when the
  bit orders agree). See "Changed" below for the breaking change.
- Bit-accurate layout introspection: `schema()` now reports
  `bit_offset`/`bit_size` per field, and `layout()` reports the
  *logical* bit count in `total_bits` (9 for a 9-bit model) with the
  flushed count in `total_bits_padded` (`total_bytes * 8`). The
  static size simulation mirrors the writer exactly, so `schema()`
  offsets, `layout()` offsets, and `fixed_size()` agree with
  `len(encode())` for bit fields, non-byte-multiple integers, and
  nested bit models.
- Static typing for model constructors: `BinaryModel` is decorated
  with `typing.dataclass_transform`, so type checkers synthesize the
  constructor from the field declarations -- accurate parameter names,
  types, defaults, and required fields, with IDE autocompletion.
  Derived fields (`Const`, `LengthOf`, `CountOf`, `Checksum`,
  `Offset`, `Padding`) take no constructor argument; mark them
  `= field(init=False)` (from `dataclasses`). `When`-guarded and
  `Optional` fields default to `None` at runtime; give them an
  explicit `= None` default to make them optional in the constructor.
- `IncrementalParser` is generic over its model type:
  `Packet.incremental_parser()` infers `IncrementalParser[Packet]`
  and `feed()` infers `list[Packet]`. Decoding (`decode`,
  `decode_partial`, `read`, `iter_read`, and the async variants)
  preserves the concrete model type.
- Consumer-facing static typing tests (`tests/test_typing.py`) run
  Pyright over fixture files using only the public API and assert the
  expected errors and inferred types.

### Changed

- **Breaking:** `encode()` now revalidates the instance before any
  byte is written, running the same checks as construction: field
  types, field and element constraints, nested models, derived
  consistency, then `__binal_validate__`. A model mutated into an
  invalid state after construction can no longer be encoded, and a
  failed `encode()` writes nothing.
- Encoding and decoding now share one internal binary-type
  representation, so a type behaves the same as a model field, a
  collection element, a codec storage type, and a nested structure;
  unsupported combinations are rejected at schema compilation
  instead of failing at runtime.
- **Breaking:** nested-model order precedence is reversed. A nested
  model's own class-level `byte_order`/`bit_order` now win over its
  parent's (previously the parent's orders were applied to the
  nested model and its own orders were silently discarded, so a
  nested bit model could encode differently from the same model
  standalone). A field-level `ByteOrder` marker still wins over
  both. Models whose nested models declared different orders from
  their parents will now produce different bytes -- the bytes the
  nested model produces standalone.

### Removed

- The codec representation classes are no longer public exports:
  `IntegerCodec`, `FloatCodec`, `BoolCodec`, and `VarIntCodec`
  are removed from `binal.__all__` (and from `binal.types.__all__`).
  They were the representation objects inside the `Annotated`
  aliases, not a user-facing spelling: write `UInt8` / `Integer(24)`
  / `Float(32)` / `Bool8` / `ULEB128` instead. The classes still exist
  in `binal.types` for the compiler and for `typing.get_args`
  introspection. The `IntegerCodec(byte_order=...)` per-field byte
  order spelling goes with them; `ByteOrder("little")` is the only
  public per-field spelling.
- `VarUInt` and `VarInt` are removed; they were exact duplicates of
  `ULEB128` and `SLEB128`. Use the precise names.
- `Signed` and `Unsigned` are removed; they were sugar over
  `Integer(bits, signed=...)`. Use `Integer(bits, signed=True)` and
  `Integer(bits, signed=False)`.
- `Fixed` is removed; use `Exact` for exact-length data and
  `Padded` for explicitly padded data. `Fixed` previously padded
  with NULs on encode and stripped them on decode, so a `bytes`
  value with meaningful trailing zeros (e.g. `b"\x01\x02\x00\x00"`)
  did not survive a round-trip. Keeping the name with new semantics
  would have silently changed existing users' wire values, so the
  split is a removal instead: `Fixed(n)` on a field that relied on
  padding/stripping becomes `Padded(n)` with identical bytes, and
  `Fixed(n)` on a nested-model frame becomes `Exact(n)`.

### Fixed

- A dangling `Sized` or `Array` marker — one that no framing or
  count mechanism consumes, e.g. `Sized` on an `int` field or
  `Array` on a non-list field — is now rejected at class definition
  with `SchemaError` instead of being silently ignored.
- Annotation resolution: in a file using
  `from __future__ import annotations`, a callable embedded in an
  annotation (a `When` predicate, a computed expression) could not
  see module-level names -- `typing.get_type_hints` evaluates class
  annotations with the class namespace as the globals, so a predicate
  referencing an enum member failed at runtime with `NameError`.
  Annotations are now resolved per base class with that base's module
  globals as the eval globals.
- Framing markers on an `Optional` field (`Sized`, `Prefixed`,
  `Exact`, `Padded`, `Array`, ...) were silently dropped, so the
  field read greedily instead of to its frame. They are now
  re-attached to the inner type when the `Optional` is compiled.
- `Sized` now accepts an `int` size statically (`Sized(4)`), and
  `When`'s predicate parameter is typed
  `str | Callable[[EvalScope], bool]`, so a lambda predicate's
  parameter type is inferred instead of reported unknown.
- An `Offset` target that failed mid-decode left the reader
  positioned wherever the failure happened; the position is now
  restored to where it was before the seek, on failure as on
  success.
- An `Offset` target pointing backwards -- to bytes the sequential
  reader already passed -- was unreadable: after the target the
  decoder restored to `start + target size`, overshooting the
  input (e.g. offset 10 in a 7-byte input). It now restores to
  `max(sequential position, target end)`, so backward and
  overlapping targets decode and the fields after them read from
  the sequential position.
- Best-effort `ValidationError` offsets after bit fields were
  wrong: a byte field after a bit field was reported a byte
  early, and a sub-byte integer (e.g. a 12-bit `int`) was treated
  as byte-aligned although the writer packs it with the preceding
  bits. Offsets now match the writer's rounding.
- `read()` (single record) had no zero-progress guard, so a
  zero-size model left the stream positioned after 0 bytes and a
  caller looping on it would loop forever; it now raises
  `DecodeError` like `iter_read`.

## [0.3.0] - 2026-11-26

### Changed

- Minimum supported Python is now 3.12 (3.12–3.15 tested); Python 3.11 is no longer supported.
- `Codec` now uses PEP 695 type parameters (`class Codec[PyT, StorageT]`); the module-level `PyT` and `StorageT` names are removed.
- `ChecksumAlgorithm` is now a PEP 695 type alias (`type ChecksumAlgorithm = Callable[[bytes], int]`).
- The compiler internals are split into focused modules (`spec` for the field spec data model, `sizes` for fixed-size and layout computation); the public API is unchanged by this split.
- Error message formatting is shared across `ValidationError`, `EncodeError`, and `DecodeError`; messages are unchanged.

### Removed

- `Magic` is removed; use `Const` for constant fields of any type, including bytes (`Const(b"BINA")` behaves exactly like the old `Magic(b"BINA")`).
- `PyT` and `StorageT` top-level exports, superseded by the PEP 695 type parameters on `Codec`.

## [0.2.0] - 2026-11-25

### Added

- Incremental streaming I/O: `StreamReader` reads one record at a time
  from a stream without slurping it; `iter_read` / `iter_read_async`
  iterate multi-record streams; `IncrementalParser` feeds fragmented
  input and returns complete records as they arrive.
- Partial decoding: `BinaryModel.decode_partial(data, offset=0)` decodes
  one record at an offset, allows trailing data, and reports the
  consumed byte count and error offsets relative to the original input.
- Offset / pointer fields: `Offset(target, base="start" | "self")`.
- Bounded nested models: `Prefixed` / `Sized` / `Fixed` framing on
  nested-model fields, with the frame fully consumed or rejected.
- Terminated collections: `Terminated(sentinel, include=False)` with
  value or predicate sentinels and missing-terminator detection.
- Greedy fields: `Greedy()` lists that consume the remaining input.
- Constant fields generalized: `Const(value)` for int, float, bool,
  bytes, str, and enum, beyond `Magic`.
- Unified field-level byte order: `ByteOrder("big" | "little")`.
- Predicate conditions: `When(predicate)` for compound and custom
  conditions over already-decoded values; the field-equality form is
  unchanged.
- Recursive unions: `TaggedUnion` variants may be named as strings.
- Cross-field validation: models may define `__binal_validate__`,
  run after construction and after decode.
- Runtime layout introspection: `BinaryModel.layout()` returns a
  `ModelLayout` with each field's path, byte/bit offsets and sizes.
- Public low-level binary I/O: `BinaryReader` / `BinaryWriter`.
- Configurable resource limits: `Limits` (per model via `limits=`).
- `ZigZag32` and `ZigZag64` are now genuinely distinct widths.
- API reference documentation for every public API.
- Hypothesis property tests for round-trip invariants.

### Fixed

- Release pipeline: the release workflow now verifies (lint, typecheck,
  tests, distribution build and verification, isolated wheel install)
  before publishing; the GitHub Release lists exactly the wheel and
  sdist.
- `encode()` no longer mutates the instance; derived lengths, counts,
  and checksums are computed into a local dict.
- Negative lengths no longer move the reader backwards; checksums after
  bit fields no longer corrupt the stream; unbounded zero-size list
  decode is capped by `max_collection_size`.
- Strict encode-time type checks: no silent coercion of values.
- Varint length caps enforced (ZigZag32: 5 bytes, ZigZag64: 10 bytes).
- Bit values are range-checked instead of silently masked.
- Unions are validated on encode; `TaggedUnion` on a non-union field
  is a schema error.
- `decode()` enforces `max_model_size` and converts `RecursionError`
  to `DecodeError`.
- `pyproject.toml` is the single version source; `binal.__version__`
  derives from installed distribution metadata.
- CI now covers Python 3.11–3.15.

### Changed

- Overlong (non-canonical) varint encodings are accepted on decode;
  only the length cap is enforced.
- Fixed `bytes` decode strips trailing zero padding; values with
  meaningful trailing zeros need `Prefixed` / `Sized`.

## [0.1.1] - 2026-11-25

### Fixed

- Corrected package author metadata to Oceanus. The 0.1.0 release on PyPI
  carried a wrong author name; PyPI releases are immutable, so this release
  supersedes it.

### Added

- Documentation deployed to GitHub Pages via static export.
- Dependabot configuration for Python, docs (pnpm), and GitHub Actions.

### Changed

- Docs tooling migrated from npm to pnpm.

## [0.1.0] - 2026-11-25

### Added

- Declarative binary modeling with `BinaryModel` and `BitModel`.
- Integers (standard and custom widths), floats, booleans, bytes, strings, and bit fields.
- Collections, nested models, enums, tagged unions, conditional and dependent fields.
- Length-prefixed, fixed-length, null-terminated, and length-dependent fields.
- Derived lengths and counts, magic bytes, padding, and checksum verification (CRC32, CRC16, Adler32).
- Variable-length integers: ULEB128, SLEB128, ZigZag.
- Validation constraints: `Range`, `MaxLength`, `MinLength`, `Pattern`, `Custom`.
- Custom codecs via `Codec`.
- Schema introspection, file/stream/async I/O, and structured errors.
- Fumadocs documentation, examples, benchmarks, and GitHub Actions CI.
- PyPI Trusted Publishing via the `release.yml` workflow (tag-based).
