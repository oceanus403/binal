# Binal architecture

Binal describes a binary format once, as a **schema**, and runs it with
one engine in every language. This document records the design: the
semantic core, how every high-level structure is derived from it, how
the runtime executes it, and what is not done yet.

## 1. Layers

```
 .binal text ──┐                         ┌── Rust API   (binal-core)
 JSON schema ──┼─► Schema ──► compile ──► Program ──┼── CLI        (binal-cli)
 bindings  ────┘  (portable)  (checked)  (executed) └── Python     (binal._native)
```

| Layer | Crate / module | Role |
|---|---|---|
| Schema | `binal-core::schema` | The portable definition: plain data, serializable to JSON, printable to `.binal` text. Every front end produces it. |
| Syntax | `parse`, `print` | The `.binal` text form; printing is canonical and re-parses to an equal schema. |
| Compiler | `compile` | Resolves every name (fields to slots, types to ids, variants to constants), type checks every expression, and reports schema errors with source positions before any data is read. |
| Runtime | `decode`, `encode`, `eval`, `io` | One decoder and one encoder dispatching on the compiled program. No per-language engines. |
| Bindings | `binal-python`, `binal-cli` | Convert values at the boundary; no format logic. |

## 2. The semantic core

Everything is built from a small set of independent parts. Each one
does one job, and each composes with all the others.

**Types**: what a value is and how it is laid out.

| Form | Meaning |
|---|---|
| `u8` … `u128`, `i1` … `i128`, `u16le`, `f32be`, `bool`, `flag`, varints | Scalars. Widths that are not whole bytes are bit fields. |
| `bytes`, `str(enc)` | The rest of the enclosing region. |
| `[T; count]` | Arrays: `n`, `prefix u16`, `rest`, `until cond`, `terminated v`. |
| `Name(args)` | A struct, enum, or alias, with arguments for its parameters. |
| `match e { p => T, … }` | The type is selected by a value. |
| `T size n` / `prefix u16` / `terminated b"\0"` / `padded n` | A **frame** bounds any type to a byte region, which the value must fill. |
| `space(codec) T` | The region's bytes, optionally decompressed, form a new **address space**. |
| `ref(u32, …) Name` | A **reference**: an address of an object stored elsewhere. |

**Fields**: where a typed value goes in a struct.

| Clause | Meaning |
|---|---|
| `if cond` | The field is present only when `cond` holds. |
| `at pos` | The field is at an absolute position; the sequential cursor does not move. |
| `align n` | Zero padding before the field. |
| `= expr` | Computed: written on encode, verified on decode. |
| `where cond` | A check the value must satisfy. |

**Struct members**: `byte_order e` and `bit_order` directives, which
apply to the fields after them and to the types those fields contain,
and `let name = e`, a named value computed from earlier fields with no
bytes.

**Expressions** are pure and typed. They cover arithmetic (floor
division), comparisons, and `? :`, plus layout facts (`sizeof`,
`offsetof`, `bytesof`, `start`, `index`, `input_size`), integrity
(`crc8` … `crc64`, `adler32`), and transforms (`inflate`, `zeros`,
`rfind`). An expression that decides *how to read* a field sees only
earlier fields. Computed values and checks may read any field, because
they run once the struct is complete.

### The two structural primitives

The six real formats in `formats/` showed exactly where the scalar
core broke down. Each break came from one of two missing concepts:

| Problem in a real format | Missing concept |
|---|---|
| A pointer had to be two fields, `next: u32` and `child: T at next`, so the address was user data: editing broke it, a cycle looped, and a shared target was read twice (TIFF, SQLite). A directory needed a helper struct to reach its records (ZIP). | **Reference with identity** |
| Addresses relative to a region (ELF string table offsets, SQLite cell pointers within a page). Structure inside compressed or embedded bytes. | **Address space** |

**`space(codec) T`.** The bytes of the enclosing region, passed through
the codec (`deflate`, `zlib`) when one is given, become a new address
space in which `T` is read. Positions, `start()`, `input_size()`, and
references inside it are relative to that space. The value must cover
the whole space. On encode, `T` is written into a fresh space, which
is finished on its own (allocations placed, backpatches applied,
deferred checks run) and then written through the codec.

**`ref(storage, base e, unit u, null v, in s, align a) Name(args)`.**
The `storage` integer `k` locates an object at address `base + k ×
unit` in the current space, or in the space `s` names. If `k` equals
`null`, the value is none.

- **Identity.** An object is identified by its space, address, type,
  and arguments, so references to one object share it and cycles can
  be represented.
- **Reading.** Objects are read after the structure that refers to
  them, one at a time and never recursively. A chain or cycle can
  therefore be any length, and reading is naturally lazy.
- **Writing.** On encode, objects are allocated: appended to their
  space, aligned to `align` and to whole `unit`s from `base`. Equal
  objects of one type in one space are stored once, which is
  interning. The storage integer is backpatched once the object is
  placed.

`unit` handles page- and block-numbered formats (SQLite pages, FAT
clusters, ext2 blocks). `in s` with `s` a `space bytes` field gives
pools: a string table is just references allocated into one.

## 3. Derived structures

None of these needs a new construct. Each row is a pattern over the
core, and `crates/binal-core/tests/abstractions.rs` or
`crates/binal-core/tests/formats.rs` tests each one.

| Structure | Derivation | Tested by |
|---|---|---|
| Record | `struct` | everywhere |
| Group, section | nested `struct`, possibly framed (`size`) | ELF, MP4 |
| Region | any type with a frame | `framed_values_must_fill_their_region` |
| Table | `[Row; n]` with `n` computed as `len(rows)` | ZIP directory, SQLite records |
| Heterogeneous collection, chunk, TLV | `[Chunk; rest]`, where `Chunk` is a tag, a length, and `match tag { … } size length` | `heterogeneous_chunk_stream`, PCAPNG, MP4 |
| Recursive container | a type that contains itself, bounded by frames | MP4 boxes, `List` chunks |
| Dynamic dispatch | `match` on any value: tag, version, type, class | ELF word size, SQLite columns |
| Segment, positioned data | `at pos` | ELF segments and sections |
| Index, directory | `[ref(u32) Record; n]` | `a_directory_of_records_stored_elsewhere`, ZIP |
| Linked list, object graph | `ref(…, null 0) Node`; shared and cyclic references keep identity in a document | TIFF IFDs, `cycles_are_kept…` |
| Tree of pages, B-tree | page-numbered references: `ref(u32, base -size, unit size) Page` | SQLite |
| String table, pool, arena | `ref(…, in pool) Name` into `pool: space bytes` | `a_string_table_is_built_and_interned_on_encode` |
| Address space, embedded format | `space T` | `a_space_has_its_own_positions` |
| Transformed substructure | `space(zlib) T` | `a_compressed_substructure` |
| Overlay, union of views | several fields `at` the same position; the encoder requires them to agree | `overlays_are_views_of_the_same_bytes` |
| Cross-structure dependency | parameters (`Header(class == 2)`), `let`, and member paths in expressions | ELF, SQLite |
| Dual byte order | `byte_order` computed from data | ELF, TIFF, PCAPNG |
| Integrity check | `crc = crc32(bytesof(a, b))`, `where crc32(inflate(data)) == crc` | ZIP, `checksum_over…` |
| Length/count/offset bookkeeping | computed fields: `n = sizeof(x)`, `count = len(xs)` | every format |
| Trailer that repeats the length | `trailer: u32 = length` | PCAPNG |
| Version-gated fields | `if version >= 2` | MP4 (`Time(version)`) |
| Unknown-data preservation | `rest: bytes` fields, or `encode_over` / `encode_document_over` | ELF gaps, TIFF strips, SQLite free space |

## 4. Runtime

### Decoding

- The input is address space 0. Readers are copyable cursors; a
  positioned field reads from a copy.
- `bytes` values share the input buffer (`bytes::Bytes`), and the CLI
  memory-maps its input, so large payloads are never copied.
- Every bound is checked before anything is allocated:
  `max_field_length`, `max_collection_size`, `max_input_size`,
  `max_nesting_depth`, and `max_varint_bytes`. Expanding shared
  objects into plain values is also bounded, because a hostile input
  could otherwise make that expansion exponential.
- Deep nesting grows the native stack on demand (`stacker`), so the
  configured limit, not the platform stack, is what bounds it.
- Errors carry a path (`directory[3].file.data`), a byte offset, and a
  kind. "The input ended" (`is_incomplete`, retry with more data) is a
  different kind from "the data is malformed". Overrunning a frame is
  always malformed, even when the frame ends where the input does.

### Documents

`Entry::open` reads the root and returns a `Document`.

- `object(id)` reads an object the first time it is asked for, which
  gives lazy access. `resolve_all()` reads everything reachable.
- `same(a, b)` tells whether two references name one object.
- `decode` is `open`, then expanding every reference into its object.
  Shared objects are copied, and a cycle is an error that points to
  documents.

### Encoding: automatic layout resolution

Fields are written in order. When a value is not known yet, exactly
one of these rules applies:

1. **Measure.** The size of a later field is found by encoding that
   field on its own, or directly from its value when it is bytes or
   text. So `size = sizeof(body) + 8` before `body` needs no
   placeholder.
2. **Backpatch.** A computed value that truly depends on later layout
   (an offset, a checksum over later bytes) is reserved at its fixed
   width and filled in afterwards. Patches are applied until none
   remains; a dependency cycle is reported by field name.
3. **Allocate.** A positioned field whose position cannot be evaluated
   yet, and every referenced object, is appended to its space. Its
   position or reference is then computed from where it landed.
4. **Verify later.** A size, count, or position that depended on a
   backpatched value is checked after patching. Search expressions
   such as `rfind` are evaluated against the finished output, just as
   a decoder would see it.

Every write is recorded bit by bit. Two writes to the same bits must
agree, which is what makes overlays safe and catches conflicting
layouts. A computed value given in the input must equal the computed
one; the encoder never overrides a given value silently.

### Structural mutation

Edit a document's root (`set_root`) and call `encode_document`:

- References to one object stay shared, and cycles are kept.
- Objects that were read from the input go back to their old address
  if they still fit there.
- An object that grew, or a new object, is placed after them. Every
  reference to it, every size, and every count is recomputed.

`encode_document_over(original, doc)` also keeps the bytes the schema
does not describe (free space, unmodelled image data).

## 5. Validation

| Format | Producer → independent reader | Checked |
|---|---|---|
| ELF 64-bit LE, 32-bit BE | gcc, hand-built → `readelf` | header, all sections and names, segments; exact round-trip (the 64-bit file over the original, as its padding between sections is unmodelled) |
| ZIP | `zipfile` → `zipfile` | directory, CRC-32 of inflated data, corruption detection; exact round-trip; rebuilt by allocation |
| PCAPNG | `dpkt` → `dpkt` | link type, snap length, every packet and timestamp; exact round-trip |
| TIFF | Pillow → Pillow | IFD entries and values, chain end; exact round-trip over the file |
| MP4 | ffmpeg → ffprobe | box tree, durations including edit-list priming, sample counts; exact round-trip |
| SQLite | sqlite3 → sqlite3 | header, schema table, all 300 rows of a multi-level b-tree; exact round-trip over the file |

`formats/fixtures/generate.py` regenerates every fixture and its
expected values.

## 6. Decisions

- **One engine.** Bindings convert values and never reimplement
  layout. The Python package's existing interpreter is still the
  engine behind `BinaryModel` today; section 7 explains the migration.
- **No host callbacks in schemas.** Expressions are a small, typed
  language. Arbitrary callbacks would make a schema unportable and its
  dependencies unknowable to the compiler.
- **Positioned data does not move the cursor**, and what a decode
  consumed is the furthest byte any read reached. This keeps
  sequential layout and positioned data independent.
- **Absent and null are values (`None`), and "not given" is
  different.** The encoder distinguishes a field given as none from a
  field left out.
- **Integer division floors**, and the remainder takes the divisor's
  sign, in every language.
- **Spans are metadata**: they never make two schemas unequal.

## 7. Not done yet

These are stated plainly so the documentation matches the code.

- **Python front end.** `binal._native.Format` exposes the runtime.
  `BinaryModel` still runs on the original Python interpreter.
  - **Plan:** lower `BinaryModel` declarations to the schema and run
    them on the Rust engine, replacing the interpreter, with
    differential tests against it during the transition.
  - **API changes this requires:**
    - typed expressions replace callables and the `depends_on` hint;
    - `When(field, equals=)` / `When(callable)`,
      `Array(count=, count_prefix=)`, and the overloaded `Offset`
      become single-purpose markers;
    - the `encoding=` duplicated across frame markers moves to the
      string type;
    - `NullTerminated` folds into `Terminated`;
    - `Checksum` takes a named algorithm and requires its fields;
    - `BinaryReader` and `BinaryWriter` stop inheriting internal
      classes.
- **Python documents.** The binding expands references; `open` and
  documents are not exposed to Python yet.
- **Formats the runtime lacks:** 8-bit, x87, and binary128 floats,
  and BID/DPD decimals. The Python package has these as codecs. Text
  encodings are limited to UTF-8/16/32, ASCII, and Latin-1.
- **Scattered data.** A space assembled from several regions (SQLite
  overflow pages, FAT cluster chains) needs a gather primitive. SQLite
  index b-trees are not modelled; checks reject them rather than
  misread them.
- **Preferred addresses in nested spaces.** On re-encoding, objects
  are matched to their old addresses by position in the space they
  were read from. That is exact for the root space and for spaces
  written in the same order they were read.
- **Performance work.** There is no fused fast path, no batch API, and
  no Python value builder that skips intermediate values yet.
  Benchmarks (criterion and Python) should come before any
  optimization.
- **Code generation** for other languages from the schema (it is
  already language-independent JSON). Fuzzing (`cargo-fuzz` targets on
  each format schema) and a Rust CI job are also still to do.
