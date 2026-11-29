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
| Python front end | `binal._internal.lower`, `.runtime` | Lowers each `BinaryModel` class to the schema once, and runs it on `binal._native`. |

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
| `either(A, B, …)` | The first alternative that reads; on encode, the one the value's type names. |
| `space(codec) T` | The region's bytes, optionally transformed (`deflate`, `zlib`, `reverse`), form a new **address space**. |
| `space(codec) T gather(…)` | A space whose bytes are stored in scattered **pieces**: earlier bytes fields and chains of references. |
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
apply to the fields after them and to the types those fields contain;
`let name = e`, a named value computed from earlier fields with no
bytes; and `seek e`, which moves the cursor to an absolute position.

**Expressions** are pure and typed. They cover arithmetic (floor
division), comparisons, and `? :`, plus layout facts (`sizeof`,
`offsetof`, `bytesof`, `start`, `here`, `index`, `input_size`),
integrity (`crc8` … `crc64`, `adler32`), transforms (`inflate`,
`zeros`, `rfind`, `octal`), and `min`/`max`. An expression that decides *how to read* a field sees only
earlier fields. Computed values and checks may read any field, because
they run once the struct is complete.

### The two structural primitives

The first six real formats in `formats/` showed exactly where the scalar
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
  space, aligned to `align` and to whole `unit`s from `base`. The
  storage integer is backpatched once the object is placed.
- **Identity is not equality.** Two equal values are two objects
  unless the reference says `intern`; then equal objects of one type
  in one space are stored once (string tables). References to one
  object read from a document stay one object.

`unit` handles page- and block-numbered formats (SQLite pages, FAT
clusters, ext2 blocks). `in s` with `s` a `space bytes` field gives
pools: a string table is just references allocated into one.

**Gathered spaces.** `space(codec) T gather(local, follow(next_ref,
content, next, chunk))` reads a space from pieces: earlier bytes
fields, then a chain of referenced objects, each contributing its
`content` field and pointing to the `next`. On encode, the encoded
space is distributed over the pieces, `chunk` bytes per link, building
the chain as needed; an unchanged chain keeps its objects. SQLite
overflow pages are this.

**Spaces have stable identity.** A space is identified by its owner
(the root or an object) and the value path to the field that holds it,
not by the order in which it was read. Re-encoding matches each space
to the one it came from, however the encoder orders its work.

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
| Scattered storage, chained blocks | `space T gather(field, follow(ref, content, next, chunk))` | SQLite overflow pages |
| Untagged alternatives | `either(A, B)` | `either_decodes_the_first_alternative…` |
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
  documents. The expansion moves objects rather than copying them, so
  it costs no more than reading the document.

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

Edit a document (`set_root`, `set_object`) and call
`encode_document`. Re-encoding is lossless:

- Every space, the input included, is written over its original
  contents, so bytes the schema does not describe (free space, padding,
  unmodelled image data) are kept.
- References to one object stay shared, and cycles are kept.
- Objects and positioned fields go back to the address they were read
  from while they still fit there. An object that grew, or a new
  object, is placed after them, and every reference to it, every size,
  and every count is recomputed.
- An unchanged compressed space keeps its original stored bytes, so a
  different compressor's output is not rewritten.

## 5. Validation

| Format | Producer → independent reader | Checked |
|---|---|---|
| ELF 64-bit LE, 32-bit BE | gcc, hand-built → `readelf` | header, all sections and names, segments; exact round-trip (the 64-bit file over the original, as its padding between sections is unmodelled) |
| ZIP | `zipfile` → `zipfile` | directory, CRC-32 of inflated data, corruption detection; exact round-trip; rebuilt by allocation |
| PCAPNG | `dpkt` → `dpkt` | link type, snap length, every packet and timestamp; exact round-trip |
| TIFF | Pillow → Pillow | IFD entries and values, chain end; exact round-trip over the file |
| MP4 | ffmpeg → ffprobe | box tree, durations including edit-list priming, sample counts; exact round-trip |
| SQLite | sqlite3 → sqlite3 | header, schema table, all 300 rows of a multi-level b-tree, every key of a multi-level index; exact round-trip over the file |
| PNG | Pillow → Pillow | header, text chunks, every chunk CRC; exact round-trip |
| GIF | Pillow → Pillow | screen size, frames, per-frame delays, loop count; exact round-trip |
| WAV | wave → wave | format chunk, samples; exact round-trip |
| tar | tarfile → tarfile | member names, modes, times, owners, contents; exact round-trip |
| gzip | gzip → gzip | header, name, content checked by CRC-32 and size; exact round-trip |

`formats/fixtures/generate.py` regenerates every fixture and its
expected values.

## 6. Performance

Measured on one machine; `cargo bench -p binal-core` and
`benchmarks/bench_encode.py` reproduce them.

| Engine (Rust, no binding) | Decode | Encode |
|---|---|---|
| 2-field record (`Packet`) | 0.57 µs | 0.70 µs |
| 256 × u16 array | 3.1 µs | 2.7 µs |
| ELF, 14 KB | 107 µs | 103 µs |
| SQLite table, 300 rows over 11 KB | 2.0 ms | 2.0 ms |

| Python `BinaryModel`, ops/s | Old Python engine decode / encode | Rust engine decode / encode |
|---|---|---|
| `packet` | 102k / 99k | 165k / 164k |
| `flat` (7 scalars) | 53k / 45k | 128k / 119k |
| `message` (nested, enum, UUID, list) | 5.5k / 4.0k | 8.8k / 8.3k |
| `samples` (256 × u16) | 96k / 34k | 87k / 33k |

Against `struct` (hand-written for each format, no validation) and
Construct, ops/s, from `benchmarks/bench_compare.py` (the three must
produce identical bytes before anything is timed):

| Scenario | struct enc / dec | Construct enc / dec | Binal enc / dec |
|---|---|---|---|
| `packet` | 7.3M / 6.3M | 233k / 222k | 228k / 251k |
| `flat` (7 scalars) | 8.9M / 12.8M | 151k / 158k | 169k / 192k |
| `points` (16 structs) | 646k / 904k | 21k / 22k | 13k / 15k |
| `samples` (256 × u16) | 410k / 571k | 12k / 13k | 39k / 95k |

Binal is on par with Construct for small records, 3-8x faster for
scalar arrays, and slower for arrays of structs, where every element
becomes a model instance. `struct` is 30-60x faster than either: it
interprets nothing and checks nothing.

What made the difference, found by profiling (callgrind):

- A value is 48 bytes: structs and enums are boxed, text is shared,
  and bytes share the input buffer.
- Arrays share their elements (`Arc<[Value]>`), so the encoder's
  frames and expressions that read fields do not copy them.
- Expressions are compiled once, into one closure per node, and
  resolve fields, members, and elements by reference.
- Arrays of whole-byte scalars are read and written in one pass.
- Expansion of references moves objects instead of copying them.
- Python validates a model whose checks are only per-field without its
  general walk, nested models included, and asks for field spans only
  to place an error.
- A decoded model whose every rule the decoder enforced is not
  validated again in Python.
- Field names cross the binding once per model, not once per element.
- Machine-word integers cross the binding directly.

The remaining cost per field is the interpreter itself (frames,
argument vectors, a 64-byte `Value`). A large `Value`, and expressions
evaluated by walking a tree, are where further gains are.

## 7. Decisions

- **One engine.** Bindings convert values and never reimplement
  layout. `BinaryModel` is lowered to the schema and runs on the Rust
  runtime; the Python interpreter is gone.
- **Host extensions are explicit.** Expressions are a small, typed
  language. A binding may add host functions, `host(n, args...)`, and
  host conversions, `host(n, storage)`; they are written as such in
  every form of the schema, `Schema::host_parts` lists them, and a
  schema without any is portable. A conversion only changes how a
  value is presented, so `binal.export_schema` can keep its storage
  type; a function changes what bytes mean, so export refuses it. The
  core never calls a host it was not given.
- **Schemas are versioned.** A schema states its format version, and a
  reader refuses a version it does not know.
- **Positioned data does not move the cursor**, and what a decode
  consumed is the furthest byte any read reached. This keeps
  sequential layout and positioned data independent.
- **Absent and null are values (`None`), and "not given" is
  different.** The encoder distinguishes a field given as none from a
  field left out.
- **Integer division floors**, and the remainder takes the divisor's
  sign, in every language.
- **Spans are metadata**: they never make two schemas unequal.

## 8. Not done yet

These are stated plainly so the documentation matches the code.


- **Formats the runtime lacks:** 8-bit, x87, and binary128 floats,
  BID/DPD decimals, and text encodings beyond UTF-8/16/32, ASCII, and
  Latin-1. Python models still use them, as host conversions.
- **SQLite invariants.** A database re-encoded after a row grew is
  exact by the schema, but sqlite3 rejects it: the page count, the
  freelist, and fragmentation are not modelled.
- **Code generation** for other languages from the schema (it is
  already language-independent JSON).
- **Coverage-guided fuzzing.** Property tests (`tests/properties.rs`)
  check scalar round trips and feed every format schema corrupted
  fixtures and arbitrary bytes; `cargo-fuzz` targets, which would
  search far more inputs, are still to do.
