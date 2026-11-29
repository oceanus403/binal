# Roadmap

Binal describes a binary format once, as a portable schema, and runs it
with one engine everywhere. This roadmap lists planned work by area.
Items are not commitments to a release date; priorities follow
correctness first, then completeness, then performance.

## Modeling

- **Scattered storage in Python models.** Expose gathered spaces
  (`space T gather(...)`) as a model marker, for formats whose records
  continue in chained blocks (SQLite overflow pages, FAT cluster chains).
- **Untagged alternatives in Python models.** Expose `either(A, B)`
  explicitly, alongside tagged unions.
- **References to non-model values.** Allow `Ref` to target bytes,
  strings, and arrays directly, without a wrapper model.
- **Data-dependent byte order in models.** Select a model's byte order
  from a field, as TIFF and ELF require.
- **Schema parameters in Python.** Typed parameters for nested models,
  replacing context fields where a value only flows from parent to child.

## Formats

- **SQLite invariants.** Model the page count, freelist, and
  fragmentation counters so edited databases remain valid to SQLite.
- **SQLite index b-trees.**
- **Additional validation formats.** PNG, GIF, WAV, tar, and gzip, each
  checked against an independent reader.

## Runtime and performance

- **Compact values.** Reduce the size of the engine's value
  representation to lower per-field cost.
- **Compiled expressions.** Evaluate expressions without walking a
  tree at runtime.
- **Arrays of records.** Build Python model instances for record arrays
  in one pass, closing the gap with hand-written parsers.
- **Batch APIs.** Decode and encode sequences of records in a single
  call.

## Interoperability

- **Bindings for additional languages**, built on the portable schema
  and the Rust runtime.
- **Code generation** of typed readers and writers from portable
  schemas.
- **Schema evolution.** Versioned schemas with explicit, checked
  migrations between versions.

## Tooling

- **Schema diagnostics.** Explain a decode failure against the schema:
  the field, the bytes read, and the rule that failed.
- **Layout inspection.** Render where every field and object of a file
  lies, including allocated objects and address spaces.
- **Editor support** for `.binal` schemas: syntax highlighting and
  diagnostics.

## Quality

- **Coverage-guided fuzzing** of every format schema and of the schema
  parser.
- **Cross-language conformance suite.** Shared fixtures and expected
  values that every binding must pass.
- **Performance regression tracking** in continuous integration.
