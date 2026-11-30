# Roadmap

Binal describes a binary format once, as a portable schema, and runs it
with one engine everywhere. This roadmap lists planned work by area.
Items are not commitments to a release date; priorities follow
correctness first, then completeness, then performance.

## Formats

- **SQLite invariants.** Model the page count, freelist, and
  fragmentation counters so edited databases remain valid to SQLite.

## Interoperability

- **Bindings for additional languages**, built on the portable schema
  and the Rust runtime.
- **Code generation** of typed readers and writers from portable
  schemas.
- **Schema evolution.** Versioned schemas with explicit, checked
  migrations between versions.

## Quality

- **Cross-language conformance suite.** Shared fixtures and expected
  values that every binding must pass.
