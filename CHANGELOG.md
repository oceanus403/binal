# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
