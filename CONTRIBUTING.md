# Contributing

## Commit Conventions

This project follows Atomic Commit and Conventional Commits.

- One commit is one logical change. A commit must be revertable and reviewable on its own.
- Commit messages use the form `<type>(<scope>): <description>`, for example `feat(model): add tagged unions`.
- Types: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `revert`.
- Use the imperative mood, lowercase first letter, no trailing period, and at most 72 characters for the subject.
- Breaking changes use `!` after the type/scope or a `BREAKING CHANGE:` footer.

## Development

The package includes a Rust extension, so Rust 1.88 or newer is needed
(`uv sync` builds it with maturin).

```bash
uv sync --locked
scripts/check.sh   # every check CI runs, stopping at the first failure
uv build
```

Benchmarks: `cargo bench -p binal-core` (the engine) and
`uv run --with construct python benchmarks/bench_compare.py` (against
`struct` and Construct).

Fuzzing needs nightly Rust and
[cargo-fuzz](https://github.com/rust-fuzz/cargo-fuzz): `cargo +nightly fuzz run schema`
compiles and runs any schema, and `cargo +nightly fuzz run formats` reads
any bytes as each format in `formats/`.

## Releases

Releases are tag-based and use only `0.x.y` versions in this phase. Create a tag such as `v0.1.0` and push it; the `release.yml` workflow builds the distribution and publishes it to PyPI via Trusted Publishing (OIDC, environment `pypi`). No persistent PyPI API tokens are used.
