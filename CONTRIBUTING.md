# Contributing

## Commit Conventions

This project follows Atomic Commit and Conventional Commits.

- One commit is one logical change. A commit must be revertable and reviewable on its own.
- Commit messages use the form `<type>(<scope>): <description>`, for example `feat(model): add tagged unions`.
- Types: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `revert`.
- Use the imperative mood, lowercase first letter, no trailing period, and at most 72 characters for the subject.
- Breaking changes use `!` after the type/scope or a `BREAKING CHANGE:` footer.

## Development

```bash
uv sync --locked
uv run ruff format
uv run ruff check
uv run pyright
uv run pytest
uv run pytest --cov=binal
uv build
```

## Releases

Releases are tag-based and use only `0.x.y` versions in this phase. Create a tag such as `v0.1.0` and push it; the `release.yml` workflow builds the distribution and publishes it to PyPI via Trusted Publishing (OIDC, environment `pypi`). No persistent PyPI API tokens are used.
