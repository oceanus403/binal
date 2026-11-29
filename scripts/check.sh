#!/usr/bin/env bash
# Every check CI runs, stopping at the first failure. Run before a commit.
set -euo pipefail
cd "$(dirname "$0")/.."

cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked -q
uv sync --locked --reinstall-package binal -q
uv run ruff format --check
uv run ruff check
uv run pyright
uv run mypy src/binal
uv run pyrefly check src/binal
uv run ty check src/binal
uv run pytest -q
echo "all checks passed"
