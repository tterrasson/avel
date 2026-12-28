#!/bin/sh
# Lints and tests the Python exporter against its lockfile.
set -eu

cd "$(dirname "$0")/.."
. scripts/release-lib.sh

cd python/avel-export
uv sync --locked
run_parallel \
  "uv run --no-sync ruff check ." \
  "uv run --no-sync ruff format --check ." \
  "uv run --no-sync pytest"
