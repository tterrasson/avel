#!/bin/sh
# Rebuilds the npm packages from source and runs every check that covers them.
set -eu

cd "$(dirname "$0")/.."
. scripts/release-lib.sh

bun install --frozen-lockfile
bun run build
run_parallel \
  "cargo fmt --all --check" \
  "cargo clippy --locked --workspace --all-targets --all-features -- -D warnings && cargo test --locked --workspace --all-features" \
  "bun run format:check" \
  "bun run typecheck" \
  "bun run test" \
  "bun run test:browser"
