#!/bin/sh
# Checks, builds and publishes avel-export to PyPI. Set UV_PUBLISH_TOKEN to a PyPI token.
# Usage: publish-pypi.sh [--dry-run]
set -eu

cd "$(dirname "$0")/.."
. scripts/release-lib.sh

dry_run=""
case $# in
  0) ;;
  1)
    case "$1" in
      --dry-run) dry_run=--dry-run ;;
      *) fail "unknown argument: $1" ;;
    esac
    ;;
  *) fail "expected at most one argument (--dry-run)" ;;
esac

if [ -z "$dry_run" ]; then
  require_released_commit
  [ -n "${UV_PUBLISH_TOKEN-}" ] || fail "UV_PUBLISH_TOKEN is not set"
fi

sh scripts/check-pypi.sh

cd python/avel-export
rm -rf dist
# --no-sources builds as pip would, without this repository's uv-only settings.
uv build --no-sources
# Import the wheel itself: the tests run against the source tree.
uv run --isolated --no-project --with dist/*.whl python -c "import avel_export"

[ -z "$dry_run" ] || exit 0
uv publish
