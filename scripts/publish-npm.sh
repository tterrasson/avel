#!/bin/sh
# Checks, then publishes the npm packages whose version is not on the registry yet.
# Usage: publish-npm.sh [--dry-run]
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
  npm whoami >/dev/null || fail "not logged in to npm: run npm login"
fi

err=$(mktemp)
trap 'rm -f "$err"' EXIT

pending=""
for package in runtime tokenizer; do
  spec=$(cd "packages/$package" && node -p 'const p = require("./package.json"); `${p.name}@${p.version}`')
  if version=$(npm view "$spec" version 2>"$err"); then
    if [ -n "$version" ]; then
      echo "$spec is already published, skipping"
    else
      pending="$pending $package"
    fi
  else
    case "$(cat "$err")" in
      *E404*) pending="$pending $package" ;;
      *)
        cat "$err" >&2
        fail "failed to query npm for $spec"
        ;;
    esac
  fi
done
[ -n "$pending" ] || fail "nothing to publish: bump a version first"

sh scripts/check-npm.sh

for package in $pending; do
  # The checks ran above: --ignore-scripts keeps prepublishOnly from repeating them.
  (cd "packages/$package" && npm publish --ignore-scripts ${dry_run:+"$dry_run"})
done
