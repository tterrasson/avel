# Shared by the check and publish scripts. Source it from the repository root.

fail() {
  echo "error: $*" >&2
  exit 1
}

# Published files must be traceable to a commit on origin/main.
require_released_commit() {
  dirty=$(git status --porcelain)
  [ -z "$dirty" ] || fail "the working tree is not clean"
  git fetch --quiet origin main
  head=$(git rev-parse --verify HEAD)
  origin_main=$(git rev-parse --verify refs/remotes/origin/main)
  [ "$head" = "$origin_main" ] ||
    fail "HEAD is not origin/main: push or pull first"
}

# Runs each argument as a shell command, all at once. Prints the output of those that
# fail, and returns non-zero if any did.
run_parallel() (
  logs=$(mktemp -d)
  pids=""
  trap 'rm -rf "$logs"' EXIT
  trap '[ -z "$pids" ] || kill $pids 2>/dev/null || true; rm -rf "$logs"; exit 130' INT
  trap '[ -z "$pids" ] || kill $pids 2>/dev/null || true; rm -rf "$logs"; exit 143' TERM
  index=0
  for command in "$@"; do
    index=$((index + 1))
    sh -c "$command" >"$logs/$index" 2>&1 </dev/null &
    pids="$pids $!"
  done
  status=0
  for pid in $pids; do
    if wait "$pid"; then
      echo "ok      $1"
    else
      status=1
      echo "FAILED  $1"
      cat "$logs/$((index - $# + 1))"
    fi
    shift
  done
  exit "$status"
)
