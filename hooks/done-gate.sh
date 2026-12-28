#!/usr/bin/env bash
# Stop: CLAUDE.md "Done" gate. When src/ or tests/ changed, a turn may not end
# with ruff, mypy or pytest red (~4s). Exit 2 hands the failures back to Claude.
# stop_hook_active = Claude is already retrying for this gate: let go, no loops.
# Only looks at uncommitted changes: code committed during the turn is CI's job.
command -v jq >/dev/null || exit 0 # cannot tell a retry from a first try
[ "$(jq -r '.stop_hook_active // false')" = "true" ] && exit 0
cd "${CLAUDE_PROJECT_DIR:-.}" || exit 0
git diff --quiet HEAD -- src tests && [ -z "$(git ls-files -o --exclude-standard src tests)" ] && exit 0
run() { uv run --frozen --offline "$@"; } # never reach PyPI or rewrite uv.lock from a hook
out="$( { run ruff check src tests && run mypy src && run pytest -q; } 2>&1 )" && exit 0
{
  echo 'memTREE done gate: checks failed (CLAUDE.md "Done" = ruff + mypy + pytest pass).'
  printf '%s\n' "$out" | tail -40
} >&2
exit 2
