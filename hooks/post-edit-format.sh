#!/usr/bin/env bash
# PostToolUse(Write|Edit): format + lint the Python file just edited, if it is in
# this repo. ruff lives in the uv env (not on PATH), and formatting the whole repo
# would drag unrelated files into the diff. Exit 2 hands lint errors back to Claude.
# --frozen --offline: a hook must never reach PyPI or rewrite uv.lock by itself.
root="${CLAUDE_PROJECT_DIR:-$PWD}"
f="$(jq -r '.tool_input.file_path // empty')"
case "$f" in "$root"/*.py) ;; *) exit 0 ;; esac
cd "$root" || exit 0
ruff() { uv run --quiet --frozen --offline ruff "$@"; }
ruff format -- "$f" >/dev/null 2>&1
ruff check --quiet -- "$f" >&2 || exit 2
exit 0
