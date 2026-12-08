#!/usr/bin/env bash
# PreToolUse(Bash): ask before what cannot be taken back: `memtree purge` (no
# supersede), deleting a memory store, or a git push. `uv`, `python3` and `git`
# are allow-listed in settings.json, so without this they run with no prompt.
#
# Best effort: it reads the command's text, so it stops accidents, not a purge
# hidden in a script or disguised on purpose. The real controls are purge's
# `--yes`, purge never being an MCP tool, and the tombstone it leaves in history.
# A command that only mentions one of these may prompt too; that is harmless.
# If jq is missing it does nothing: asking about every command would be worse.

raw="$(jq -r '(.tool_input.command // "") | gsub("\\\\\\n"; " ")')" # join continued lines
cmd="$(printf '%s' "$raw" | tr -d "\"'\\\\")"                       # `"purge"`, `pur\ge`
words="$(printf '%s' "$raw" | sed -E "s/\"[^\"]*\"|'[^']*'/Q/g")"   # a quoted argument is one word

has() { printf '%s\n' "${2-$cmd}" | grep -Eq -e "$1"; } # has PATTERN [TEXT]
start='(^|[[:space:]/;&|(])'                             # where a program name can begin
end='([^[:alnum:]_-]|$)'
python="${start}python[0-9.]*[[:space:]]"

purges() {
  has "${start}memtree(\.cli)?[[:space:]]+purge$end" && return 0
  has "(^|[^[:alnum:]_-])purge$end" && has "--yes$end" && return 0 # the CLI needs --yes to delete
  has "$python" && has '\.purge\('
}

deletes_store() {
  has '\.db|\.memtree|MEMTREE_HOME' || return 1
  has "${start}rm([[:space:]]|\$)" && return 0
  has "[[:space:]]-delete$end" && return 0 # find
  has "$python" && has '(rmtree|unlink|remove)\('
}

pushes() {
  has "${start}git([[:space:]]+(-[Cc][[:space:]]+[^[:space:]]+|-[^[:space:]]+))*[[:space:]]+(subtree[[:space:]]+)?push([[:space:];&|)]|\$)" "$words"
}

if purges; then
  why="memtree purge removes a memory for good"
elif deletes_store; then
  why="this may delete a memory store"
elif pushes; then
  why="this publishes commits to the remote"
else
  exit 0
fi
jq -n --arg why "memTREE: $why" '{hookSpecificOutput:
  {hookEventName: "PreToolUse", permissionDecision: "ask", permissionDecisionReason: $why}}'
