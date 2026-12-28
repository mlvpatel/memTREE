#!/usr/bin/env bash
# PreToolUse(Write|Edit): block secrets from being written into memory stores
# (memory/ dir, *.db files, ~/.memtree). Patterns mirror src/memtree/redact.py —
# the runtime redactor is the authoritative guard; this hook is defense-in-depth.
#
# Case-insensitive (-i): secrets don't respect a naming convention (API_KEY=,
# Password:, etc. must all be caught, not just the lowercase form).
set -u
payload="$(cat)"

# Scope: only police writes that target a memory store. Other files (code, docs,
# tests that MENTION key formats) are none of this hook's business.
echo "$payload" | grep -Eiq '"file_path"[[:space:]]*:[[:space:]]*"[^"]*(/memory/|\.memtree/|\.db")' || exit 0

if echo "$payload" | grep -Eiq \
  -e 'sk-(ant-)?[A-Za-z0-9_-]{16,}' \
  -e 'sk_(live|test)_[A-Za-z0-9]{8,}' \
  -e '-----BEGIN [A-Z ]*PRIVATE KEY' \
  -e 'AKIA[0-9A-Z]{16}' \
  -e 'AIza[0-9A-Za-z_-]{35}' \
  -e 'gh[pousr]_[A-Za-z0-9]{20,}' \
  -e 'github_pat_[A-Za-z0-9_]{20,}' \
  -e 'xox[baprs]-[A-Za-z0-9-]{10,}' \
  -e 'bearer[[:space:]]+[A-Za-z0-9._-]{16,}' \
  -e '://[^:/[:space:]]+:[^@/[:space:]]+@' \
  -e '(password|passwd|pwd|secret|api[_-]?key|access[_-]?key|token).{0,3}[:=].{0,4}[A-Za-z0-9_/+.-]{4,}'; then
  echo "memTREE: refusing to write an apparent secret into a memory store. Redact first." >&2
  exit 2   # block
fi
exit 0
