#!/usr/bin/env bash
# PostToolUse(Write|Edit): format Python with ruff if available.
command -v ruff >/dev/null 2>&1 && ruff format . >/dev/null 2>&1 || true
exit 0
