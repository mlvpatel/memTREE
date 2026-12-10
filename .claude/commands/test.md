---
description: Run the offline test suite + type-check + lint.
allowed-tools: Bash
---
# /test
`uv run ruff check src tests && uv run mypy src && uv run pytest -q` — all offline (same as CI).
