---
description: Run the offline test suite + type-check + lint.
allowed-tools: Bash
---
# /test
`uv run ruff check . && uv run mypy . && uv run pytest -q` — all offline.
