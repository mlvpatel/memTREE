# Code style

- Python 3.12; manage with **uv** (`uv add`, `uv run`, `uv sync`). Pin nothing you don't need.
- **stdlib-first.** Approved deps: `sqlite-vec`, `fastembed` (optional), `numpy` (only if needed). New heavy dep → justify in memory/decisions.md.
- Full type hints; `ruff` (format + lint) and `mypy` clean before commit.
- Small pure functions; no global state; explicit config objects.
- No network calls in library code paths except the LLM/embedding client behind the gateway.
