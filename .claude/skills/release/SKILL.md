---
name: release
description: Cut a memTREE release — checks, bench, version bump, CHANGELOG, Docker image, annotated tag. Stops before pushing.
argument-hint: <version, e.g. 0.2.0>
disable-model-invocation: true
allowed-tools: Bash(uv run:*), Bash(uv lock:*), Bash(git status:*), Bash(git fetch:*), Bash(git log:*), Bash(git diff:*), Bash(git tag:*), Bash(git add:*), Bash(git commit:*), Bash(grep:*), Bash(docker build:*), Read, Edit
---
# /release $ARGUMENTS

Stop at the first failure and report it; never skip a step silently.

## 0. Preconditions
- `$ARGUMENTS` is `X.Y.Z`, higher than the latest tag (`git tag -l 'v*' --sort=-v:refname | head -1`).
  Empty → propose the next patch/minor from that tag and the CHANGELOG, and ask.
- Tag `vX.Y.Z` does not exist yet.
- On `main`, working tree clean, and `git fetch origin main` shows main is not behind `origin/main`.
- CHANGELOG `## Unreleased` has entries. Empty → stop: nothing to release.

## 1. Checks (offline)
`uv run ruff check src tests && uv run mypy src && uv run pytest -q`

## 2. Bench (offline)
`uv run python scripts/bench.py` → show recall@k, refusal-acc and p50/p95 latency as a table.
The repo defines **no numeric targets**: ask the user to accept the numbers before going on.
Note the stub embedder is weak by design; offer `MEMTREE_EMBED=nomic` (Ollama) for representative recall.

## 3. Version bump — all four sites
- `pyproject.toml` → `version = "X.Y.Z"`
- `src/memtree/__init__.py` → `__version__ = "X.Y.Z"`
- `src/memtree/mcp_server.py` → `serverInfo` `"version": "X.Y.Z"` (hardcoded)
- `uv.lock` → `uv lock --offline` (plain `uv lock` only if offline fails)

Then `grep -rn '"<old version>"' pyproject.toml uv.lock src/memtree` must show nothing for memtree.

## 4. CHANGELOG + progress
- CHANGELOG: rename `## Unreleased` to `## X.Y.Z — YYYY-MM-DD` (today); add an empty `## Unreleased` above it.
  Do not reword the entries.
- `memory/progress.md`: append `- YYYY-MM-DD — **vX.Y.Z released:** <one line summarising the changelog>`.

## 5. Docker image + compose template
- Render the compose file into a throwaway home (never `~/.memtree`):
  `MEMTREE_HOME="$(mktemp -d)" uv run memtree up --project release-check --no-run`
  then `docker compose -f <rendered path> config -q` must pass.
- `docker build -t memtree:X.Y.Z -f docker/Dockerfile .` — this pulls `python:3.12-slim` and the build
  backend from the network; say so first. Docker daemon not running → report and ask whether to skip.

## 6. Commit + tag (local only)
- Re-run step 1 (the bump touched src/).
- `git add pyproject.toml uv.lock src/memtree/__init__.py src/memtree/mcp_server.py CHANGELOG.md memory/progress.md`
- `git commit -m "chore: release vX.Y.Z"`
- `git tag -a vX.Y.Z -m "memTREE vX.Y.Z"`

## 7. Stop before pushing
Summarise: version, checks, bench table, image tag, commit and tag ids. Then **ask** before running
`git push origin main` and `git push origin vX.Y.Z`. If main is protected, offer a release PR instead.
