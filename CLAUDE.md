# memTREE

Local-first, **per-project-isolated**, **cross-LLM** long-term memory. One SQLite file per
project = physical isolation. DB runs in **WAL mode** (concurrent CLI + MCP host) — run
`memtree checkpoint --project X` before copying the `.db` file, or recent writes can live only
in `<project>.db-wal` and get missed. Retrieval works with **zero LLM**; an optional small local
model reconciles facts. Loaded every session — keep this file < 200 lines.

## What we're building
A thin, owned memory core (not a fork of mem0/mempalace — we borrow their best parts).
Surfaces as an **MCP server + CLI** so any harness (Claude Code, Cursor, Codex, Antigravity)
and any LLM can use it.

## Tech stack (decided — see memory/decisions.md)
- **Python 3.12 + `uv`** (std-lib-first; **zero runtime deps** in the core — heavy backends are opt-in extras)
- **Store:** SQLite + **FTS5** — one `<project>.db` per project. v0.1 uses **pure-Python exact cosine** over float32 BLOBs. The optional `vec` extra (sqlite-vec ANN) is **not wired in v0.1**.
- **Embeddings:** profile-driven. **accuracy-max** (default) = `bge-m3` via FlagEmbedding; **lean** = `bge-small` via fastembed or `nomic` via Ollama. Any missing backend **falls back to the offline stub with a warning** (set `MEMTREE_STRICT_EMBED=1` to hard-fail instead — the air-gap default).
- **Reranker:** `bge-reranker-v2-m3` cross-encoder (accuracy-max ON, lean OFF). Missing ⇒ fused order with a warning (`stats` shows `reranker: null`); the stub runs only with `MEMTREE_RERANK=stub`.
- **LLM (optional):** SDK-free gateway → any provider (Claude/Gemini/GLM/Qwen/DeepSeek/Kimi/Ollama); `MEMTREE_LLM` unset ⇒ retrieval-only. Non-local endpoints require `MEMTREE_ALLOW_HOSTS`.
- **Prompt format:** **TOON** for ≥2 uniform retrieved rows (else minified JSON).
- **Retrieval:** over-fetch (vector + FTS5 BM25) → convex fuse (semantic + lexical + **KG boost as a fuse channel**) → grounding-threshold **refusal** → optional cross-encoder rerank → verbatim + citations → TOON. **Never calls an LLM.**

## Hard rules (non-negotiable) — full enforced list: [rules/RULES.md](rules/RULES.md) (25 invariants)
1. **Local-first.** No cloud egress by default. **No telemetry, ever.** External endpoints only when explicitly configured; warn before sending memory off-machine.
2. **Per-project isolation is physical** — one DB file / one Docker volume per project. Never a shared collection with tags.
3. **Supersede, don't overwrite.** Facts carry `valid_from`/`invalid_at`; a contradiction invalidates the old and adds the new — keep both. Hard removal exists only as `memtree purge --yes` (audited, CLI-only, never an MCP tool) for content that must not survive.
4. **Retrieval must work with zero LLM.** The LLM is optional (reconciliation/rerank only).
5. **Never write secrets to memory** — redact credentials before persist (see hooks/block-sensitive-writes.sh). Names/emails are **not** redacted (legitimate memory). `MEMTREE_PROJECTS` allowlists which DBs stdio MCP may open.
6. **Embedding dim is lock-in** — store `model` + `dim` in metadata; detect on change.

## Conventions
- All Python via **`uv run` / `uv sync`**; format+lint with **ruff**; type-check with **mypy**; test with **pytest** (offline — no network in tests).
- **Conventional commits**, atomic. Branch off main for features.
- Keep deps minimal; prefer stdlib. New heavy dep → justify in memory/decisions.md.

## Working rules
Adapted from [multica-ai/andrej-karpathy-skills](https://github.com/multica-ai/andrej-karpathy-skills) (based on Andrej Karpathy's notes on LLM coding mistakes).
Precedence on conflict: rules/RULES.md → this file → ponytail plugin → global ~/.claude rules.

1. **Think first.** State assumptions before coding. Unclear request → ask one precise question.
   Asked for a recommendation → give one decision with reasons, not a list of options.
2. **Simplicity** is handled by the ponytail plugin. Never remove validation, redaction,
   transactions, or network checks just to save lines.
3. **Small, focused changes.** Every changed line must come from the request; match existing style.
   Point out unrelated problems instead of fixing them; only remove code your change made unused.
4. **Verify against a goal.** Bug → failing test first. Feature → tests for the new behavior.
   Refactor → tests pass before and after. Done = `uv run pytest`, `uv run ruff check src tests`,
   and `uv run mypy src` all pass.
5. **Decisions** go in memory/decisions.md; no separate PRD/architecture/task-list files per feature.

## Project map
`rules/` on-demand rule modules · `.claude/commands/` slash commands · `.claude/skills/` auto-triggered how-tos ·
`.claude/agents/` isolated-context subagents · `hooks/` deterministic enforcement · `.mcp.json` memtree MCP for this repo · `memory/` cross-session context ·
`workflows/` multi-step blueprints. Full design: `runs/best-memory-plan.md` (in the Skill Forge repo).

## Safety boundaries
On-prem/local by design. Do not add a cloud vector store, cloud LLM default, or any telemetry.
Do not commit per-project `.db` files or `.env`.
