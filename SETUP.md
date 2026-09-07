# memTREE — setup & daily use

Local-first, per-project, cross-LLM memory. No cloud, no telemetry. One `<project>.db`
per project under `~/.memtree/`.

## 1. Install

```bash
cd ~/.mahtools/memTREE          # example local path; clone is memTHREE, product is memTREE
uv sync                 # core only (stub embedder — offline, keyword-ish)
uv sync --extra flag    # accuracy-max: bge-m3 + bge-reranker-v2-m3 (real semantics)  ← recommended
# alternatives:
#   uv sync --extra fast   # bge-small via fastembed (lighter, ONNX, no torch)
#   ollama pull nomic-embed-text  + set MEMTREE_EMBED=nomic
```

Profiles (env `MEMTREE_PROFILE`): `accuracy-max` (default; bge-m3 + rerank) or `lean`
(bge-small, rerank off). Override the model directly with `MEMTREE_EMBED=bge-m3|bge-small|nomic|stub`.
A missing backend falls back to the offline stub with a warning (set `MEMTREE_STRICT_EMBED=1`
to hard-fail instead — use this on air-gapped machines). HuggingFace backends set
`HF_HUB_DISABLE_TELEMETRY=1` if unset, and warn that weights may download unless cached.

> **One DB, one embedder.** A project's DB locks to the `(model, dim)` it was first written
> with. If you started on `stub` and switch to `bge-m3`, run `memtree reembed --project X`
> to migrate; otherwise you'll hit an identity-mismatch error.

## 2. CLI quick reference

```bash
BIN=~/.mahtools/memTREE/.venv/bin/memtree     # or `uv run --directory ~/.mahtools/memTREE memtree`

$BIN add     --project myapp "I decided to use Postgres for the billing service" --source adr
$BIN search  --project myapp "what database did we pick for billing"
$BIN fact    --project myapp --subject billing --predicate uses_db --object Postgres
$BIN recall  --project myapp --subject billing            # current facts
$BIN recall  --project myapp --subject billing --at 1700000000   # as-of a past time
$BIN timeline --project myapp --subject billing           # full history (superseded kept)
$BIN forget  --project myapp <memory-id>                  # soft-invalidate (never deleted)
$BIN stats   --project myapp
$BIN checkpoint --project myapp                           # flush WAL before copying the .db
$BIN reembed --project myapp                              # migrate to the configured embedder
```

Every command requires `--project`. Retrieval refuses ("no memory") rather than guessing
when nothing clears the grounding threshold.

## 3. Wire into your LLM tools (MCP)

memTREE speaks MCP over stdio via `memtree mcp`. Each tool takes an explicit `project`,
so one server serves all projects. Command (absolute, no `uv` needed):

```
/Users/mlvpatel/.mahtools/memTREE/.venv/bin/memtree mcp
```

**Claude Desktop** — `~/Library/Application Support/Claude/claude_desktop_config.json`:
```json
{
  "mcpServers": {
    "memtree": {
      "command": "/Users/mlvpatel/.mahtools/memTREE/.venv/bin/memtree",
      "args": ["mcp"]
    }
  }
}
```

**Claude Code** (CLI):
```bash
claude mcp add memtree -s user -- /Users/mlvpatel/.mahtools/memTREE/.venv/bin/memtree mcp
```

**Cursor** — `~/.cursor/mcp.json` (same `mcpServers` block as Claude Desktop).

**Codex** — `~/.codex/config.toml`:
```toml
[mcp_servers.memtree]
command = "/Users/mlvpatel/.mahtools/memTREE/.venv/bin/memtree"
args = ["mcp"]
startup_timeout_sec = 120
```

**VS Code** (Copilot agent) — `~/Library/Application Support/Code/User/mcp.json`:
```json
{ "servers": { "memtree": { "type": "stdio",
  "command": "/Users/mlvpatel/.mahtools/memTREE/.venv/bin/memtree", "args": ["mcp"] } } }
```

**Antigravity** — MCP config path isn't officially documented (VS Code fork). A best-effort
`~/Library/Application Support/Antigravity/User/mcp.json` is written with both the `servers`
and `mcpServers` shapes; if Antigravity doesn't pick it up, add the server via its in-app
MCP/plugins settings using the same `command` + `args` as above.

Tools exposed: `memory_add`, `memory_search`, `memory_get`, `memory_forget`,
`memory_reconcile`, `memory_fact`, `memory_recall`, `memory_timeline`, `memory_stats`,
`memory_checkpoint`, `memory_reembed`.

**Confused-deputy note:** stdio MCP can open any project under `MEMTREE_HOME` unless
you set `MEMTREE_PROJECTS` (comma-separated allowlist). If that env is set, unknown
`project` arguments are rejected. Unset keeps the single-trusted-operator model.

## 3b. Make agents use it automatically

MCP gives an agent the *ability* to read/write memory — it won't do so unless told.
Drop [`templates/memory-policy.md`](templates/memory-policy.md) into each project's agent
rules (CLAUDE.md / AGENTS.md / `.cursor/rules` / `.github/copilot-instructions.md`), with a
stable `<PROJECT>` slug. Then the agent recalls at the start of a task and records durable
decisions/preferences as it goes — the "auto-updating memory" behavior.

## Terminal

The entry binary is symlinked onto `PATH` (via `~/.local/bin`):
```bash
ln -sf /Users/mlvpatel/.mahtools/memTREE/.venv/bin/memtree ~/.local/bin/memtree
```
Open a new terminal and use `memtree add/search/fact/...` directly. This scales better
than a per-tool alias — every tool under `~/tools/` gets one symlink into `~/.local/bin`.

## 4. Use it anywhere (GitHub)

The **code** goes to a private GitHub repo; your **memories** (`~/.memtree/*.db`) stay
local and are git-ignored on purpose — never push them.

One-time:
1. Add your SSH key to GitHub → https://github.com/settings/ssh/new (paste `~/.ssh/id_ed25519.pub`).
2. The canonical remote is the **private** repo **memTHREE** (product/CLI name remains **memTREE**).
3. Clone / push:
   ```bash
   git clone git@github.com:mlvpatel/memTHREE.git ~/.mahtools/memTREE
   cd ~/.mahtools/memTREE
   git push -u origin main   # if you already have a local tree
   ```

On another machine: `git clone … && cd memTREE && uv sync --extra flag` — then wire MCP as above.

## 5. Back up your memories

```bash
memtree checkpoint --project X      # fold WAL into the .db first
cp -r ~/.memtree ~/memtree-backup   # or sync ~/.memtree with your private backup of choice
```
Memories are separate from the code repo by design (they're private data).
