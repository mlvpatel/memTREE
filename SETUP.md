# memTREE — setup & daily use

Local-first, per-project, cross-LLM memory. No cloud, no telemetry. One `<project>.db`
per project under `~/.memtree/`.

## 1. Install

```bash
cd ~/.mahtools/memTREE          # example local path
uv sync                 # core only (stub embedder — offline, keyword-ish)
uv sync --extra flag    # accuracy-max: bge-m3 + bge-reranker-v2-m3 (real semantics)  ← recommended
uv run memtree models pull   # once: download the models (no other command downloads)
# alternatives:
#   uv sync --extra fast   # bge-small via fastembed (lighter, ONNX, no torch)
#   ollama pull nomic-embed-text  + set MEMTREE_EMBED=nomic
```

Profiles (env `MEMTREE_PROFILE`): `accuracy-max` (default; bge-m3 + rerank) or `lean`
(bge-small, rerank off). Override the model directly with `MEMTREE_EMBED=bge-m3|bge-small|nomic|stub`.
A missing backend falls back to the offline stub with a warning (set `MEMTREE_STRICT_EMBED=1`
to hard-fail instead — use this on air-gapped machines). HuggingFace backends load from the
local cache only (`HF_HUB_OFFLINE=1` and `HF_HUB_DISABLE_TELEMETRY=1` unless you set them):
run `uv run memtree models pull` once to download the configured models. It is the only
command that reaches Hugging Face, and it sends nothing from any store.

An Ollama on another machine is not local: set `MEMTREE_EMBED_URL` (or the LLM endpoint) to
it and list its host in `MEMTREE_ALLOW_HOSTS`. Plain http is allowed only to a private IP
address, so use the machine's IP, or https.

> **One DB, one embedder.** A project's DB locks to the `(model, dim)` it was first written
> with. If you started on `stub` and switch to `bge-m3`, run `memtree reembed --project X`
> to migrate; otherwise adding and searching fail with an identity-mismatch error. The memories
> are intact. If you did not mean to switch, the backend probably went missing: a plain `uv sync`
> removes extras, so always sync with the extra you use (`uv sync --extra flag`).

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

Every command requires `--project`. To reach the store an MCP server uses for a folder, pass the
name `memory_stats` shows (`myapp-<hash>`): plain `myapp` is a different store. Retrieval refuses ("no memory") rather than guessing
when nothing clears the grounding threshold.

## 3. Wire into your LLM tools (MCP)

memTREE speaks MCP over stdio via `memtree mcp`. The server is bound to one project when it
starts, and the model cannot pick another: `MEMTREE_PROJECT` if set, else the folder your tool
launches it in (store `<folder>-<hash of its full path>`; `memory_stats` shows the name). Set
`MEMTREE_PROJECT` for apps that do not launch it in your project folder, and to keep a store when
you move one, but only in that project's own MCP config: in a config shared by all folders it puts
them all in one store. The path is the identity, so a new project created where an old one used to
be opens the old one's store; give it its own `MEMTREE_PROJECT`. Command (absolute, no `uv` needed):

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
`memory_reconcile`, `memory_fact`, `memory_recall`, `memory_timeline`, `memory_core`, `memory_reflect`,
`memory_stats`,
`memory_checkpoint`, `memory_reembed`.

**Confused-deputy note:** a tool call that names a project other than the bound one is refused.
`MEMTREE_PROJECTS` (comma-separated allowlist) additionally limits which projects the server and
CLI may open at all; a folder-bound server then needs its full `<folder>-<hash>` name listed.

## 3b. Make agents use it automatically

MCP gives an agent the *ability* to read/write memory — it won't do so unless told.
Add a short memory policy to each project's agent rules (CLAUDE.md / AGENTS.md / `.cursor/rules` /
`.github/copilot-instructions.md`): call `memory_core` and `memory_search` before a task, and
`memory_add` for durable decisions and preferences, never a secret. Then the agent recalls at the start of a task and records durable
decisions/preferences as it goes — the "auto-updating memory" behavior.

**Claude Code captures by itself.** Run `memtree hooks` and paste the block it prints into
`~/.claude/settings.json` (merge it with any hooks already there). One block serves every
project: each turn's prompt and closing reply is stored word for word, secrets masked, in the
same store as that folder's MCP server, and the project's pinned rules (`memtree add --tier
core ...`, listed by `memtree core`) load at the start of every session. A hook never loads a
model; the next search embeds what it stored. If another process keeps the store busy for
5 s, the hook drops that turn rather than hold up Claude Code, and `memtree stats --project
<name>` counts the drops (`captures_dropped`).

A hook captures only into a store that already exists, so folders you never used memtree in
(a fresh clone, `~/Downloads`) keep nothing; the first memtree tool call in a folder, or
`memtree new-db --project <name>`, starts its store (decision 29). A pin an agent asks for
(`memory_add` with `tier: core`) waits as a proposal: `memtree core --project <name>` lists it,
and `memtree core --project <name> --approve <id>` makes it a rule (decision 27).

## Terminal

The entry binary is symlinked onto `PATH` (via `~/.local/bin`):
```bash
ln -sf /Users/mlvpatel/.mahtools/memTREE/.venv/bin/memtree ~/.local/bin/memtree
```
Open a new terminal and use `memtree add/search/fact/...` directly. This scales better
than a per-tool alias — every tool under `~/tools/` gets one symlink into `~/.local/bin`.

## 4. Use it anywhere (GitHub)

The **code** lives in a public GitHub repo; your **memories** (`~/.memtree/*.db`) stay
local and are git-ignored on purpose — never push them.

One-time:
1. Add your SSH key to GitHub → https://github.com/settings/ssh/new (paste `~/.ssh/id_ed25519.pub`).
2. The canonical remote is the public repo **mlvpatel/memTREE**.
3. Clone / push:
   ```bash
   git clone git@github.com:mlvpatel/memTREE.git ~/.mahtools/memTREE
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
