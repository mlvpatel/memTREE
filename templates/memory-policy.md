# memTREE memory policy — drop into any project

MCP only gives an agent the *ability* to read/write memory; it will not use it
unless told to. Paste the block below into a project's agent rules so **any** LLM/IDE
uses memTREE automatically. The server is already bound to one project when it starts
(see SETUP.md), so the agent never names one.

Where each tool reads project rules:
- **Claude Code / Claude Desktop** → `CLAUDE.md`
- **Codex** → `AGENTS.md`
- **Cursor** → `.cursor/rules/memory.mdc`
- **VS Code (Copilot)** → `.github/copilot-instructions.md`
- **Antigravity** → project guidelines / rules
- **Gemini CLI** → `GEMINI.md`

---
## Memory (memTREE)

This project has long-term memory via the `memtree` MCP server. The server already knows which
project this is: never pass a `project` argument.

- **Before starting a task**, call `memory_core` for the project's pinned rules (Claude Code
  loads them by itself), then `memory_search` with the user's goal to recall prior decisions,
  preferences, and constraints. If it returns "(no memory)", just proceed. To scan many
  matches cheaply, pass `compact: true` (one line each: id, date, score, first line) and
  `memory_get` the ones you need.
- **When something durable is decided or learned** — an architecture/library choice, a
  fixed bug's root cause, a user preference, a constraint, a gotcha — call `memory_add`
  with a factual, self-contained sentence and a short `source`. Do this without being asked.
- **When you finish a task**, call `memory_add` with what was done and decided, in a few
  self-contained sentences and a short `source`, so the next session can find it. (Claude Code
  stores each turn by itself once `memtree hooks` is installed; other tools need this rule.)
- **Propose a pin** (`tier: core`) only when the user asks: it loads into every session as a
  rule once they approve it with `memtree core --approve <id>`.
- **For facts that change over time** (current status/owner/value), use `memory_fact`
  (subject, predicate, object) so new values supersede old ones and history is kept;
  `memory_search` finds them, `memory_recall` looks one up exactly (add `at` for as-of).
- **Never** store secrets, tokens, passwords, or keys. (memTREE redacts as a backstop —
  don't rely on it.)
- Never invent memories; record only what was actually stated or decided.
---
