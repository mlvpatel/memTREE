# memTREE memory policy — drop into any project

MCP only gives an agent the *ability* to read/write memory; it will not use it
unless told to. Paste the block below into a project's agent rules so **any** LLM/IDE
uses memTREE automatically. Replace `<PROJECT>` with a short slug for that repo
(e.g. `avengeressemble`) — that string is the isolation key; keep it stable.

Where each tool reads project rules:
- **Claude Code / Claude Desktop** → `CLAUDE.md`
- **Codex** → `AGENTS.md`
- **Cursor** → `.cursor/rules/memory.mdc`
- **VS Code (Copilot)** → `.github/copilot-instructions.md`
- **Antigravity** → project guidelines / rules

---
## Memory (memTREE)

This project has long-term memory via the `memtree` MCP server. Memory project id: **`<PROJECT>`**.
Pass `project: "<PROJECT>"` on every memory call.

- **Before starting a task**, call `memory_search` with the user's goal to recall prior
  decisions, preferences, and constraints. If it returns "(no memory)", just proceed.
- **When something durable is decided or learned** — an architecture/library choice, a
  fixed bug's root cause, a user preference, a constraint, a gotcha — call `memory_add`
  with a factual, self-contained sentence and a short `source`. Do this without being asked.
- **For facts that change over time** (current status/owner/value), use `memory_fact`
  (subject, predicate, object) so new values supersede old ones and history is kept;
  read them back with `memory_recall` (add `at` for as-of).
- **Never** store secrets, tokens, passwords, or keys. (memTREE redacts as a backstop —
  don't rely on it.)
- Never invent memories; record only what was actually stated or decided.
---
