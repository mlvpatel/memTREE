# Workflow: feature-build
1. **Plan** — read CLAUDE.md + rules/*; write the acceptance in memory/progress.md.
2. **Build** — delegate to the owning agent (storage/retrieval/mcp). Non-overlapping files.
3. **Gate** — security-reviewer checks rules (no egress/telemetry, isolation, PII, model+dim). VETO → back to step 2 (max 2, then escalate).
4. **Test** — /test (offline ruff+mypy+pytest) + /bench.
5. **Commit** — conventional, atomic. Update memory/progress.md.
