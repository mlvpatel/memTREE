---
description: Review changed code for memTREE rules (local-first, isolation, no telemetry).
allowed-tools: Agent, Read, Bash, Grep
---
# /review
Ask security-reviewer to check the diff against rules/* — no egress, no telemetry, PII redaction,
per-project isolation, model+dim stored. Report file:line findings; VETO on any hard-rule breach.
