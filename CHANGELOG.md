# Changelog

## Unreleased

Audit-gap upgrade (no release yet):

- **P0** MCP servers bound by launch folder get one store **per folder path**; same-named folders used to share one. Stores are now `<folder>-<hash>.db`. If an older `<folder>.db` holds memories, the server refuses and says how to choose.
- **P0** Facts set with `memory_fact` / `memtree fact` are found by search, and a corrected or forgotten fact stops being found. Forgetting a fact's memory by id forgets the fact too. Concurrent corrections are no longer refused as out of order. An outdated fact from `reconcile` is kept as history, not as current. A credential split across a fact's parts (`svc` / `password` / value) is redacted.
- **P0** `memory_reconcile` keeps the note when the LLM's reply cannot be used (it was dropped silently), reads facts from code fences and chat, and says what it stored.
- **P0** `purge` also removes the facts a memory states, their audit text, and every identical copy. It and `checkpoint` report an error instead of success while another process keeps old data on disk.
- **P0** Search results keep `|`, line breaks and edge spaces in their text and source: a cell that needs it is quoted as a JSON string, where `ps aux | grep x` used to come back as `ps aux / grep x`.
- **P0** A fact dated in the future can be corrected once its memory is forgotten; it used to block the pair until that date. A pair's history can no longer hold two values at one instant: a backdated write into recorded history is refused, and a new value ends any value scheduled to end later. Forgetting a memory also ends a fact it states that was due to end later. A note `reconcile` refuses as outdated stays history only until the next value began. `reconcile` decides whether a fact replaces the old value under the write lock, so a value another process sets meanwhile no longer stays current beside it. A refused note never shows beside a value, and a memory lasts as long as the longest fact it states.
- **P1** "Current" means true now: reads without `at` (search, recall, `stats.active`) match an as-of read at the present, so a fact due to end later is current and one dated ahead is not yet. Forgetting or invalidating ends such a fact too; `memory_recall` and `memory_timeline` show each fact's memory (`source_id`); `memory_reconcile` says why a fact was refused; the CLI timeline labels facts current, planned or ended. Restating a value due to end later through `reconcile` changes nothing, and setting it again with `memory_fact` clears its planned end (the way back after forgetting a mistyped future value); the refusal that points at a future value says so, the CLI timeline shows when a value ends, and `Store.invalidate` refuses a memory that states facts (forget it, so they end with it); `memory_reconcile` reports every outcome of a note on its own line, refusals included; forgetting a memory ends the facts it states even if it was retired alone before; reads and writes use a store clock that a clock stepped back (up to an hour) cannot move backwards, and writes made meanwhile stay in order.
- **P1** A missing reranker keeps the fused order with a warning instead of a silent keyword-overlap stand-in; `stats` reports `reranker_requested` and `reranker`.
- **P0** Searching a store with a different embedder is an error instead of "(no memory)"; `reembed` refuses a stub standing in for a missing backend.
- **P0** Concurrent first-write embedder identity uses `INSERT … ON CONFLICT DO NOTHING` then re-read.
- **P1** One egress gate (`assert_endpoint_allowed`) for embed + LLM; `MEMTREE_EMBED_URL` / `MEMTREE_LLM_ENDPOINT` aliases; redirects disabled.
- **P1** `endpoint_is_local` trusts loopback + RFC1918 + Tailscale CGNAT + IPv6 ULA only — not IMDS / `*.local`.
- **P1** Secrets redacted on `set_fact`, `source`, and search queries; `github_pat_` / Stripe `sk_live_`/`sk_test_` patterns. PII (names/emails) is not redacted.
- **P1** `MEMTREE_PROJECTS` allowlist (fail-closed when set). MCP tools `memory_checkpoint` + `memory_reembed`. CLI search prints provenance and accepts `--threshold`.
- **P1** HuggingFace telemetry silenced (`HF_HUB_DISABLE_TELEMETRY=1`); `stats()` reports stub vs requested embedder. `MEMTREE_STRICT_EMBED=1` is the air-gap default.
- **P2** Corrupt embedding BLOBs skipped; `k <= 0` rejected; schema_version compared on open; FlagReranker ties break on id.
- **P2** sqlite-vec ANN / vec0 is **not in v0.1** (exact cosine over float32 BLOBs). GitHub CI for `mlvpatel/memTHREE`.
