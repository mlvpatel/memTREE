# memTREE — Invariants (authoritative)

The 28 non-negotiable rules for memTREE. Each is mechanically enforced by a test, a
hook, a type check, or a CI gate — an invariant with no enforcement is a wish, not a
rule. `CLAUDE.md` carries the short summary; **this file is the source of truth**.

Legend for **Enforced by**: `T:` pytest · `H:` hook · `mypy` · `CI:` pipeline gate · `code` = structural (import/DDL/signature).

## A. Isolation & scoping
| # | Invariant | Enforced by |
|---|-----------|-------------|
| I1 | Every public op is bound to **exactly one project**. The Python API and CLI take it explicitly, with no default. The MCP server is bound by its **host**: `MEMTREE_PROJECT`, else the launch folder (its name + a hash of its full path, so same-named folders never share a store). A tool call naming another project is refused. | `code` API signatures · CLI `required=True` · `host_project` · `T:test_api_requires_project` · `T:test_same_named_folders_do_not_share_a_store` · `T:test_folder_binding_never_hides_an_older_store` · `T:test_server_stays_on_the_store_it_started_with` · `T:test_server_is_pinned_once_a_refused_folder_is_settled` · `T:test_model_cannot_open_another_project` |
| I2 | Isolation is **physical**: one `<project>.db` file (one Docker volume) per project. Never a shared collection with tag-filters. | `code` `project.py` path derivation · `T:test_isolation` |
| I3 | Project names are validated (`^[a-z0-9][a-z0-9._-]{0,63}$`); `/` and `..` rejected **before** any file access. | `code` `validate_project` · `T:test_project_name` |
| I4 | A query on project A returns **0 rows** written under project B. | `code` per-project conn · `T:test_isolation` |
| I5 | A capture hook **never creates a store**: it writes only into one a memtree call or `memtree new-db` made, so hooks that run in every folder keep nothing from an untrusted clone (decision 29). | `code` `capture.run` · `T:test_a_hook_never_creates_a_store` |

## B. Privacy & egress
| # | Invariant | Enforced by |
|---|-----------|-------------|
| P1 | **Local-first**: no outbound network by default. Only this machine (loopback) is local: any other host, the LAN included, needs `MEMTREE_ALLOW_HOSTS` (fail-closed), and plain http goes only to an allowlisted private IP. No proxy variable reroutes a call, and loading a model never contacts Hugging Face: `memtree models pull` alone downloads (decision 25). One exception, set in its Dockerfile: the Docker image fetches weights on first use (`HF_HUB_OFFLINE=0`). | `code` `assert_endpoint_allowed` · `urlopen_guarded` · `prepare_local_hf` · `H:no-cloud-egress.sh` · `T:test_socket_egress_none` · `T:test_a_lan_or_named_host_is_not_local` · `T:test_a_proxy_setting_cannot_reroute_a_call` · `T:test_loading_a_model_never_contacts_hugging_face` |
| P2 | **No telemetry, ever** — no analytics, phone-home, or usage beacons. | `CI:` import-grep · no telemetry deps |
| P3 | Dependencies are **permissive-license only** (MIT/BSD/Apache-2.0/PSF/ISC). Optional extras (torch/NVIDIA) are not P3-clean and are not required for core CI. | `CI:` `pip-licenses` allowlist (core) |
| P4 | Warn **and refuse** unless allowlisted before any memory leaves the machine (external LLM/embedder). Allowlisted hosts still warn. | `code` `assert_endpoint_allowed` |
| P5 | **Never persist secrets** (API keys, tokens, private keys). Names/emails are **not** redacted — they are legitimate memory. A fact is redacted **as a whole**: its parts can each look harmless. | `H:block-sensitive-writes.sh` + runtime redactor in `add()` / `set_fact` / search · `T:test_a_secret_split_across_a_fact_is_redacted` · `T:test_every_corpus_format_is_masked` · `T:test_unlabelled_random_keys_are_masked_at_the_measured_rate` |
| P6 | A model may only **propose** a pin: `memory_add tier=core` over MCP stores a `proposed` memory that loads into no session until the user runs `memtree core --approve <id>` (CLI-only). Approval supersedes the proposal, audited, and the pin limit still applies (decision 27). | `code` `mcp_server` tier mapping · `Store.approve_pin` · `T:test_a_model_can_only_propose_a_pin` · `T:test_only_a_current_proposal_can_be_approved` |

## C. Temporal integrity
| # | Invariant | Enforced by |
|---|-----------|-------------|
| T1 | **Supersede, don't overwrite**: a contradiction invalidates the old fact and adds the new — keep both. A fact and the memory that states it are written, retired and forgotten **together**, so `search` and `recall` never disagree about what is current. | `code` `kg.set_fact` · `consolidate.record_fact` · `T:test_kg` supersede · `T:test_a_fact_is_found_by_search` · `T:test_a_corrected_fact_is_no_longer_found` · `T:test_forgetting_the_memory_forgets_the_fact` · `T:test_a_correction_ends_a_value_that_was_due_to_end_later` · `T:test_a_forgotten_fact_still_bounds_history` · `T:test_the_forget_hint_can_be_followed` · `T:test_a_value_a_forgotten_future_value_ended_is_set_again_by_hand` · `T:test_restating_a_value_due_to_end_later` |
| T2 | **No hard DELETE** in write paths — only set `invalid_at`. **One exception:** the audited `purge` admin path, for content that must not survive (a secret the redactor missed). It removes every copy — row, FTS entry (plus `optimize`, or the tokens stay in the index), `history` bodies, **the facts it states**, other memories with the same text or stating the same fact, and **the observations an LLM wrote with any of them in front of it** — clears citations of it, keeps content-free `sha256` tombstones in `history`, then checkpoints, VACUUMs and checkpoints again (in WAL mode the rebuilt db lands in the WAL first). CLI-only with `--yes`; **never an MCP tool**, so a prompt-injected model cannot destroy memory. | `code` `DELETE` only inside `store.purge` · `T:test_no_delete_outside_the_purge_path` · `T:tests/test_purge.py` · `T:test_purging_a_memory_purges_an_observation_that_repeats_it_without_citing_it` |
| T3 | Every mutation — memories **and** KG edges — is **audited** in `history`. | `code` store+kg history writes · `T:test_kg_mutations_audited` · `T:test_each_filled_vector_is_audited` · `T:test_an_observation_cites_the_memories_of_its_group` |
| T4 | **As-of queries** supported: retrieval can filter to facts valid at time *T*. A read without *T* is as of **now**: "current" means true now, so a fact due to end later is current and one dated ahead is not yet. | `code` `valid_from`/`invalid_at` filter, `store._valid_clause` · `kg.query` · `T:test_kg` timeline · `T:test_current_means_true_now` · `T:test_a_clock_stepped_back_does_not_undo_the_present` |

## D. Retrieval & anti-hallucination
| # | Invariant | Enforced by |
|---|-----------|-------------|
| R1 | Retrieval **works with zero LLM**; the LLM is optional (reconcile/rerank only). | `code` `retrieve.py` imports no `llm` · `T:test_retrieve_no_llm` |
| R2 | Retrieval **never generates** — it returns stored records **verbatim**. `memory_search` with `compact` is a preview (each match's first non-blank line, escaped, cut at 160 characters, with id, date, score and source); the full text comes from `memory_get`, as one JSON string, so no stored line can close the data frame. | `code` pipeline returns `Record`s, no synthesis · `serialize._esc` quotes a cell, never rewrites it · `T:test_toon_returns_text_and_source_verbatim` · `T:test_compact_search_lists_one_line_per_match` · `T:test_a_compact_line_cannot_forge_a_row_or_the_frame` |
| R3 | **Grounding threshold → refusal**: nothing clears threshold ⇒ explicit `(no memory)` refusal, never a guess. | `code` `retrieve.search` · `T:test_retrieve` refusal |
| R4 | Results carry **provenance** (id, source, valid_from) as citations. An observation (`reflect`) also names the memories it cites and the others the LLM was shown: `memory_get` lists them, and it ends when any of them ends. | `code` `serialize` fields · `grounds` · `T:test_rerank_serialize` · `T:test_memory_reflect_lists_each_observation_and_memory_get_its_grounds` · `T:test_an_observation_ends_when_a_memory_it_was_shown_but_did_not_cite_ends` |
| R5 | Retrieval is **deterministic**: fixed embedding ⇒ stable ranking/order. | `code` stable sort keys · `T:test_retrieve` determinism |
| R6 | MCP calls are **bounded**: arguments are checked against the tool's schema (no unknown key, no wrong type, the `claude-code` source kept for captured turns), `k` is at most 50, and a reply holds whole records within 64,000 characters, saying how many it left out (decision 28). | `code` `_check_args` · `_fit` · `T:test_an_unknown_argument_is_refused` · `T:test_a_search_reply_stays_under_the_size_cap` · `T:test_memory_get_keeps_a_stored_text_inside_the_data_frame` · `T:test_a_model_cannot_pass_its_words_off_as_a_captured_turn` |

## E. Storage & schema
| # | Invariant | Enforced by |
|---|-----------|-------------|
| S1 | **One `(model, dim)` per DB**; a mismatched embedder is rejected on **reads and writes** (a search must never answer "(no memory)" because the model changed). `reembed`, and the fill that embeds memories stored without a vector, never use a stub standing in for a missing backend, and the fill checks the store's embedder before any text reaches the model. | `code` `ensure_identity` · `check_identity` · `T:test_store` dim mismatch · `T:test_search_refuses_a_different_embedder` · `T:test_reembed_refuses_a_fallback_stub` · `T:test_never_filled_by_a_stub_standing_in_for_a_missing_backend` · `T:test_a_mismatched_embedder_sends_no_text_to_the_model` · `T:test_memory_added_during_reembed_is_migrated_too` |
| S2 | **All SQL parameterized** — no string-interpolated values. | `T:test_sql_never_interpolates_source` + review |
| S3 | Embeddings stored as **float32 BLOB** with explicit `dim`; decode is exact round-trip. | `code` `_encode/_decode` · `T:test_store` |
| S4 | Schema is **versioned** (`meta.schema_version`); migrations are additive-only; newer/older without a step is refused. | `code` `SCHEMA_VERSION` · `apply_schema` · `T:test_schema_refuses_newer` |

## F. Process & provenance
| # | Invariant | Enforced by |
|---|-----------|-------------|
| C1 | Borrowed code carries `# Adapted from <repo> <path> (<license>)`; `LICENSE` notes provenance. | review · `LICENSE` |
| C2 | Tests are **offline** — no network in the suite (stub embedder/reranker + FTS5). | `code` `conftest` `MEMTREE_EMBED=stub` · `T:test_socket_egress` |
| C3 | **Conventional, atomic commits**; `ruff` + `mypy` clean before commit. | `CI:` lint/type gate |

---
**How to change a rule:** edit this table **and** its enforcement in the same commit. A rule
row without a green enforcement cell must not merge. New heavy dep → justify in
`memory/decisions.md` (adds a `P3` allowlist entry).
