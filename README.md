<p align="center">
  <img src="docs/logo.svg" alt="memTREE" width="520">
</p>

<h3 align="center">Local-first, per-project-isolated, cross-LLM long-term memory.</h3>
<p align="center"><em>One SQLite file per project. No cloud. No telemetry. Retrieval that refuses to guess.</em></p>

<p align="center">
  <img alt="License" src="https://img.shields.io/badge/license-Apache--2.0-blue">
  <img alt="Python" src="https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white">
  <img alt="Store" src="https://img.shields.io/badge/store-SQLite%20%2B%20FTS5-003B57?logo=sqlite&logoColor=white">
  <img alt="Embeddings" src="https://img.shields.io/badge/embeddings-BGE--M3-FFD21E?logo=huggingface&logoColor=black">
  <img alt="Protocol" src="https://img.shields.io/badge/interface-MCP%20%2B%20CLI-6E56CF">
  <img alt="Local-first" src="https://img.shields.io/badge/local--first-no%20telemetry-2ea44f">
  <img alt="Tests" src="https://img.shields.io/badge/tests-170%20passing-2ea44f">
  <img alt="Coverage" src="https://img.shields.io/badge/coverage-87%25-2ea44f">
</p>

---

## Why memTREE

You use many LLMs on one project — Claude, Codex, Cursor, Gemini, GLM, Qwen, DeepSeek, Kimi, local models. Each forgets everything between sessions, and none of them share what they learn. The two tools that try to fix this fall short:

| | **mem0** | **mempalace** | **memTREE** |
|---|---|---|---|
| Runs | cloud-default, telemetry on | local | **local-only, zero telemetry** |
| Project isolation | metadata **tag** (shared store) | one shared "palace" (bleed) | **physical — one DB file per project** |
| Forgetting / change | ADD-only | overwrite | **bi-temporal supersede — keep both, as-of queries** |
| Wrong-answer risk | generates | generates | **retrieves verbatim + grounded refusal, never generates** |
| Works with any LLM | SDK-bound | limited | **MCP + CLI — any LLM, any IDE, one shared store** |

memTREE borrows the best *permissively-licensed* parts of both (see [NOTICE](NOTICE)) and adds the piece neither has: **physical per-project isolation**.

---

## Highlights

- 🔒 **Physical isolation** — `~/.memtree/<project>.db`; a query on project A can never see project B. Back up with `cp`.
- 🕰️ **Bi-temporal memory** — facts carry `valid_from` / `invalid_at`. A contradiction invalidates the old fact and adds the new one; **nothing is ever deleted**. Ask "what did I believe *as of* last March".
- 🧭 **Zero-LLM retrieval with grounded refusal** — hybrid vector + keyword search, calibrated threshold. If nothing is relevant enough, it answers `(no memory)` instead of hallucinating.
- 🔌 **Cross-LLM / cross-IDE** — one MCP server + CLI. Claude writes it, Codex reads it, your terminal sees the same store.
- 🛡️ **Secrets never persisted** — API keys, tokens, private keys, and credentialed URLs are redacted before write *and* before any LLM sees them. Names and emails stay (they are memory, not secrets).
- 📝 **Capture and pins** — in Claude Code, hooks store each turn's prompt and reply word for word with no manual command, and pinned project rules load into every session (`memtree hooks`, `memory_core`). A pin an agent asks for waits until you approve it (`memtree core --approve <id>`).
- 🔍 **Reflect** — with an LLM configured, `memory_reflect` draws observations from recent memories, each citing the memories it rests on; forgetting or purging a memory it was written from takes the observation with it.
- 🧩 **Stdlib-first core** — zero runtime dependencies; real models (bge-m3, reranker, Ollama) are opt-in extras.

---

## Quickstart

```bash
git clone git@github.com:mlvpatel/memTREE.git ~/.mahtools/memTREE
cd ~/.mahtools/memTREE
uv sync --extra flag          # bge-m3 + reranker (best quality, local). Or omit for the offline stub.

# put memtree on PATH
ln -sf "$PWD/.venv/bin/memtree" ~/.local/bin/memtree
memtree models pull           # once: download the configured models (nothing else downloads)

memtree add    --project demo "I moved the memory store from Postgres to SQLite" --source adr
memtree search --project demo "which database backs the store"     # → semantic hit + citation
memtree search --project demo "what is my shoe size"               # → (no memory)  ← refuses, doesn't guess

# facts that change over time
memtree fact     --project demo --subject me --predicate lives_in --object Paris
memtree fact     --project demo --subject me --predicate lives_in --object Berlin   # supersedes
memtree recall   --project demo --subject me --predicate lives_in                   # → Berlin
memtree timeline --project demo --subject me                                        # → [ended] … Paris (until …) + [current] … Berlin
```

---

## Architecture — the C4 model

### Level 1 · System Context — *who talks to memTREE*

```mermaid
flowchart TB
    user(["👤 You"])
    ides["🧠 LLMs &amp; IDEs<br/>Claude · Codex · Cursor<br/>VS Code · Antigravity · Gemini/GLM/Qwen…"]
    mt["🌳 memTREE<br/>local memory system"]
    disk[("💾 ~/.memtree/&lt;project&gt;.db<br/>local disk, one per project")]

    user -->|prompts| ides
    ides <-->|"MCP tools (stdio)"| mt
    user <-->|CLI| mt
    mt <-->|"read / write (never leaves the machine)"| disk

    classDef sys fill:#10b981,stroke:#047857,color:#022c22;
    class mt sys
```

### Level 2 · Containers — *the moving parts inside*

```mermaid
flowchart LR
    subgraph surfaces [Surfaces]
        cli["CLI<br/>memtree …"]
        mcp["MCP server<br/>stdio JSON-RPC · 13 tools"]
    end

    core["Core facade<br/>one instance = one project"]

    subgraph engine [Engine · zero-LLM]
        store[("SQLite store<br/>vectors + FTS5 + history")]
        kg["Temporal KG<br/>bi-temporal edges"]
        embed["Embedder<br/>bge-m3 / bge-small / nomic / stub"]
        rerank["Reranker<br/>bge-reranker-v2-m3"]
    end

    gw["LLM gateway (optional)<br/>SDK-free · 8 providers"]

    cli --> core
    mcp --> core
    core --> store
    core --> kg
    core --> embed
    core --> rerank
    core -. "consolidate only" .-> gw

    classDef opt fill:#1f2937,stroke:#6b7280,color:#e5e7eb,stroke-dasharray:4 3;
    class gw opt
```

### Level 3 · Components — *the retrieval pipeline*

```mermaid
flowchart LR
    q(["query"]) --> emb["embed<br/>(bge-m3)"]
    emb --> vec["vector search<br/>cosine top-k"]
    q --> fts["lexical search<br/>FTS5 BM25 top-k"]
    kg["temporal-KG<br/>entity boost"] --> fuse

    vec --> fuse["convex fuse<br/>0.6·sem + 0.3·lex + 0.1·kg"]
    fts --> fuse

    fuse --> gate{"valid at T?<br/>and<br/>≥ grounding threshold?"}
    gate -- no --> refuse[/"(no memory)<br/>refuse — never generate"/]
    gate -- yes --> rr["cross-encoder<br/>rerank the best 12"]
    rr --> out(["verbatim records<br/>+ citations → TOON<br/>weak if best < 0.1"])

    classDef stop fill:#7f1d1d,stroke:#ef4444,color:#fee2e2;
    class refuse stop
    classDef win fill:#065f46,stroke:#10b981,color:#d1fae5;
    class out win
```

> **Anti-hallucination by construction:** the retrieval path never imports the LLM gateway and never generates text. It returns stored rows verbatim, or it refuses.

---

## How supersede works (bi-temporal, "keep both")

```mermaid
sequenceDiagram
    autonumber
    participant U as You / an LLM
    participant KG as Temporal KG
    U->>KG: set_fact(me, lives_in, Paris)  @t1
    Note over KG: edge Paris [t1 → ∞) valid
    U->>KG: set_fact(me, lives_in, Berlin) @t2
    KG->>KG: close Paris  →  [t1 → t2)
    KG->>KG: open  Berlin →  [t2 → ∞)
    U->>KG: recall(me, lives_in)
    KG-->>U: Berlin
    U->>KG: recall(me, lives_in, at=t1.5)
    KG-->>U: Paris   (as-of the past — history is never rewritten)
```

---

## Data model

```mermaid
erDiagram
    memories ||--o{ history : "audited by"
    memories ||--o{ grounds : "an observation rests on"
    memories {
        text id PK
        text project "isolation scope"
        text tier "episodic|semantic|procedural|core|observation"
        text text "verbatim"
        blob embedding "float32 vector"
        text model
        int  dim
        real valid_from
        real invalid_at "NULL = no end recorded"
        text source "citation"
    }
    edges {
        text subject
        text predicate
        text object
        real valid_from
        real invalid_at
        text source_id "links to a memory"
    }
    grounds {
        text obs_id "an observation"
        text source_id "a memory the LLM was shown"
        int  cited "1 if the observation cites it"
    }
    history {
        text id PK
        text mid
        text event "add|invalidate|restore|reembed|embed|purge|derive|edge_*"
        real ts
    }
```

Each project is a standalone `.db` with these tables + an FTS5 index. One `(model, dim)` per database, enforced on write.

---

## Tech stack

| Layer | Choice | Why |
|---|---|---|
| Language / tooling | **Python 3.12+**, [`uv`](https://github.com/astral-sh/uv) | fast, reproducible; **zero runtime deps** in the core |
| Store | **SQLite + FTS5** | one file per project = physical isolation + trivial backup; exact cosine, one numpy matrix product when numpy is installed (pure Python otherwise). sqlite-vec ANN is **not in v0.1** |
| Embeddings | **BAAI/bge-m3** (FlagEmbedding) · bge-small (fastembed) · nomic (Ollama) · offline stub | profile-driven; missing backend falls back to the stub with a warning |
| Reranking | **bge-reranker-v2-m3** cross-encoder, fp16 on GPU and Apple Silicon | precision on the best 12; each of them takes its probability as its score (any further results keep their fused score), and a best match under 0.1 marks the result `weak`. Degrades gracefully if unavailable |
| Knowledge graph | bi-temporal edges over SQLite | supersede, as-of, timeline |
| Serialization | **TOON** for uniform rows, else minified JSON | token-cheap prompt payloads with citations |
| Interfaces | **MCP** (stdio JSON-RPC) + **CLI** (argparse) | any LLM/IDE, plus the terminal |
| LLM gateway *(optional)* | stdlib `urllib` → 8 providers (Claude/Gemini/GLM/Qwen/DeepSeek/Kimi/Ollama/OpenAI-compat) | reconciliation only; **retrieval never calls it** |
| Packaging | **Docker** — one named volume per project | isolation at the container layer too |

---

## Interfaces

**CLI** — every command takes `--project`:

```
add · search · get · forget · purge · reconcile · reflect · fact · recall · timeline · core · stats · scan · reembed · checkpoint · models · new-db · up · mcp · hook · hooks
```

**MCP tools** (each opens only its project's DB):

`memory_add` · `memory_search` · `memory_get` · `memory_forget` · `memory_reconcile` · `memory_fact` · `memory_recall` · `memory_timeline` · `memory_core` · `memory_reflect` · `memory_stats` · `memory_checkpoint` · `memory_reembed`

See **[SETUP.md](SETUP.md)** for wiring memTREE into Claude Desktop, Codex, Cursor, VS Code, and Antigravity, and for the short memory policy that makes any agent recall + record automatically.

---

## Configuration

| Env | Default | Purpose |
|---|---|---|
| `MEMTREE_HOME` | `~/.memtree` | where per-project DBs live |
| `MEMTREE_PROFILE` | `accuracy-max` | `accuracy-max` (bge-m3 + rerank) or `lean` (bge-small, no rerank) |
| `MEMTREE_EMBED` | *(profile)* | force `bge-m3` / `bge-small` / `nomic` / `stub` |
| `MEMTREE_LLM` | *(unset)* | optional consolidation provider (`ollama`, `anthropic`, `openai`, …). Unset = retrieval-only |
| `MEMTREE_RERANK` | *(profile)* | `off`/`0`/`none` disables; `stub` forces the offline stub |
| `MEMTREE_STRICT_EMBED` | *(unset)* | `1` = hard-fail if the requested embedder is missing (air-gap default). Unset = fall back to stub + warning |
| `MEMTREE_THRESHOLD` | `0.30` (accuracy-max) | grounding cutoff — raise to refuse more, lower to answer more |
| `MEMTREE_REFUSE_WEAK` | unset | `1` also refuses a weak result: the reranker gives the best match under 0.1 |
| `MEMTREE_ALLOW_HOSTS` | *(none)* | comma/whitespace list of hosts other than this machine, the LAN included, that embed/LLM calls may reach (fail-closed without it); plain http only to a private IP |
| `MEMTREE_PROJECTS` | *(unset)* | comma-separated project allowlist. **If set**, unknown `project` is rejected. Unset = single trusted operator (stdio MCP can open any valid project under `MEMTREE_HOME`) |
| `MEMTREE_LLM_ENDPOINT` | *(unset)* | alias for the LLM base URL (hooks + Python) |
| `MEMTREE_EMBED_URL` | *(unset)* | alias for the Ollama/embed base URL (hooks + Python) |

---

## Guarantees (enforced, not aspirational)

memTREE ships **28 invariants**, each backed by a test, hook, or type check (`tests/test_invariants.py`). The load-bearing ones:

- **Explicit project on every op** · **physical isolation** (0 foreign rows) · **no egress except a configured endpoint** · **no telemetry ever**
- **Supersede, never DELETE** · **one `(model, dim)` per DB** · **parameterized SQL only** · **secrets redacted before persist** · **retrieval imports no LLM**

---

## Benchmark — LongMemEval_S, retrieval only

All 500 questions of [LongMemEval](https://github.com/xiaowu0162/LongMemEval)'s main setting (about 40 sessions of chat history per question), measured on 2026-12-15 at commit `5cd5089`. Each question gets a fresh store holding its history, one memory per turn (a user message and the reply after it); the question is searched once, as of its date, with k = 10. No LLM is called at any point.

| Metric | Value |
|---|---|
| Questions | 500 (470 answerable, 30 abstention) |
| Session recall @1 / @5 / @10 | 0.904 / 0.947 / 0.953 |
| Turn recall @1 / @5 / @10 | 0.666 / 0.904 / 0.932 |
| Refusal accuracy (abstention questions) | 1/30 (3.3%) |
| Wrongly refused (answerable questions) | 6/470 (1.3%) |
| Search latency p50 / p95 | 1547 ms / 3983 ms |

- **Recall** counts a question as found when a session (or turn) holding its evidence is among the top k; a refusal counts as a miss. This is the official retrieval scoring, which skips the abstention questions.
- **Refusal** is memTREE's own addition. The threshold refuses on relevance, not on whether a question can be answered, and the abstention questions ask about things that sit close to real topics in the history, so memTREE returned matches for 29 of the 30. Deciding that those matches do not answer the question is left to the model reading them.
- **Setup:** `bge-m3` embeddings, the `bge-reranker-v2-m3` reranker, threshold 0.30, on an 18-core Apple Silicon Mac with Python 3.14; 96,084 history turns embedded, 238 minutes in all. Latency is one search, reranking included.
- **Reproduce** (about 4 hours):

```bash
uv sync --extra flag
uv run hf download xiaowu0162/longmemeval-cleaned longmemeval_s_cleaned.json --repo-type dataset --local-dir data/longmemeval
uv run python scripts/bench.py --longmemeval data/longmemeval/longmemeval_s_cleaned.json --out results.md
```

The data file's sha256 is `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`. `--limit 5` runs the first five questions as a quick check.

---

## Project layout

```
src/memtree/      core: store · retrieve · fusion · kg · embed · rerank · llm · mcp_server · cli
tests/            offline suite (stub embedder/reranker) + mechanical invariant checks
docker/           per-project Dockerfile + compose template
SETUP.md          install · CLI · MCP wiring · backup
```

---

## License

[Apache-2.0](LICENSE). Incorporates permissively-licensed ideas from **mem0** (Apache-2.0) and **mempalace** (MIT) — attributed per file and in [NOTICE](NOTICE).
