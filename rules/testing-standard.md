# Testing standard

- **pytest**, offline only — no network in tests (mock the LLM/embedding client).
- Property/fuzz tests for the parser + retrieval ranking (hypothesis welcome).
- Retrieval-quality bench: a small gold set per tier; assert recall@k + correct-refusal.
- Determinism: given a fixed embedding, search results are stable.
- Coverage gate ≥ 85% on the core module.
