---
name: toon-serialize
description: Use when changing serialize.py or how retrieved rows are formatted for a prompt (TOON vs minified JSON).
user-invocable: false
---
# toon-serialize

Render a uniform list of retrieved records to TOON (`records[N]{id,tier,text,valid_from,source}:` + rows) to cut prompt tokens ~30-60%. Gate on uniformity (≥2 rows); fall back to minified JSON for nested/tiny sets. Never store TOON — it's prompt-time only.
