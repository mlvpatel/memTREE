---
name: toon-serialize
description: TOON serialization for retrieved rows
---
# toon-serialize

Render a uniform list of retrieved records to TOON (`records[N]{id,tier,text,ts}:` + rows) to cut prompt tokens ~30-60%. Gate on uniformity; fall back to minified JSON for nested/tiny sets. Never store TOON — it's prompt-time only.
