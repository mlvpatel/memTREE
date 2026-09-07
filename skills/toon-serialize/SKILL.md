---
name: toon-serialize
description: TOON serialization for retrieved rows
---
# toon-serialize

Render a uniform list of retrieved records to TOON (`records[N]{id,tier,text,valid_from,source}:` + rows) to cut prompt tokens ~30-60%. Gate on uniformity (≥2 rows); fall back to minified JSON for nested/tiny sets. Never store TOON — it's prompt-time only.
