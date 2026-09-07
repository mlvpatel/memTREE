---
name: mcp-server
description: memTREE MCP server + CLI
---
# mcp-server

Expose memory_add/search/get/forget/reconcile/fact/recall/timeline/stats/checkpoint/reembed over **stdio JSON-RPC** (there is no HTTP MCP). Each tool takes an explicit `project`. If `MEMTREE_PROJECTS` is set, unknown projects are rejected. Also a `memtree` CLI mirroring the tools. Serialize uniform result rows to TOON.
