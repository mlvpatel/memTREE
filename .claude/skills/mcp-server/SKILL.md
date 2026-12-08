---
name: mcp-server
description: Use when adding, renaming or changing an MCP tool or `memtree` CLI command (mcp_server.py, cli.py), or touching how the server binds its project.
user-invocable: false
---
# mcp-server

Expose memory_add/search/get/forget/reconcile/fact/recall/timeline/stats/checkpoint/reembed over **stdio JSON-RPC** (there is no HTTP MCP). The host binds the project (`MEMTREE_PROJECT`, else the launch folder's name plus a hash of its full path); a tool call that names a different `project` is refused. If `MEMTREE_PROJECTS` is set, a project outside it is rejected. Also a `memtree` CLI mirroring the tools. Serialize uniform result rows to TOON.
