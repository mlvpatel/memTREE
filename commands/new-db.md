---
description: Initialize an isolated memory DB for a project.
argument-hint: [project-name]
allowed-tools: Bash, Read, Write
---
# /new-db
Create `$MEMTREE_HOME/$ARGUMENTS.db` with the sqlite-vec + FTS5 schema. Never touch other projects' DBs.

$ARGUMENTS
