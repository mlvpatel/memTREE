# Workflow: release
1. /test green (offline). 2. /bench meets targets. 3. Update CHANGELOG + memory/progress.md.
4. Build the per-project Docker image + compose template (one volume/db per project). 5. Tag, conventional commit.
