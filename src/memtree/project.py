"""Per-project isolation: one <MEMTREE_HOME>/<project>.db per project.

Adapted from mempalace/backends/base.py:PalaceRef (MIT) — the id-is-isolation-key
contract, collapsed so isolation is the on-disk path alone.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Optional

from .config import home_dir
from .errors import CrossProjectAccessError, ProjectNameError

_VALID = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")


def allowed_projects() -> Optional[set[str]]:
    """MEMTREE_PROJECTS allowlist. None = unset (no restriction). Empty set = fail closed."""
    raw = os.environ.get("MEMTREE_PROJECTS")
    if raw is None:
        return None
    return {p.strip() for p in raw.split(",") if p.strip()}


def validate_project(project: str) -> str:
    if not project or "/" in project or ".." in project or not _VALID.match(project):
        raise ProjectNameError(f"invalid project name: {project!r}")
    allow = allowed_projects()
    if allow is not None and project not in allow:
        raise CrossProjectAccessError(
            f"project {project!r} is not in MEMTREE_PROJECTS allowlist"
        )
    return project


def project_db_path(project: str) -> Path:
    validate_project(project)
    d = home_dir()
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{project}.db"
