"""Per-project isolation: one <MEMTREE_HOME>/<project>.db per project.

Adapted from mempalace/backends/base.py:PalaceRef (MIT) — the id-is-isolation-key
contract, collapsed so isolation is the on-disk path alone.
"""

from __future__ import annotations

import re
from pathlib import Path

from .config import home_dir
from .errors import ProjectNameError

_VALID = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")


def validate_project(project: str) -> str:
    if not project or "/" in project or ".." in project or not _VALID.match(project):
        raise ProjectNameError(f"invalid project name: {project!r}")
    return project


def project_db_path(project: str) -> Path:
    validate_project(project)
    d = home_dir()
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{project}.db"
