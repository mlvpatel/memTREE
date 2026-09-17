"""Per-project isolation: one <MEMTREE_HOME>/<project>.db per project.

Adapted from mempalace/backends/base.py:PalaceRef (MIT) — the id-is-isolation-key
contract, collapsed so isolation is the on-disk path alone.
"""

from __future__ import annotations

import os
import re
import stat
import sys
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
        raise CrossProjectAccessError(f"project {project!r} is not in MEMTREE_PROJECTS allowlist")
    return project


DIR_MODE = 0o700  # only the owner may even traverse into the memory store
DB_MODE = 0o600


def _restrict(path: Path, mode: int) -> None:
    """Tighten permissions if they are looser than `mode`.

    Warns instead of raising: a network share or a mounted volume can refuse
    chmod, and refusing to open the db there would be worse than the warning.
    """
    try:
        if stat.S_IMODE(path.stat().st_mode) & ~mode:
            path.chmod(mode)
    except OSError as e:
        print(
            f"memTREE: WARNING — could not restrict {path} to {oct(mode)} ({e}); "
            "other users on this machine may be able to read stored memories.",
            file=sys.stderr,
        )


def restrict_db_files(path: Path) -> None:
    """0600 on the db and its WAL sidecars — `-wal` holds committed rows too."""
    for p in (path, Path(f"{path}-wal"), Path(f"{path}-shm")):
        if p.exists():
            _restrict(p, DB_MODE)


def project_db_path(project: str) -> Path:
    validate_project(project)
    d = home_dir()
    d.mkdir(parents=True, exist_ok=True)
    _restrict(d, DIR_MODE)
    return d / f"{project}.db"
