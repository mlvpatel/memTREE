"""Per-project isolation: one <MEMTREE_HOME>/<project>.db per project.

Adapted from mempalace/backends/base.py:PalaceRef (MIT) — the id-is-isolation-key
contract, collapsed so isolation is the on-disk path alone.
"""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
import stat
import sys
from contextlib import closing
from pathlib import Path
from typing import Optional

from .config import home_dir
from .errors import CrossProjectAccessError, ProjectNameError

_VALID = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_MAX_NAME = 64  # what _VALID allows
_PATH_TAG_LEN = 12  # hex digits of the folder-path hash in a folder-bound name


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


def sanitize_project(name: str) -> str:
    """Turn a directory name into a valid project id (`My App` -> `my-app`)."""
    slug = re.sub(r"[^a-z0-9._-]+", "-", name.strip().lower()).strip("-._")[:64]
    if not _VALID.match(slug):
        raise ProjectNameError(
            f"cannot derive a project name from the folder name {name!r}; set MEMTREE_PROJECT"
        )
    return slug


def host_project(folder: Optional[Path] = None) -> str:
    """Which project this process is bound to.

    The HOST decides — never the model. An MCP tool argument naming the project
    lets a prompt-injected model read another project's memories, which defeats
    the isolation the file layout provides. `MEMTREE_PROJECT` wins; otherwise
    the folder the harness launched the server in (or `folder`, for a capture
    hook): its name plus a hash of its full path, because two repos called
    `backend` are still two projects.
    """
    explicit = os.environ.get("MEMTREE_PROJECT")
    if explicit:
        return validate_project(explicit.strip())
    # ponytail: keyed on the path, so a moved folder starts a new store; set
    # MEMTREE_PROJECT to keep one. Git-aware identity comes with schema v2.
    cwd = Path.cwd() if folder is None else folder
    name = sanitize_project(cwd.name)
    tag = hashlib.sha256(os.fsencode(cwd)).hexdigest()[:_PATH_TAG_LEN]
    bound = validate_project(f"{name[: _MAX_NAME - _PATH_TAG_LEN - 1]}-{tag}")
    if not (home_dir() / f"{bound}.db").exists() and _holds_memories(home_dir() / f"{name}.db"):
        raise ProjectNameError(
            f"an older store named {name!r} already exists and may belong to this folder, "
            f"whose own store would be {bound!r}. If it does, set MEMTREE_PROJECT={name} in "
            "this folder's own MCP config (never in one shared by all folders: that would put "
            f"them all in one store). If not, run `memtree new-db --project {bound}` once"
        )
    return bound


def _holds_memories(db: Path) -> bool:
    """True if a store has any content — or cannot be read, since then it cannot
    be shown to be empty. Opens read-write because a WAL db without its sidecar
    files can refuse a read-only open; `mode=rw` never creates the file."""
    if not db.exists():
        return False
    try:
        with closing(sqlite3.connect(f"{db.resolve().as_uri()}?mode=rw", uri=True)) as con:
            query = "SELECT EXISTS(SELECT 1 FROM memories) OR EXISTS(SELECT 1 FROM edges)"
            return bool(con.execute(query).fetchone()[0])
    except sqlite3.Error:
        return True


def project_db_path(project: str) -> Path:
    validate_project(project)
    d = home_dir()
    d.mkdir(parents=True, exist_ok=True)
    _restrict(d, DIR_MODE)
    return d / f"{project}.db"


def dropped_log(project: str) -> Path:
    """Beside the store: one line (time, event) per turn a capture hook dropped because
    the store stayed busy. It holds no memory text, so it survives `purge`."""
    return project_db_path(project).with_suffix(".dropped")
