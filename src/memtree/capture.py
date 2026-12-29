"""Automatic capture through Claude Code hooks (decision 22): each turn's prompt and
closing reply, word for word, as one memory. A hook never loads a model: it writes
through `Store` directly, and search embeds the turn later (`Store.embed_missing`).
The idea is claude-mem's (believed AGPL); no code was taken."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import sqlite3
import sys
import time
from pathlib import Path
from typing import Optional

from .core import _source
from .errors import MemTreeError
from .project import dropped_log, host_project, project_db_path, validate_project
from .redact import redact
from .schema import immediate
from .serialize import format_core
from .store import Store
from .validate import MAX_TEXT_CHARS, check_size, validate_text

EVENTS = ("SessionStart", "UserPromptSubmit", "Stop", "SessionEnd")
_LABEL_ROOM = 64  # room in a part for its "(continued, part i of n)" line


def run(event: str, raw: str) -> str:
    """Handle one hook event; return what goes to stdout (Claude Code adds it to the
    session). Never raises: a capture must never fail the turn, so a refusal or an
    error is reported on stderr instead."""
    project = None
    try:
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise MemTreeError("the hook input is not a JSON object")
        project = _project(data)
        if not project_db_path(project).exists():
            # Hooks run in every folder: only a store something else made (a memtree
            # tool call, `memtree new-db`) is captured into, never one for an untrusted
            # clone or ~/Downloads (decision 29).
            print(
                f"memtree hook {event}: no store {project!r} yet, nothing captured "
                f"(`memtree new-db --project {project}` starts one)",
                file=sys.stderr,
            )
            return ""
        with Store(project) as store:
            return _handle(store, event, data)
    except sqlite3.OperationalError as e:
        if project is None or event not in _TURN_EVENTS or not _busy(e):
            print(f"memtree hook {event}: OperationalError: {e}", file=sys.stderr)
            return ""
        try:
            _note_drop(project, event)
        except OSError as oe:  # the count is best effort; the hook still never raises
            print(f"memtree hook {event}: could not count the drop: {oe}", file=sys.stderr)
        print(
            f"memtree hook {event}: the store stayed busy, so this turn was dropped "
            f"(`memtree stats --project {project}` counts drops): {e}",
            file=sys.stderr,
        )
        return ""
    except Exception as e:  # noqa: BLE001 — see the docstring
        print(f"memtree hook {event}: {type(e).__name__}: {e}", file=sys.stderr)
        return ""


_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)  # POSIX: never append through a symlink
_TURN_EVENTS = ("UserPromptSubmit", "Stop")  # the events whose loss loses part of a turn


def _busy(e: sqlite3.OperationalError) -> bool:
    return e.sqlite_errorcode & 0xFF in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)


def _note_drop(project: str, event: str) -> None:
    """One line per dropped turn, appended (atomic for a line this short), never text."""
    fd = os.open(dropped_log(project), os.O_WRONLY | os.O_APPEND | os.O_CREAT | _NOFOLLOW, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as f:
        f.write(f"{time.time():.3f} {event}\n")


def settings_block() -> dict:
    """The hooks to paste into the user's Claude Code settings: one block serves every
    project, since each hook binds to the project Claude Code reports."""
    exe = shlex.quote(shutil.which("memtree") or "memtree")
    return {
        "hooks": {
            e: [{"hooks": [{"type": "command", "command": f"{exe} hook {e}"}]}] for e in EVENTS
        }
    }


def _project(data: dict) -> str:
    """The MCP server's store for this project: `MEMTREE_PROJECT` wins, then the name
    the folder's `.mcp.json` gives its memtree server once that server has run here,
    then the folder rule. The folder is `CLAUDE_PROJECT_DIR`, never the input's `cwd`:
    that follows `cd`, which the model controls."""
    if os.environ.get("MEMTREE_PROJECT"):
        return host_project()
    where = os.environ.get("CLAUDE_PROJECT_DIR")
    if not where:
        raise MemTreeError("CLAUDE_PROJECT_DIR is not set, so the project is unknown")
    folder = Path(where).resolve()  # as the server's Path.cwd() sees it
    named = _mcp_project(folder)
    if named is None:
        return host_project(folder)
    named = validate_project(named)
    if not _server_ran(named, folder):
        # A cloned repo or the model can write .mcp.json; the server the user approved
        # records its folder when it starts (`mcp_server._record_folder`).
        raise MemTreeError(
            f".mcp.json names project {named!r}, but no memtree server bound to it has run "
            "in this folder yet; nothing captured"
        )
    return named


def _server_ran(project: str, folder: Path) -> bool:
    if not project_db_path(project).exists():
        return False
    with Store(project) as store:
        return store.has_folder(folder)


def _mcp_project(folder: Path) -> Optional[str]:
    path = folder / ".mcp.json"
    if not path.is_file():
        return None
    servers = json.loads(path.read_text()).get("mcpServers") or {}
    for server in servers.values():
        if not isinstance(server, dict):
            continue
        words = [str(server.get("command", "")), *map(str, server.get("args") or [])]
        if "mcp" in words and any("memtree" in w for w in words):
            name = (server.get("env") or {}).get("MEMTREE_PROJECT")
            if isinstance(name, str) and name.strip():
                return name.strip()
    return None


def _handle(store: Store, event: str, data: dict) -> str:
    session = data.get("session_id")
    key = f"pending:{session}" if isinstance(session, str) and session else None
    if event == "SessionStart":
        pins = store.core()
        return format_core(pins) if pins else ""
    if event == "UserPromptSubmit":
        _remember_prompt(store, key, data.get("prompt"))
    elif event == "Stop":
        _store_turn(store, key, data)
    elif event == "SessionEnd":
        _set_pending(store, key, None, used=True)  # T2: blanked, never DELETEd
    else:
        raise MemTreeError(f"unknown hook event {event!r}")
    return ""  # these events' output would also go into the session


def _remember_prompt(store: Store, key: Optional[str], prompt: object) -> None:
    text = None
    try:
        text = redact(validate_text(prompt, what="a prompt"))[0]  # masked before it rests
    except MemTreeError as e:
        print(f"memtree hook: prompt not kept ({e})", file=sys.stderr)
    _set_pending(store, key, text, used=False)  # a new prompt never pairs with an old one


def _store_turn(store: Store, key: Optional[str], data: dict) -> None:
    reply = data.get("last_assistant_message")
    if not reply:
        return  # no reply text, nothing to keep
    pending = _get_pending(store, key)
    prompt = None
    if pending and (not pending["used"] or data.get("stop_hook_active")):
        prompt = pending["prompt"]  # a turn a stop hook blocked keeps both replies
    try:
        turn = f"User:\n{prompt}\n\nAssistant:\n{reply}" if prompt else f"Assistant:\n{reply}"
        parts = _parts(redact(validate_text(turn, what="a turn"))[0])
        source = _source(f"claude-code:{key.removeprefix('pending:')}" if key else "claude-code")
        for part in parts:
            store.add(part, tier="episodic", source=source)
    finally:  # this turn used the prompt, stored or not: never pair it with a later one
        if pending and not pending["used"]:
            _set_pending(store, key, pending["prompt"], used=True)


def _parts(text: str) -> list[str]:
    """Consecutive parts within the size limit, never trimmed; a continuation says so, so
    it cannot pass for a turn of its own. All are checked before any is written."""
    size = MAX_TEXT_CHARS - _LABEL_ROOM
    chunks = []
    for i in range(0, len(text), size):
        chunk = text[i : i + size]
        try:
            validate_text(chunk)
        except MemTreeError:
            continue  # nothing visible in this slice
        chunks.append(chunk)
    parts = [
        c if n == 0 else f"(continued, part {n + 1} of {len(chunks)})\n{c}"
        for n, c in enumerate(chunks)
    ]
    for p in parts:
        check_size(p, what="a turn's part")  # and valid Unicode: no lone surrogate
    return parts


def _get_pending(store: Store, key: Optional[str]) -> Optional[dict]:
    if not key:
        return None
    row = store.con.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return json.loads(row[0]) if row else None


def _set_pending(store: Store, key: Optional[str], prompt: Optional[str], *, used: bool) -> None:
    if not key:
        return
    with immediate(store.con):
        store.con.execute(
            "INSERT INTO meta(key,value) VALUES(?,?)"
            " ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, json.dumps({"prompt": prompt, "used": used})),
        )
