"""memtree CLI — every command requires --project (isolation). User errors
(bad project name, invalid tier, out-of-order fact writes) print a one-line
message and exit 1; tracebacks are reserved for actual bugs."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from typing import Optional

from .capture import EVENTS, settings_block
from .capture import run as capture_run
from .core import MemTree
from .retrieve import weak_note
from .errors import MemTreeError
from .project import project_db_path, validate_project
from .schema import clock
from .redact import redact, scrub_fact
from .reflect import describe, describe_grounds
from .serialize import format_core
from .store import TIERS, Store


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="memtree", description="local per-project memory")
    sub = p.add_subparsers(dest="cmd", required=True)

    def with_project(sp):
        sp.add_argument("--project", required=True)

    a = sub.add_parser("add")
    with_project(a)
    a.add_argument("text")
    a.add_argument("--tier", default="episodic", choices=list(TIERS))
    a.add_argument("--source")
    a.add_argument("--infer", action="store_true")
    a.add_argument("--at", type=float)
    s = sub.add_parser("search")
    with_project(s)
    s.add_argument("query")
    s.add_argument("--k", type=int, default=8)
    s.add_argument("--tier")
    s.add_argument("--at", type=float, help="as-of query: only facts valid at this time")
    s.add_argument("--threshold", type=float, help="grounding cutoff (default: profile)")
    s.add_argument("--toon", action="store_true")
    g = sub.add_parser("get")
    with_project(g)
    g.add_argument("id")
    fo = sub.add_parser("forget")
    with_project(fo)
    fo.add_argument("id", nargs="?", help="memory id to invalidate")
    fo.add_argument("--predicate", help="invalidate all KG facts with this predicate")
    pu = sub.add_parser("purge", help="hard-remove a memory's text everywhere (audited)")
    with_project(pu)
    pu.add_argument("id", help="memory id to purge")
    pu.add_argument("--yes", action="store_true", help="required: purge cannot be undone")
    rc = sub.add_parser("reconcile")
    with_project(rc)
    rc.add_argument("observation")
    with_project(sub.add_parser("reflect", help="draw observations from recent memories (LLM)"))
    co = sub.add_parser("core", help="list the pinned project rules and proposed pins")
    co.add_argument("--project", required=True)
    co.add_argument("--approve", metavar="ID", help="make a proposed pin a pin (decision 27)")
    sub.add_parser("stats").add_argument("--project", required=True)
    sub.add_parser(
        "scan", help="list stored memories the redactor would now mask (read-only)"
    ).add_argument("--project", required=True)
    sub.add_parser("new-db").add_argument("--project", required=True)
    re = sub.add_parser("reembed")
    re.add_argument("--project", required=True)
    re.add_argument(
        "--missing", action="store_true", help="only memories with no vector (hook captures)"
    )
    sub.add_parser("checkpoint").add_argument("--project", required=True)
    u = sub.add_parser("up")
    u.add_argument("--project", required=True)
    u.add_argument("--no-run", action="store_true")
    sub.add_parser("mcp")  # run the stdio MCP server (project is per-call)
    hk = sub.add_parser("hook", help="handle a Claude Code hook event (its JSON on stdin)")
    hk.add_argument("event", help=", ".join(EVENTS))  # not `choices`: exit 2 blocks a turn
    sub.add_parser("hooks", help="print the hooks block for your Claude Code user settings")
    sub.add_parser(
        "models", help="download the configured models (the only command that does)"
    ).add_argument("action", choices=["pull"])
    ft = sub.add_parser("fact")
    with_project(ft)
    ft.add_argument("--subject", required=True)
    ft.add_argument("--predicate", required=True)
    ft.add_argument("--object", required=True, dest="obj")
    ft.add_argument("--at", type=float)
    ft.add_argument("--source")
    rf = sub.add_parser("recall")
    with_project(rf)
    rf.add_argument("--subject")
    rf.add_argument("--predicate")
    rf.add_argument("--at", type=float)
    tl = sub.add_parser("timeline")
    with_project(tl)
    tl.add_argument("--subject", required=True)
    return p


def _iso(t: object) -> str:
    """UTC ISO time, or the raw value for one datetime cannot hold: stores from before
    timestamps were validated can have a millisecond epoch in them, or text."""
    if not isinstance(t, (int, float)):
        return repr(t)
    try:
        return datetime.fromtimestamp(t, tz=timezone.utc).isoformat(timespec="seconds")
    except (ValueError, OverflowError, OSError):
        return f"{t:.0f}"


def _pull_models() -> None:
    """Download the configured models (decision 25). Every other load reads the local
    cache only (`HF_HUB_OFFLINE`), so this is the one command that reaches Hugging Face,
    and it sends nothing from any store. A missing backend fails here, never the stub."""
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ["MEMTREE_STRICT_EMBED"] = "1"
    from . import embed, rerank
    from .config import get_profile
    from .factory import requested_reranker

    name = get_profile().embedder
    if name == "stub":
        print("embedder stub: nothing to download")
    elif name == "nomic" or name.startswith("ollama:"):
        model = "nomic-embed-text" if name == "nomic" else name.split(":", 1)[1]
        print(f"embedder {name} runs in Ollama: fetch it with `ollama pull {model}`")
    else:
        embed.get_embedder(name)  # loads it, downloading what the cache lacks
        print(f"ready: {name}")
    if requested_reranker() == rerank.FlagReranker.name:
        try:
            rerank.FlagReranker()
        except Exception as e:  # noqa: BLE001 — named in the error, never swallowed
            raise MemTreeError(
                f"reranker {rerank.FlagReranker.name!r} unavailable: {e}. "
                "Install with `uv sync --extra flag`"
            ) from e
        print(f"ready: {rerank.FlagReranker.name}")


def _scan(project: str) -> None:
    """List the memories whose text or source the redactor would mask now: a store
    written before a rule existed can hold what it now catches (decision 26). Nothing
    here writes; each id is purged by hand, after a look."""
    path = project_db_path(validate_project(project))
    if not path.exists():
        raise MemTreeError(f"no store named {project!r}")
    hits = []
    # Read-only: no schema step, no WAL switch, no permission change (`Store` does those).
    con = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        for row in con.execute("SELECT id, text, source FROM memories ORDER BY rowid"):
            kinds = [
                k for v in (row["text"], row["source"]) if isinstance(v, str) for k in redact(v)[1]
            ]
            if kinds:
                hits.append(f"{row['id']}  {', '.join(dict.fromkeys(kinds))}")
    finally:
        con.close()
    if not hits:
        print("no stored text the redactor would mask")
        return
    print("\n".join(hits))
    print(f"purge each after a look: memtree purge --project {project} --yes <id>")


def main(argv: Optional[list[str]] = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.cmd == "up":
        from .docker_up import up

        try:
            up(args.project, run=not args.no_run)
        except (MemTreeError, subprocess.CalledProcessError) as e:
            print(f"memtree: {e}", file=sys.stderr)
            return 1
        return 0
    if args.cmd == "mcp":
        from .mcp_server import serve

        serve()
        return 0
    if args.cmd == "hook":  # never loads a model, never fails the turn (decision 22)
        out = capture_run(args.event, sys.stdin.read())
        if out:
            print(out)
        return 0
    if args.cmd == "hooks":
        print(json.dumps(settings_block(), indent=2))
        print(
            "memtree: paste this into ~/.claude/settings.json (merge it with any hooks there)",
            file=sys.stderr,
        )
        return 0
    if args.cmd in ("models", "scan"):
        try:
            _pull_models() if args.cmd == "models" else _scan(args.project)
        except MemTreeError as e:
            print(f"memtree: {e}", file=sys.stderr)
            return 1
        return 0
    if args.cmd == "core":  # a read or an approval: no model to load
        try:
            with Store(args.project) as store:
                if args.approve:
                    print(store.approve_pin(args.approve))
                    return 0
                print(format_core(store.core()))
                proposals = store.proposed()
                if proposals:
                    approve = f"memtree core --project {args.project} --approve <id>"
                    print()
                    print(
                        format_core(
                            proposals,
                            header=f"Proposed pins, NOT loaded until you approve one ({approve};"
                            " `memtree forget` withdraws it):",
                        )
                    )
        except MemTreeError as e:
            print(f"memtree: {e}", file=sys.stderr)
            return 1
        return 0

    try:
        mt = MemTree(args.project)
    except MemTreeError as e:
        print(f"memtree: {e}", file=sys.stderr)
        return 1
    try:
        if args.cmd == "add":
            ids = mt.add(
                args.text, tier=args.tier, source=args.source, infer=args.infer, at=args.at
            )
            print("\n".join(ids))
            if args.tier == "core":
                print(
                    "memtree: pinned; it loads into every session as a project rule "
                    "(`memtree forget` the id to unpin)",
                    file=sys.stderr,
                )
        elif args.cmd == "search":
            if args.k is not None and args.k <= 0:
                raise MemTreeError(f"k must be a positive integer, got {args.k}")
            res = mt.search(
                args.query, k=args.k, tier=args.tier, at=args.at, threshold=args.threshold
            )
            if res.refused:
                print("(no memory) " + (res.reason or ""))
            elif args.toon:
                print(weak_note(res) + mt.serialize(res.records))
            else:
                print(weak_note(res), end="")
                for r in res.records:
                    src = r.source or ""
                    print(f"[{r.score:.3f}] {r.text}")
                    print(f"  id={r.id} source={src} valid_from={r.valid_from:.0f}")
        elif args.cmd == "get":
            got = mt.get(args.id)
            print(describe_grounds(*mt.store.grounds(got.id)) + got.text if got else "(not found)")
        elif args.cmd == "forget":
            if args.predicate:
                ok = mt.forget(predicate=args.predicate)
            elif args.id:
                ok = mt.forget(args.id)
            else:
                raise MemTreeError("forget requires an id or --predicate")
            print("invalidated" if ok else "(not found or already invalid)")
        elif args.cmd == "purge":
            if not args.yes:
                raise MemTreeError(
                    f"purge removes {args.id} for good (no supersede, no undo), with every "
                    "identical copy of its text, the facts it states and the observations "
                    "drawn from them; re-run with --yes"
                )
            print("purged" if mt.purge(args.id) else "(not found)")
        elif args.cmd == "reconcile":
            ids = mt.reconcile(args.observation)
            print("\n".join(ids) if ids else "(nothing stored: the LLM found no lasting facts)")
        elif args.cmd == "reflect":
            print(describe(mt.reflect()))
        elif args.cmd == "fact":
            mt.set_fact(args.subject, args.predicate, args.obj, at=args.at, source=args.source)
            s, p, o = scrub_fact(args.subject, args.predicate, args.obj)
            print(f"{s} {p} -> {o}")
        elif args.cmd == "recall":
            facts = mt.recall_facts(subject=args.subject, predicate=args.predicate, at=args.at)
            print(
                "\n".join(f"{f['subject']} {f['predicate']} {f['object']}" for f in facts)
                or "(none)"
            )
        elif args.cmd == "timeline":
            rows = mt.timeline(args.subject)
            now = clock(mt.store.con)
            for f in rows:
                end, start = f["invalid_at"], f["valid_from"]
                try:
                    if end is not None and end <= max(now, start):
                        state = "ended"
                    else:
                        state = "planned" if start > now else "current"
                    until = ""
                    if end is not None and end > start:  # one that never held has no end
                        until = f" (until {_iso(end)})"
                except TypeError:  # text where a time goes: stores from before validation
                    state, until = "?", "" if end is None else f" (until {_iso(end)})"
                print(f"[{state}] {f['subject']} {f['predicate']} {f['object']}{until}")
            if not rows:
                print("(none)")
        elif args.cmd == "reembed" and args.missing:
            missing = getattr(mt.embedder, "fallback_for", None)
            if missing:
                raise MemTreeError(
                    f"refusing to embed with the offline stub: {missing!r} is unavailable and "
                    "the stub is only standing in for it. Install that backend first"
                )
            n = mt.embed_missing()
            print(f"embedded {n} memories that had no vector -> {mt.stats()['embedder']}")
        elif args.cmd == "reembed":
            n = mt.reembed()
            print(f"re-embedded {n} memories -> {mt.stats()['embedder']}")
        elif args.cmd == "checkpoint":
            mt.checkpoint()
            print(f"checkpointed: {mt.stats()['db']} (safe to `cp` now)")
        elif args.cmd == "stats":
            print(json.dumps(mt.stats(), indent=2))
        elif args.cmd == "new-db":
            print(f"ready: {mt.stats()['db']}")
    except MemTreeError as e:
        print(f"memtree: {e}", file=sys.stderr)
        return 1
    finally:
        mt.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
