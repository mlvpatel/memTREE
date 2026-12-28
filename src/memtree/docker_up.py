"""`memtree up <project>` — render the per-project compose file and (optionally)
build the image. Each project gets its OWN named volume `memtree_<project>`, so
isolation is physical at the Docker layer too (rules/RULES.md I2). No ports are
published; the container speaks MCP over stdio via `docker compose run --rm -i`.
"""

from __future__ import annotations

import shutil
import string
import subprocess
from pathlib import Path

from .config import home_dir
from .project import validate_project

_PKG_ROOT = Path(__file__).resolve().parent  # .../src/memtree
_REPO_ROOT = _PKG_ROOT.parent.parent  # repo root (contains docker/)
_TEMPLATE = _REPO_ROOT / "docker" / "compose.template.yml"


def render_compose(project: str) -> str:
    """Substitute the structural placeholders (PROJECT, CONTEXT). Runtime `${VAR:-x}`
    entries are left for docker compose to resolve."""
    validate_project(project)
    tpl = string.Template(_TEMPLATE.read_text())
    return tpl.safe_substitute(PROJECT=project, CONTEXT=str(_REPO_ROOT))


def compose_path(project: str) -> Path:
    d = home_dir() / "compose"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{project}.compose.yml"


def write_compose(project: str) -> Path:
    p = compose_path(project)
    p.write_text(render_compose(project))
    return p


def up(project: str, *, run: bool = True) -> Path:
    """Write the compose file; build the image if docker is available and run=True.
    Always prints the exact stdio command an MCP client should launch."""
    path = write_compose(project)
    proj = f"memtree_{project}"
    build = ["docker", "compose", "-f", str(path), "-p", proj, "build"]
    client = ["docker", "compose", "-f", str(path), "-p", proj, "run", "--rm", "-i", "memtree"]

    have_docker = bool(shutil.which("docker"))
    print(f"rendered compose: {path}")
    print(f"project volume:   {proj}  (isolated; never shared)")
    if run and have_docker:
        subprocess.run(build, check=True)
        print("image built.")
    elif not have_docker:
        print("docker not found — build later with:\n  " + " ".join(build))
    print("MCP client command (stdio):\n  " + " ".join(client))
    return path


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - thin wrapper
    import argparse

    p = argparse.ArgumentParser(prog="memtree up", description="render per-project docker compose")
    p.add_argument("--project", required=True)
    p.add_argument("--no-run", action="store_true", help="render only; do not build the image")
    a = p.parse_args(argv)
    up(a.project, run=not a.no_run)
    return 0
