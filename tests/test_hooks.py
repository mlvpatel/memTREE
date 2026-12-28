"""The Claude Code hooks in hooks/ are enforcement, so they are tested like code.
Each runs the way Claude Code runs it: JSON on stdin, verdict in the exit code or
on stdout. `uv` is replaced by a recorder, so no test starts a nested suite."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

# The hooks are bash scripts for Claude Code on POSIX shells.
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="bash hooks: POSIX only")

HOOKS = Path(__file__).parent.parent / "hooks"


def _run(script: str, payload: dict, **env: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(HOOKS / script)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        env={**os.environ, **env},
    )


# --- guard-destructive.sh: ask before what cannot be undone ------------------
ASK = {
    "G-01 cli": "uv run memtree purge --project x id1 --yes",
    "G-02 venv binary": ".venv/bin/memtree purge --project x id1",
    "G-03 module": "uv run python -m memtree.cli purge --project x id1 --yes",
    "G-04 quoted program": "uv run 'memtree' purge --project x id1 --yes",
    "G-05 quoted subcommand": 'uv run memtree "purge" --project x id1 --yes',
    "G-06 escaped letter": "uv run memtree pur\\ge --project x id1 --yes",
    "G-07 split over lines": "uv run memtree \\\n  purge --project x id1",
    "G-08 cli main()": (
        "uv run python -c \"from memtree.cli import main; main(['purge','id1','--yes'])\""
    ),
    "G-09 python api": "python3 -c \"from memtree.core import MemTree; MemTree('x').purge('id1')\"",
    "G-10 python heredoc": "uv run python - <<'EOF'\nmt.purge(mid)\nEOF",
    "G-11 rm db": "rm -f ~/.memtree/memtree.db",
    "G-12 rm home": "rm -rf ~/.memtree",
    "G-13 rm wal": "cd /tmp && rm a.db-wal",
    "G-14 rm by path": "/bin/rm ~/.memtree/x.db",
    "G-15 rm by variable": 'rm -rf "$MEMTREE_HOME"',
    "G-16 push": "git push origin main",
    "G-17 push elsewhere": "git -C /some/repo -c core.pager=cat push --tags",
    "G-18 push after cd": "cd repo && git push",
    "G-19 push, path with spaces": 'git -C "/Users/me/My Repo" push origin main',
    "G-20 push, quoted config": 'git -c user.name="A B" push',
    "G-21 push, substituted path": 'git -C "$(git rev-parse --show-toplevel)" push',
    "G-22 subtree push": "git subtree push --prefix=docs origin gh-pages",
    "G-23 rm after cd": "cd ~/.memtree && rm -f *",
    "G-24 rm through xargs": "ls ~/.memtree/*.db | xargs rm",
    "G-25 rmtree": "python3 -c \"import shutil; shutil.rmtree('/Users/me/.memtree')\"",
}
PASS = {
    "P-01 search for purge": "grep -rn memtree src | grep purge",
    "P-02 coverage run": "uv run pytest --cov=memtree -k purge",
    "P-03 purge tests": "uv run python -m pytest tests/test_purge.py",
    "P-04 search for the call": 'grep -n "\\.purge(" src/memtree/core.py',
    "P-05 search a venv": 'grep -rn ".purge(" .venv/lib/python3.12/site-packages',
    "P-06 list stores": "ls ~/.memtree/",
    "P-07 read a store": "sqlite3 ~/.memtree/memtree.db .tables",
    "P-08 ruff format": "uv run ruff format --check src",
    "P-09 stats": "uv run memtree stats --project memtree",
    "P-10 git status": "git status --short",
    "P-11 git stash push": "git stash push -m wip",
    "P-12 push in a name": "git log --oneline -- docs/git-push.md",
    "P-13 stash push, no pager": "git --no-pager stash push",
    "P-14 push in a setting": "git -c push.default=simple status",
    "P-15 push in a message": 'git commit -m "docs: explain when git push asks"',
    "P-16 rm elsewhere": "rm -r build dist",
}


def _verdict(command: str) -> str:
    out = _run("guard-destructive.sh", {"tool_input": {"command": command}})
    assert out.returncode == 0, out.stderr
    if not out.stdout:
        return "pass"
    return json.loads(out.stdout)["hookSpecificOutput"]["permissionDecision"]


@pytest.mark.parametrize("command", ASK.values(), ids=ASK.keys())
def test_guard_asks_before_irreversible_commands(command):
    assert _verdict(command) == "ask"


@pytest.mark.parametrize("command", PASS.values(), ids=PASS.keys())
def test_guard_leaves_ordinary_commands_alone(command):
    assert _verdict(command) == "pass"


# --- no-cloud-egress.sh: only this machine is local (decision 25) -----------
EGRESS_ENV = ("MEMTREE_ALLOW_HOSTS", "MEMTREE_LLM_ENDPOINT", "OLLAMA_URL", "MEMTREE_EMBED_URL")
OFF_MACHINE = {
    "E-01 lan 192.168/16": "curl http://192.168.1.20:11434/api/tags",
    "E-02 lan 10/8": "curl -s https://10.0.0.5/v1/models",
    "E-03 lan 172.16/12": "curl http://172.20.0.3:8080/",
    "E-04 tailscale 100.64/10": "wget http://100.100.1.2:8080/",
    "E-05 any address": "curl http://0.0.0.0:8000/",
    "E-06 public name": "curl https://api.example.com/v1/chat",
    "E-07 public ipv6": "curl http://[2001:db8::1]:8080/",
    "E-08 loopback lookalike name": "curl http://127.0.0.1.nip.io/",
}
ON_MACHINE = {
    "L-01 127.0.0.1": "curl http://127.0.0.1:11434/api/tags",
    "L-02 rest of 127/8": "curl http://127.1.2.3:8080/",
    "L-03 localhost": "curl http://localhost:8080/health",
    "L-04 ipv6 loopback": "curl http://[::1]:11434/api/tags",
    "L-05 no url": "ls -la ~/.memtree",
}


def _egress(command: str, **env: str) -> subprocess.CompletedProcess:
    """Run the hook with none of the developer's own endpoints leaking in."""
    clean = dict.fromkeys(EGRESS_ENV, "")
    return _run("no-cloud-egress.sh", {"tool_input": {"command": command}}, **{**clean, **env})


@pytest.mark.parametrize("command", OFF_MACHINE.values(), ids=OFF_MACHINE.keys())
def test_egress_hook_blocks_every_host_off_this_machine(command):
    out = _egress(command)
    assert out.returncode == 2, out.stderr
    assert "MEMTREE_ALLOW_HOSTS" in out.stderr
    assert "RFC1918" not in out.stderr


@pytest.mark.parametrize("command", ON_MACHINE.values(), ids=ON_MACHINE.keys())
def test_egress_hook_lets_loopback_through(command):
    assert _egress(command).returncode == 0


@pytest.mark.parametrize(
    "env",
    [
        {"MEMTREE_ALLOW_HOSTS": "192.168.1.20"},
        {"MEMTREE_ALLOW_HOSTS": "api.example.com,192.168.1.20"},  # comma, as the runtime reads it
        {"MEMTREE_ALLOW_HOSTS": "http://192.168.1.20:11434"},
        {"OLLAMA_URL": "http://192.168.1.20:11434"},
    ],
    ids=["bare", "comma list", "url token", "configured endpoint"],
)
def test_egress_hook_lets_an_allowlisted_lan_host_through(env):
    assert _egress("curl http://192.168.1.20:11434/api/tags", **env).returncode == 0


# --- hooks/hooks.json: every hook is wired, wherever the repo lives ----------
def test_every_hook_is_wired_and_runs_from_a_path_with_a_space(tmp_path):
    """An unquoted path made `bash` exit 127, which Claude Code does not treat as a
    block: every hook was silently off for a repo under e.g. `~/My Projects`."""
    repo_link = tmp_path / "my repo"
    repo_link.symlink_to(HOOKS.parent)
    hooks = json.loads((HOOKS / "hooks.json").read_text())["hooks"]
    commands = [h["command"] for groups in hooks.values() for g in groups for h in g["hooks"]]

    for script in HOOKS.glob("*.sh"):
        assert any(script.name in c for c in commands), f"{script.name} is not wired"
    for command in commands:
        out = subprocess.run(
            ["sh", "-c", command],
            input=json.dumps({"stop_hook_active": True}),  # every hook lets this through
            capture_output=True,
            text=True,
            env={**os.environ, "CLAUDE_PROJECT_DIR": str(repo_link)},
        )
        assert out.returncode == 0, f"{command}: {out.stderr}"


def test_local_settings_wire_the_tracked_hooks():
    """.claude/settings.json is local-only; where it exists it wires hooks/hooks.json exactly."""
    settings = HOOKS.parent / ".claude" / "settings.json"
    if not settings.exists():
        pytest.skip(".claude/settings.json is local-only (not tracked)")
    tracked = json.loads((HOOKS / "hooks.json").read_text())["hooks"]
    assert json.loads(settings.read_text())["hooks"] == tracked


# --- a `uv` that records its arguments, and fails when told to ---------------
class FakeUv:
    def __init__(self, folder: Path) -> None:
        self.log, self._broken = folder / "uv.log", folder / "uv.broken"
        bin_dir = folder / "bin"
        bin_dir.mkdir()
        script = bin_dir / "uv"
        script.write_text(
            f'#!/bin/sh\necho "$@" >> "{self.log}"\n[ -e "{self._broken}" ] || exit 0\n'
            f'case "$*" in *"$(cat "{self._broken}")"*) echo "a check failed"; exit 1 ;; esac\n'
        )
        script.chmod(0o755)
        self.path = f"{bin_dir}{os.pathsep}{os.environ['PATH']}"

    def fail_on(self, tool: str) -> None:
        self._broken.write_text(tool)

    def calls(self) -> list[str]:
        return self.log.read_text().splitlines() if self.log.exists() else []


@pytest.fixture
def uv(tmp_path) -> FakeUv:
    return FakeUv(tmp_path)


@pytest.fixture
def repo(tmp_path) -> Path:
    root = tmp_path / "my repo"  # a space, as real paths have
    (root / "src").mkdir(parents=True)
    (root / "src" / "a.py").write_text("x = 1\n")
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
    for args in (["init", "-q"], ["add", "."], ["commit", "-qm", "start"]):
        subprocess.run([*git, *args], cwd=root, check=True)
    return root


def _offline(calls: list[str]) -> bool:
    """No hook may reach PyPI or rewrite uv.lock on its own."""
    return all("--frozen" in c and "--offline" in c for c in calls)


# --- post-edit-format.sh: only the edited file, only in this repo ------------
def _edited(path: Path, repo: Path, uv: FakeUv) -> subprocess.CompletedProcess:
    payload = {"tool_input": {"file_path": str(path)}}
    return _run("post-edit-format.sh", payload, CLAUDE_PROJECT_DIR=str(repo), PATH=uv.path)


def test_format_hook_handles_a_python_file_in_the_repo(repo, uv):
    out = _edited(repo / "src" / "a.py", repo, uv)
    assert out.returncode == 0
    assert len(uv.calls()) == 2 and _offline(uv.calls())
    assert all(c.endswith(f"-- {repo}/src/a.py") for c in uv.calls())  # that file, nothing else


def test_format_hook_ignores_other_files(repo, uv, tmp_path):
    for other in (repo / "README.md", tmp_path / "elsewhere.py", Path(f"{repo}-two/a.py")):
        assert _edited(other, repo, uv).returncode == 0
    assert uv.calls() == []


def test_format_hook_hands_lint_errors_back(repo, uv):
    uv.fail_on("ruff check")
    out = _edited(repo / "src" / "a.py", repo, uv)
    assert out.returncode == 2 and "a check failed" in out.stderr


# --- done-gate.sh: a turn cannot end with the checks failing -----------------
def _stop(repo: Path, uv: FakeUv, *, retrying: bool = False) -> subprocess.CompletedProcess:
    payload = {"stop_hook_active": retrying}
    return _run("done-gate.sh", payload, CLAUDE_PROJECT_DIR=str(repo), PATH=uv.path)


def test_done_gate_skips_when_code_is_unchanged(repo, uv):
    assert _stop(repo, uv).returncode == 0
    assert uv.calls() == []


def test_done_gate_passes_when_the_checks_pass(repo, uv):
    (repo / "src" / "a.py").write_text("x = 2\n")
    assert _stop(repo, uv).returncode == 0
    ran = " ".join(uv.calls())
    assert all(tool in ran for tool in ("ruff check", "mypy", "pytest")) and _offline(uv.calls())


@pytest.mark.parametrize("tool", ["ruff check", "mypy", "pytest"])
def test_done_gate_blocks_on_any_failing_check_then_lets_go(tool, repo, uv):
    uv.fail_on(tool)
    (repo / "src" / "new.py").write_text("x = 1\n")  # untracked files count as changes
    out = _stop(repo, uv)
    assert out.returncode == 2 and "a check failed" in out.stderr
    assert _stop(repo, uv, retrying=True).returncode == 0  # one retry, never a loop
