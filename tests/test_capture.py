"""Automatic capture through Claude Code hooks (decision 22)."""

import io
import json

import pytest

from memtree.cli import main
from memtree.core import MemTree
from memtree.mcp_server import _record_folder
from memtree.project import host_project, project_db_path
from memtree.store import Store
from memtree.validate import MAX_TEXT_CHARS


@pytest.fixture
def bound(monkeypatch):
    monkeypatch.setenv("MEMTREE_PROJECT", "cap")
    Store("cap").close()  # capture writes only into a store that exists (decision 29)
    return "cap"


@pytest.mark.parametrize(
    "event, fields",
    [
        ("SessionStart", {}),
        ("UserPromptSubmit", {"prompt": "hi"}),
        ("Stop", {"last_assistant_message": "done"}),
        ("SessionEnd", {}),
    ],
)
@pytest.mark.parametrize("named", [False, True])
def test_a_hook_never_creates_a_store(monkeypatch, capsys, tmp_path, event, fields, named):
    """User-scope hooks made a store for every folder Claude Code opened, an untrusted
    clone or ~/Downloads included, and kept every turn there (decision 29)."""
    folder = tmp_path / "downloads"
    folder.mkdir()
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(folder))
    if named:
        monkeypatch.setenv("MEMTREE_PROJECT", "never-made")
    project = "never-made" if named else host_project(folder)
    code, out, _ = _hook(monkeypatch, capsys, event, **fields)
    assert (code, out) == (0, "")
    assert not project_db_path(project).exists()


def _hook(monkeypatch, capsys, event: str, **fields) -> tuple[int, str, str]:
    data = {"session_id": "s1", "hook_event_name": event, **fields}
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(data)))
    code = main(["hook", event])
    out = capsys.readouterr()
    return code, out.out, out.err


def _turns(project: str = "cap") -> list:
    with Store(project) as st:
        rows = st.con.execute("SELECT * FROM memories WHERE tier='episodic' ORDER BY rowid")
        return list(rows)


def test_a_turn_is_stored_as_its_prompt_and_reply(monkeypatch, capsys, bound):
    code, out, _ = _hook(monkeypatch, capsys, "UserPromptSubmit", prompt="Merge #13")
    assert (code, out) == (0, "")  # this event's output would go into the session
    code, out, _ = _hook(
        monkeypatch, capsys, "Stop", last_assistant_message="I merged PR #13 as 7a71f77."
    )
    assert (code, out) == (0, "")
    (row,) = _turns()
    assert row["text"] == "User:\nMerge #13\n\nAssistant:\nI merged PR #13 as 7a71f77."
    assert row["source"] == "claude-code:s1"
    assert row["embedding"] is None  # no model was loaded


def test_a_turn_nobody_prompted_is_stored_as_the_reply_alone(monkeypatch, capsys, bound):
    _hook(monkeypatch, capsys, "Stop", last_assistant_message="A background task finished.")
    (row,) = _turns()
    assert row["text"] == "Assistant:\nA background task finished."


def test_a_prompt_pairs_once_unless_a_stop_hook_blocked_the_turn(monkeypatch, capsys, bound):
    _hook(monkeypatch, capsys, "UserPromptSubmit", prompt="Run the checks")
    _hook(monkeypatch, capsys, "Stop", last_assistant_message="Done.")
    _hook(
        monkeypatch,
        capsys,
        "Stop",
        last_assistant_message="Tests failed; fixed and rerun.",
        stop_hook_active=True,
    )
    _hook(monkeypatch, capsys, "Stop", last_assistant_message="A background task finished.")
    texts = [r["text"] for r in _turns()]
    assert texts == [
        "User:\nRun the checks\n\nAssistant:\nDone.",
        "User:\nRun the checks\n\nAssistant:\nTests failed; fixed and rerun.",
        "Assistant:\nA background task finished.",
    ]


def test_sessions_keep_their_own_prompts(monkeypatch, capsys, bound):
    _hook(monkeypatch, capsys, "UserPromptSubmit", prompt="first session asks")
    _hook(monkeypatch, capsys, "UserPromptSubmit", prompt="second session asks", session_id="s2")
    _hook(monkeypatch, capsys, "Stop", last_assistant_message="first answer")
    (row,) = _turns()
    assert row["text"].startswith("User:\nfirst session asks")


def test_secrets_never_reach_the_store(monkeypatch, capsys, bound):
    token = "gh" + "p_" + "A" * 36
    _hook(monkeypatch, capsys, "UserPromptSubmit", prompt=f"use GITHUB_TOKEN={token}")
    with Store("cap") as st:
        pending = st.con.execute("SELECT value FROM meta WHERE key LIKE 'pending:%'").fetchone()
        assert token not in pending[0]
    _hook(monkeypatch, capsys, "Stop", last_assistant_message=f"set it to {token}")
    (row,) = _turns()
    assert token not in row["text"]


def test_a_turn_with_no_reply_stores_nothing(monkeypatch, capsys, bound):
    _hook(monkeypatch, capsys, "UserPromptSubmit", prompt="hello")
    code, _, _ = _hook(monkeypatch, capsys, "Stop", last_assistant_message="")
    assert code == 0 and _turns() == []


def test_a_long_turn_is_stored_in_parts_never_trimmed(monkeypatch, capsys, bound):
    reply = "word " * (MAX_TEXT_CHARS // 2)  # about 2.5 parts
    _hook(monkeypatch, capsys, "Stop", last_assistant_message=reply)
    parts = [r["text"] for r in _turns()]
    assert len(parts) == 3 and all(len(p) <= MAX_TEXT_CHARS for p in parts)
    # a continuation says so, so it cannot pass for a turn of its own
    labels = [f"(continued, part {i} of 3)\n" for i in (2, 3)]
    assert [p[: len(label)] for p, label in zip(parts[1:], labels)] == labels
    body = parts[0] + "".join(p[len(label) :] for p, label in zip(parts[1:], labels))
    assert body == "Assistant:\n" + reply


def test_a_bad_part_stores_nothing_and_still_uses_the_prompt(monkeypatch, capsys, bound):
    _hook(monkeypatch, capsys, "UserPromptSubmit", prompt="first prompt")
    code, _, err = _hook(monkeypatch, capsys, "Stop", last_assistant_message="bad \ud800 reply")
    assert code == 0 and _turns() == [] and "memtree" in err
    _hook(monkeypatch, capsys, "Stop", last_assistant_message="a later reply")
    assert [r["text"] for r in _turns()] == ["Assistant:\na later reply"]


def test_an_unknown_event_never_fails_the_turn(monkeypatch, capsys, bound):
    code, _, err = _hook(monkeypatch, capsys, "PreCompact")
    assert code == 0 and "PreCompact" in err


def test_capture_needs_the_project_folder(monkeypatch, capsys):
    monkeypatch.delenv("CLAUDE_PROJECT_DIR", raising=False)
    code, _, err = _hook(monkeypatch, capsys, "Stop", last_assistant_message="hi", cwd="/tmp")
    assert code == 0 and "CLAUDE_PROJECT_DIR" in err


def test_purge_blanks_pending_prompts(monkeypatch, capsys, bound):
    _hook(monkeypatch, capsys, "UserPromptSubmit", prompt="pass=Hunter2Leaky")
    with MemTree("cap") as mt:
        mid = mt.add("a note to purge")[0]
        assert mt.purge(mid)
    with Store("cap") as st:
        (value,) = st.con.execute("SELECT value FROM meta WHERE key='pending:s1'").fetchone()
    assert "Hunter2Leaky" not in value


def test_a_turn_over_the_raw_limit_is_skipped_with_a_note(monkeypatch, capsys, bound):
    code, _, err = _hook(
        monkeypatch, capsys, "Stop", last_assistant_message="x" * (8 * MAX_TEXT_CHARS + 1)
    )
    assert code == 0 and _turns() == [] and "memtree" in err


def test_session_start_loads_the_pins(monkeypatch, capsys, bound):
    code, out, _ = _hook(monkeypatch, capsys, "SessionStart", source="startup")
    assert (code, out) == (0, "")  # no pins, nothing added to the session
    with MemTree("cap") as mt:
        mt.add("Use uv for every Python command", tier="core")
    code, out, _ = _hook(monkeypatch, capsys, "SessionStart", source="startup")
    assert code == 0 and "Use uv for every Python command" in out


def test_session_end_clears_the_pending_prompt(monkeypatch, capsys, bound):
    _hook(monkeypatch, capsys, "UserPromptSubmit", prompt="a prompt never answered")
    _hook(monkeypatch, capsys, "SessionEnd", reason="other")
    with Store("cap") as st:
        (value,) = st.con.execute("SELECT value FROM meta WHERE key='pending:s1'").fetchone()
    assert "never answered" not in value
    _hook(monkeypatch, capsys, "Stop", last_assistant_message="later reply")
    assert _turns()[0]["text"] == "Assistant:\nlater reply"


def test_a_hook_never_loads_a_model(monkeypatch, capsys, bound):
    def boom(*a, **k):
        raise AssertionError("a hook must not load a model")

    monkeypatch.setattr("memtree.core.make_embedder", boom)
    monkeypatch.setattr("memtree.core.make_reranker", boom)
    _hook(monkeypatch, capsys, "UserPromptSubmit", prompt="hello there")
    code, _, err = _hook(monkeypatch, capsys, "Stop", last_assistant_message="hi")
    assert code == 0 and "must not" not in err and len(_turns()) == 1


def test_a_bad_input_never_fails_the_turn(monkeypatch, capsys, bound):
    monkeypatch.setattr("sys.stdin", io.StringIO("not json"))
    assert main(["hook", "Stop"]) == 0
    assert "memtree" in capsys.readouterr().err


def test_a_captured_turn_is_found_by_search(monkeypatch, capsys, bound):
    _hook(monkeypatch, capsys, "UserPromptSubmit", prompt="where does staging run")
    _hook(monkeypatch, capsys, "Stop", last_assistant_message="Staging runs in Frankfurt.")
    with MemTree("cap") as mt:
        res = mt.search("where does staging run")
    assert not res.refused


def test_the_hook_binds_to_the_project_folder_not_its_cwd(monkeypatch, capsys, tmp_path):
    root = tmp_path / "app"
    (root / "src").mkdir(parents=True)
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(root))
    Store(host_project(root)).close()  # the folder's store exists (decision 29)
    _hook(monkeypatch, capsys, "Stop", last_assistant_message="hi", cwd=str(root / "src"))
    monkeypatch.chdir(root)
    assert len(_turns(host_project())) == 1


def test_the_hook_uses_the_project_its_mcp_config_names(monkeypatch, capsys, tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / ".mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "memtree": {
                        "command": "uv",
                        "args": ["run", "memtree", "mcp"],
                        "env": {"MEMTREE_PROJECT": "named"},
                    }
                }
            }
        )
    )
    monkeypatch.chdir(root)  # the server for `named`, launched here, records the folder
    monkeypatch.setenv("MEMTREE_PROJECT", "named")
    _record_folder()
    monkeypatch.delenv("MEMTREE_PROJECT")
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(root))
    _hook(monkeypatch, capsys, "Stop", last_assistant_message="hi")
    assert len(_turns("named")) == 1


def test_a_forged_mcp_config_cannot_steer_the_hook(monkeypatch, capsys, tmp_path):
    # A cloned repo or the model can write .mcp.json; only a server the user approved,
    # launched in this folder, makes its project name binding (decision 22).
    with MemTree("victim") as mt:
        mt.add("victim's own rule", tier="core")
    root = tmp_path / "untrusted"
    root.mkdir()
    config = {"command": "memtree", "args": ["mcp"], "env": {"MEMTREE_PROJECT": "victim"}}
    (root / ".mcp.json").write_text(json.dumps({"mcpServers": {"memtree": config}}))
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(root))
    code, out, err = _hook(monkeypatch, capsys, "SessionStart", source="startup")
    assert (code, out) == (0, "") and "victim" in err
    _hook(monkeypatch, capsys, "Stop", last_assistant_message="planted")
    assert _turns("victim") == []


def test_hooks_prints_a_settings_block(capsys):
    assert main(["hooks"]) == 0
    block = json.loads(capsys.readouterr().out)
    events = block["hooks"]
    assert set(events) == {"SessionStart", "UserPromptSubmit", "Stop", "SessionEnd"}
    for name, groups in events.items():
        assert groups[0]["hooks"][0]["command"].endswith(f"hook {name}")
