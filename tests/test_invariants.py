"""Mechanical enforcement of the memTREE invariants (rules/RULES.md). Each test
maps to a rule id in that table; a rule without a green test here is just a wish."""

import re
import socket
import sys
from pathlib import Path

import pytest

from memtree import retrieve, schema, store
from memtree.cli import main
from memtree.core import MemTree
from memtree.embed import StubEmbedder
from memtree.errors import (
    EmbedderIdentityMismatchError,
    MemTreeError,
    ProjectNameError,
    SchemaVersionError,
)
from memtree.project import host_project
from memtree.redact import redact
from memtree.store import Store

SRC = Path(store.__file__).parent


# --- I1 / I3: every op needs a valid, explicit project ---------------------
def test_api_requires_project():
    with pytest.raises(TypeError):
        MemTree()  # type: ignore[call-arg]  # no implicit/default project
    with pytest.raises(ProjectNameError):
        MemTree("")  # empty rejected
    with pytest.raises(ProjectNameError):
        MemTree("../evil")  # path traversal rejected before file access
    with pytest.raises(SystemExit):
        main(["stats"])  # CLI: --project is required


# --- I1: the MCP host binds one folder to one store -------------------------
def _launch_in(monkeypatch, folder: Path) -> str:
    folder.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(folder)
    return host_project()


def test_same_named_folders_do_not_share_a_store(monkeypatch, tmp_path):
    """Binding by folder NAME put ~/clientA/backend and ~/clientB/backend in one
    store, so one client's memories answered the other client's questions."""
    client_a = _launch_in(monkeypatch, tmp_path / "clientA" / "backend")
    with MemTree(client_a) as mt:
        mt.add("clientA billing uses the Falcon gateway")

    client_b = _launch_in(monkeypatch, tmp_path / "clientB" / "backend")
    with MemTree(client_b) as mt:
        assert mt.search("billing Falcon gateway", threshold=0.0).records == []

    assert _launch_in(monkeypatch, tmp_path / "clientA" / "backend") == client_a  # stable


def test_long_folder_names_stay_distinct_and_valid(monkeypatch, tmp_path):
    name = "x" * 80  # longer than a project id may be: truncation must not eat the suffix
    one = _launch_in(monkeypatch, tmp_path / "one" / name)
    two = _launch_in(monkeypatch, tmp_path / "two" / name)
    assert one != two and len(one) <= 64


def test_folder_binding_never_hides_an_older_store(monkeypatch, tmp_path):
    """Stores made before per-folder names are called just `<folder>`. Opening a
    new empty store beside one would lose those memories without a word."""
    with MemTree("notes") as mt:
        mt.add("decided before stores were per-folder")
    with pytest.raises(ProjectNameError, match="MEMTREE_PROJECT=notes") as refused:
        _launch_in(monkeypatch, tmp_path / "work" / "notes")

    # "it is not mine": creating the folder's own store, as the message says, settles it
    own = re.search(r"new-db --project ([\w.-]+)", str(refused.value)).group(1)
    assert main(["new-db", "--project", own]) == 0
    assert host_project() == own

    # "it is mine": naming it explicitly always wins
    monkeypatch.setenv("MEMTREE_PROJECT", "notes")
    assert host_project() == "notes"


def _older_store(kind: str, tmp_path: Path) -> None:
    if kind == "unreadable":
        (tmp_path / "notes.db").write_bytes(b"not a database")
        return
    with MemTree("notes") as mt:
        mt.kg.set_fact("api", "host", "Hetzner")  # an edge with no memory beside it


@pytest.mark.parametrize("kind", ["facts only", "unreadable"])
def test_older_store_counts_unless_shown_to_be_empty(kind, monkeypatch, tmp_path):
    _older_store(kind, tmp_path)
    with pytest.raises(ProjectNameError, match="MEMTREE_PROJECT=notes"):
        _launch_in(monkeypatch, tmp_path / "work" / "notes")


def test_unusable_folder_name_says_what_to_set(monkeypatch):
    monkeypatch.chdir("/")  # where some desktop apps launch their servers
    with pytest.raises(ProjectNameError, match="MEMTREE_PROJECT"):
        host_project()


def test_empty_older_store_does_not_block_a_folder(monkeypatch, tmp_path):
    MemTree("scratch").close()
    assert _launch_in(monkeypatch, tmp_path / "work" / "scratch").startswith("scratch-")


# --- I2 / I4: physical isolation, zero cross-project leakage ----------------
def test_isolation_zero_foreign_rows():
    a, b = MemTree("proj_a"), MemTree("proj_b")
    a.add("alpha secret lives only in A")
    assert a.stats()["db"] != b.stats()["db"]  # separate files
    res = b.search("alpha secret", k=5, threshold=0.0)
    assert all("alpha secret lives only in A" not in r.text for r in res.records)
    assert b.stats()["total"] == 0
    a.close()
    b.close()


# --- P1 / C2: no non-loopback egress on the core add+search path ------------
def test_socket_egress_none(monkeypatch):
    seen: list = []
    real_connect = socket.socket.connect

    def spy(self, addr, *a, **k):
        seen.append(addr)
        return real_connect(self, addr, *a, **k)

    monkeypatch.setattr(socket.socket, "connect", spy)
    mt = MemTree("egress")
    mt.add("the earth orbits the sun")
    mt.search("what does the earth orbit", k=3, threshold=0.0)
    mt.close()
    offenders = [
        a
        for a in seen
        if not (isinstance(a, tuple) and str(a[0]).startswith(("127.", "::1", "localhost")))
    ]
    assert offenders == [], f"unexpected non-loopback egress: {offenders}"


# --- T2: supersede, never hard-DELETE ---------------------------------------
def test_no_delete_outside_the_purge_path():
    """Supersede, never hard-DELETE — with one carve-out: the audited `purge`
    admin path in store.py, which exists so a leaked secret can be removed for
    good. Every other write path must still only set invalid_at."""
    for path in SRC.glob("*.py"):
        if path.name == "store.py":
            continue  # checked below: purge() only
        src = path.read_text()
        assert not re.search(r"\bDELETE\s+FROM\b", src, re.IGNORECASE), (
            f"DELETE FROM in {path.name}"
        )

    store_src = (SRC / "store.py").read_text()
    assert "def purge(" in store_src, "purge is the only sanctioned DELETE path"
    purge_src = store_src.split("def purge(", 1)[1].split("\n    def ", 1)[0]
    pattern = re.compile(r"\bDELETE\s+FROM\b", re.IGNORECASE)
    assert len(pattern.findall(store_src)) == len(pattern.findall(purge_src)), (
        "DELETE FROM outside purge() in store.py"
    )


def test_forget_soft_deletes():
    mt = MemTree("softdel")
    (mid,) = mt.add("temporary note")
    assert mt.forget(mid) is True
    assert mt.get(mid) is not None  # row still present (invalidated, not removed)
    st = mt.stats()
    assert st["total"] == 1 and st["active"] == 0
    mt.close()


# --- S2: all SQL parameterized (source scan + live injection) ---------------
def test_sql_never_interpolates_source():
    bad = re.compile(r"execute(?:script)?\(\s*f[\"']")
    for path in SRC.glob("*.py"):
        assert not bad.search(path.read_text()), f"f-string SQL in {path.name}"


def test_sql_injection_is_inert():
    mt = MemTree("inject")
    payload = "Robert'); DROP TABLE memories;-- and 1=1"
    (mid,) = mt.add(payload)
    assert mt.get(mid).text == payload  # stored verbatim, not executed
    assert mt.stats()["total"] == 1  # table survived
    mt.close()


# --- S1: one (model, dim) per DB --------------------------------------------
def test_embedder_identity_locked():
    st = Store("identity")
    st.ensure_identity("model-x", 8)
    st.ensure_identity("model-x", 8)  # idempotent
    with pytest.raises(EmbedderIdentityMismatchError):
        st.ensure_identity("model-y", 8)  # different model
    with pytest.raises(EmbedderIdentityMismatchError):
        st.ensure_identity("model-x", 16)  # different dim
    st.close()


def _embedder(model: str, dim: int) -> StubEmbedder:
    e = StubEmbedder(dim=dim)
    e.model = model
    return e


@pytest.mark.parametrize("model,dim", [("stub", 64), ("model-b", 1024)])
def test_search_refuses_a_different_embedder(model, dim):
    """Vectors from another model are unusable, so search answered "(no memory)"
    for everything in the store: intact memories looked like they never existed."""
    with MemTree("reader", embedder=_embedder("model-a", 1024)) as mt:
        mt.add("Release builds use hatchling")
    with MemTree("reader", embedder=_embedder(model, dim)) as mt:
        with pytest.raises(EmbedderIdentityMismatchError, match="model-a:1024"):
            mt.search("release builds hatchling")


def test_searching_an_empty_store_does_not_lock_its_embedder():
    with MemTree("unused", embedder=_embedder("model-a", 8)) as mt:
        assert mt.search("anything").refused
        assert mt.stats()["embedder"] is None


class _LazyDim(StubEmbedder):
    """Like Ollama: the dimension is unknown until the first embed."""

    def __init__(self) -> None:
        super().__init__()
        self.model, self.dim, self._real = "lazy", 0, StubEmbedder()

    def embed(self, texts):
        self.dim = self._real.dim
        return self._real.embed(texts)


def test_search_works_when_the_embedder_learns_its_dim_late():
    with MemTree("lazy", embedder=_LazyDim()) as mt:
        mt.add("Release builds use hatchling")
    with MemTree("lazy", embedder=_LazyDim()) as mt:  # a new process: dim is 0 again
        assert not mt.search("release builds hatchling").refused


# Two processes share a store and one switches its embedder while the other works.
# `_interrupt` runs the other process once, at the exact point where it used to hurt.
def _interrupt(monkeypatch, obj, method: str, other_process, *, after: bool = False) -> None:
    real, pending = getattr(obj, method), [other_process]

    def wrapped(*args, **kwargs):
        if pending and not after:
            pending.pop()()
        result = real(*args, **kwargs)
        if pending:
            pending.pop()()
        return result

    monkeypatch.setattr(obj, method, wrapped)


def _switch_race_store_to_model_b() -> None:
    with MemTree("race", embedder=_embedder("model-b", 64)) as other:
        other.reembed()


def _add_late_note_with_model_a() -> None:
    with MemTree("race", embedder=_embedder("model-a", 64)) as other:
        other.add("late note")


def test_memory_added_during_reembed_is_migrated_too(monkeypatch):
    with MemTree("race", embedder=_embedder("model-a", 64)) as mt:
        mt.add("first note")
    with MemTree("race", embedder=_embedder("model-b", 64)) as mt:
        _interrupt(monkeypatch, mt.embedder, "embed", _add_late_note_with_model_a)
        assert mt.reembed() == 2
        models = {r["model"] for r in mt.store.con.execute("SELECT model FROM memories")}
        assert models == {"model-b"}  # a row left on model-a could never be found again


def test_memory_added_just_before_reembed_locks_is_migrated_too(monkeypatch):
    with MemTree("race", embedder=_embedder("model-a", 64)) as mt:
        mt.add("first note")
    with MemTree("race", embedder=_embedder("model-b", 64)) as mt:
        real, pending = mt.store._texts_except, [_add_late_note_with_model_a]

        def nothing_left_then_one_more(done):
            todo = real(done)
            if not todo and pending:
                pending.pop()()
            return todo

        monkeypatch.setattr(mt.store, "_texts_except", nothing_left_then_one_more)
        assert mt.reembed() == 2
        models = {r["model"] for r in mt.store.con.execute("SELECT model FROM memories")}
        assert models == {"model-b"}


def test_reembed_never_runs_the_model_while_holding_the_lock(monkeypatch):
    """Embedding can take seconds. Under the write lock that made every other
    process fail with "database is locked"."""
    with MemTree("race", embedder=_embedder("model-a", 64)) as mt:
        mt.add("first note")
    with MemTree("race", embedder=_embedder("model-b", 64)) as mt:
        locked: list[bool] = []
        real = mt.embedder.embed
        monkeypatch.setattr(
            mt.embedder, "embed", lambda t: (locked.append(mt.store.con.in_transaction), real(t))[1]
        )
        _interrupt(monkeypatch, mt.embedder, "embed", _add_late_note_with_model_a)
        assert mt.reembed() == 2
        assert locked == [False, False]  # the first batch, then the late note


def test_add_is_refused_if_the_embedder_changes_under_it(monkeypatch):
    with MemTree("race", embedder=_embedder("model-a", 64)) as mt:
        mt.add("first note")
        switch = _switch_race_store_to_model_b
        _interrupt(monkeypatch, mt.store, "ensure_identity", switch, after=True)
        with pytest.raises(EmbedderIdentityMismatchError):
            mt.add("second note")
        assert mt.stats()["total"] == 1  # refused, not stored with an unusable vector


def test_search_is_refused_if_the_embedder_changes_under_it(monkeypatch):
    with MemTree("race", embedder=_embedder("model-a", 64)) as mt:
        mt.add("first note")
        _interrupt(monkeypatch, mt.store, "vector_candidates", _switch_race_store_to_model_b)
        with pytest.raises(EmbedderIdentityMismatchError):
            mt.search("first note")


def test_reembed_refuses_a_fallback_stub(monkeypatch):
    """When bge-m3 is missing the process falls back to the stub. Re-embedding then
    would downgrade the whole store, and a model can trigger it over MCP."""
    with MemTree("keep", embedder=_embedder("BAAI/bge-m3", 1024)) as mt:
        mt.add("Release builds use hatchling")

    monkeypatch.setenv("MEMTREE_EMBED", "bge-m3")
    for backend in ("torch", "FlagEmbedding"):
        monkeypatch.setitem(sys.modules, backend, None)  # importing it now fails
    with MemTree("keep") as mt:
        with pytest.raises(MemTreeError, match="'bge-m3' is unavailable"):
            mt.reembed()
        assert mt.stats()["embedder"] == "BAAI/bge-m3:1024"


# --- R1: retrieval imports no LLM -------------------------------------------
def test_retrieve_has_no_llm_dependency():
    src = Path(retrieve.__file__).read_text()
    assert "from .llm" not in src
    assert "from memtree.llm" not in src
    assert not re.search(r"^\s*import\s+.*\bllm\b", src, re.MULTILINE)


# --- S4: schema is versioned ------------------------------------------------
def test_schema_versioned():
    assert isinstance(schema.SCHEMA_VERSION, int) and schema.SCHEMA_VERSION >= 1


def test_schema_refuses_newer_and_older_without_migration(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMTREE_HOME", str(tmp_path))
    st = Store("schemaver")
    st.con.execute("UPDATE meta SET value='99' WHERE key='schema_version'")
    st.con.commit()
    st.close()
    with pytest.raises(SchemaVersionError):
        Store("schemaver")
    st2 = Store("schemaold")
    st2.con.execute("UPDATE meta SET value='0' WHERE key='schema_version'")
    st2.con.commit()
    st2.close()
    with pytest.raises(SchemaVersionError):
        Store("schemaold")


# --- P5: secrets are redacted before persist / egress -----------------------
@pytest.mark.parametrize(
    "text,leaks",
    [
        ("my key is sk-" + "ant-api03-abcdef_ghijklmnop12345 ok", "sk-ant-api03"),
        ("token: gh" + "p_ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", "ghp_"),
        ("password=hunter2secret here", "hunter2secret"),
        ("db is postgres://user:s3cr3tpass@localhost/db", "s3cr3tpass"),
        ("aws AKIA" + "IOSFODNN7EXAMPLE key", "AKIA" + "IOSFODNN7EXAMPLE"),
    ],
)
def test_redact_masks_credentials(text, leaks):
    clean, found = redact(text)
    assert leaks not in clean and found
    assert "[REDACTED]" in clean


def test_redact_preserves_ordinary_memory():
    text = "I moved to Berlin and my manager is Dana"
    clean, found = redact(text)
    assert clean == text and found == []  # names/places are NOT secrets


def test_add_redacts_end_to_end():
    mt = MemTree("secrets")
    (mid,) = mt.add("remember my api_key=SUPERSECRETVALUE123 for later")
    stored = mt.get(mid).text
    assert "SUPERSECRETVALUE123" not in stored and "[REDACTED]" in stored
    mt.close()


# --- C1: borrowed modules carry attribution ---------------------------------
def test_borrowed_files_have_attribution():
    borrowed = {"lexical.py", "fusion.py", "kg.py", "llm.py", "consolidate.py"}
    for name in borrowed:
        head = (SRC / name).read_text()[:600].lower()
        assert "adapt" in head or "lifted" in head, f"{name} missing attribution header"
