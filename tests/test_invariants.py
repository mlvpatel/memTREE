"""Mechanical enforcement of the memTREE invariants (rules/RULES.md). Each test
maps to a rule id in that table; a rule without a green test here is just a wish."""

import re
import socket
from pathlib import Path

import pytest

from memtree import retrieve, schema, store
from memtree.cli import main
from memtree.core import MemTree
from memtree.errors import EmbedderIdentityMismatchError, ProjectNameError, SchemaVersionError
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
    for name in ("kg.py", "core.py", "consolidate.py"):
        src = (SRC / name).read_text()
        assert not re.search(r"\bDELETE\s+FROM\b", src, re.IGNORECASE), f"DELETE FROM in {name}"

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
        ("my key is sk-ant-api03-abcdef_ghijklmnop12345 ok", "sk-ant-api03"),
        ("token: ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", "ghp_"),
        ("password=hunter2secret here", "hunter2secret"),
        ("db is postgres://user:s3cr3tpass@localhost/db", "s3cr3tpass"),
        ("aws AKIAIOSFODNN7EXAMPLE key", "AKIAIOSFODNN7EXAMPLE"),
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
