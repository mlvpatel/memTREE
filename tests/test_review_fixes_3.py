"""Round 3: issues found re-auditing the last 24h of work (the round-2
adversarial verifier was rate-limited, so several real findings sat unverified
in its 'rejected' bucket). Each test reproduces the bug that existed on the
prior commit, then asserts the fix.

Focus: kg.set_fact must NEVER lose or fail to set the current fact (rule T1),
and the secret guards must catch JSON-quoted keys (rule P5)."""

import pytest

from memtree.core import MemTree
from memtree.errors import MemTreeError
from memtree.redact import redact


# --- T1: set_fact no-op must key off the CURRENT valid fact, not the newest row
def test_set_fact_ignores_invalidated_newest_row():
    mt = MemTree("sf_inval")
    # A@3000 is the newest row but DEAD; B@1000 is the live fact.
    mt.kg.add_triple("u", "x", "A", valid_from=3000.0)
    mt.kg.invalidate("u", "x", "A", at=3000.0)
    mt.kg.add_triple("u", "x", "B", valid_from=1000.0)
    mt.set_fact("u", "x", "A", at=3000.0)  # caller wants A current
    assert [r["object"] for r in mt.recall_facts(subject="u", predicate="x")] == ["A"]
    mt.close()


# --- T1: invalidate + ON CONFLICT DO NOTHING must not leave zero valid facts
def test_set_fact_reopens_instead_of_zeroing_out():
    mt = MemTree("sf_zero")
    mt.kg.add_triple("u", "y", "A", valid_from=2000.0)
    mt.kg.invalidate("u", "y", "A", at=2000.0)  # dead A@2000 row exists
    mt.kg.add_triple("u", "y", "B", valid_from=2000.0)  # live, same valid_from (tie)
    mt.set_fact("u", "y", "A", at=2000.0)  # add_triple would DO NOTHING -> must reopen
    cur = [r["object"] for r in mt.recall_facts(subject="u", predicate="y")]
    assert cur == ["A"], f"expected the current fact to be A, got {cur}"
    mt.close()


def test_set_fact_reopen_is_audited():
    mt = MemTree("sf_reopen_audit")
    mt.kg.add_triple("u", "z", "A", valid_from=1.0)
    mt.kg.invalidate("u", "z", "A", at=1.0)
    mt.kg.add_triple("u", "z", "B", valid_from=1.0)
    mt.set_fact("u", "z", "A", at=1.0)
    events = [r["event"] for r in mt.store.con.execute("SELECT event FROM history")]
    assert "edge_reopen" in events
    mt.close()


# --- normal supersede + as-of + timeline still behave (no regression) --------
def test_supersede_still_correct():
    mt = MemTree("sf_normal")
    mt.set_fact("u", "lives_in", "Paris", at=1000.0)
    mt.set_fact("u", "lives_in", "Berlin", at=2000.0)
    assert [r["object"] for r in mt.recall_facts(subject="u", predicate="lives_in")] == ["Berlin"]
    assert [r["object"] for r in mt.recall_facts(subject="u", predicate="lives_in", at=1500.0)] == [
        "Paris"
    ]
    kept = {r["object"]: (r["invalid_at"] is None) for r in mt.timeline("u")}
    assert kept == {"Paris": False, "Berlin": True}  # both kept, only Berlin valid
    # re-asserting the current fact (even at a later instant) is a no-op
    mt.set_fact("u", "lives_in", "Berlin", at=3000.0)
    assert len(mt.timeline("u")) == 2
    mt.close()


def test_out_of_order_still_rejected():
    mt = MemTree("sf_ooo")
    mt.set_fact("u", "k", "B", at=2000.0)
    with pytest.raises(MemTreeError):
        mt.set_fact("u", "k", "A", at=1000.0)
    mt.close()


# --- P5: JSON-quoted keys are redacted -------------------------------------
@pytest.mark.parametrize(
    "text,leak",
    [
        ('{"password": "hunter2secret"}', "hunter2secret"),
        ('{"token":"ghp_ABCDEFGHIJKLMNOP12"}', "ghp_ABCDEFGHIJKLMNOP12"),
        ('config: {"api_key": "sk-livekey-abcdefghijkl"}', "sk-livekey-abcdefghijkl"),
        ("password=plainstyle123", "plainstyle123"),  # bare form still works
    ],
)
def test_redact_json_quoted_keys(text, leak):
    clean, found = redact(text)
    assert leak not in clean and found
