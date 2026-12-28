"""Temporal KG surfaces: core supersede/as-of + CLI + MCP parity (rules T1/T4)."""

import contextlib
import itertools
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from memtree import mcp_server
from memtree.cli import main
from memtree.consolidate import consolidate
from memtree.core import MemTree
from memtree.errors import MemTreeError
from memtree.mcp_server import handle
from memtree.schema import CLOCK_STEP_BACK, clock, immediate
from memtree.store import retire_memory


def test_core_supersede_and_asof():
    mt = MemTree("factcore")
    mt.set_fact("user", "lives_in", "Paris", at=1000.0)
    mt.set_fact("user", "lives_in", "Berlin", at=2000.0)
    now = mt.recall_facts(subject="user", predicate="lives_in")
    assert len(now) == 1 and now[0]["object"] == "Berlin"  # current
    past = mt.recall_facts(subject="user", predicate="lives_in", at=1500.0)
    assert len(past) == 1 and past[0]["object"] == "Paris"  # as-of
    assert {r["object"] for r in mt.timeline("user")} == {"Paris", "Berlin"}  # both kept
    mt.close()


def test_cli_fact_recall(capsys):
    base = ["--project", "factcli", "--subject", "user", "--predicate", "lives_in"]
    main(["fact", *base, "--object", "Paris"])
    main(["fact", *base, "--object", "Berlin"])
    main(["recall", "--project", "factcli", "--subject", "user"])
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[-1] == "user lives_in Berlin"  # recall shows current only


def _call(n, a):
    a = dict(a)
    project = a.pop("project", None)
    if project:  # the host binds the project, never the model (see test_mcp.py)
        os.environ["MEMTREE_PROJECT"] = project
    return handle(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": n, "arguments": a}}
    )


def test_mcp_fact_tools():
    _call(
        "memory_fact",
        {"project": "fm", "subject": "u", "predicate": "lives_in", "object": "Paris", "at": 1000},
    )
    _call(
        "memory_fact",
        {"project": "fm", "subject": "u", "predicate": "lives_in", "object": "Berlin", "at": 2000},
    )
    r = _call("memory_recall", {"project": "fm", "subject": "u"})
    assert "Berlin" in r["result"]["content"][0]["text"]
    names = [
        t["name"]
        for t in handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})[
            "result"
        ]["tools"]
    ]
    assert {"memory_fact", "memory_recall", "memory_timeline"} <= set(names)


# --- search and recall answer from the same facts (rule T1) ------------------
# Facts and memories used to be separate: a fact was invisible to search, and a
# corrected or forgotten one kept coming back from search as if still true.
def _found(mt: MemTree, query: str, **kw) -> list[str]:
    return sorted(r.text for r in mt.search(query, threshold=0.0, **kw).records)


def _say(mt: MemTree, *facts: tuple[str, str, str], text: str = "{} {} {}", **kw) -> list[str]:
    """Reconcile one message from which the LLM extracts exactly these facts."""

    def llm(system: str, user: str) -> str:
        return json.dumps(
            [
                {"subject": s, "predicate": p, "object": o, "text": text.format(s, p, o)}
                for s, p, o in facts
            ]
        )

    return consolidate(mt.store, mt.embedder, mt.kg, "a message", infer=True, llm=llm, **kw)


def test_a_fact_is_found_by_search():
    fact = {"subject": "primary database", "predicate": "is", "object": "PostgreSQL 16"}
    _call("memory_fact", {"project": "findfact", **fact, "source": "adr-7"})
    r = _call("memory_search", {"project": "findfact", "query": "primary database"})
    text = r["result"]["content"][0]["text"]
    assert "PostgreSQL 16" in text and "adr-7" in text  # with its citation


def test_a_corrected_fact_is_no_longer_found():
    with MemTree("correct") as mt:
        mt.set_fact("api", "runs_on", "Fly", at=1000.0)
        mt.set_fact("api", "runs_on", "Hetzner", at=2000.0)
        assert _found(mt, "api runs on") == ["api runs_on Hetzner"]
        assert _found(mt, "api runs on", at=1500.0) == ["api runs_on Fly"]  # kept as history


def test_a_corrected_extracted_fact_is_no_longer_found():
    with MemTree("correct_llm") as mt:
        _say(mt, ("api", "runs_on", "Fly"))
        _say(mt, ("api", "runs_on", "Hetzner"))
        assert _found(mt, "api runs on") == ["api runs_on Hetzner"]


def test_repeating_a_fact_leaves_no_copy_behind_when_it_changes():
    with MemTree("repeat") as mt:
        first = _say(mt, ("api", "runs_on", "Fly"))
        assert _say(mt, ("api", "runs_on", "Fly"), text="{} is hosted: {} {}") == first
        mt.set_fact("api", "runs_on", "Fly")
        assert mt.stats()["active"] == 1  # one fact, one memory
        mt.set_fact("api", "runs_on", "Hetzner")
        assert _found(mt, "api Fly Hetzner") == ["api runs_on Hetzner"]


def test_values_stated_together_do_not_replace_each_other():
    with MemTree("together") as mt:
        mt.set_fact("Alice", "speaks", "German")
        _say(mt, ("Alice", "speaks", "French"), ("Alice", "speaks", "Italian"))
        assert _found(mt, "Alice speaks") == ["Alice speaks French", "Alice speaks Italian"]
        assert {f["object"] for f in mt.recall_facts(subject="Alice")} == {"French", "Italian"}

        _say(mt, ("Alice", "speaks", "French"))  # restating one says nothing about the other
        assert _found(mt, "Alice speaks") == ["Alice speaks French", "Alice speaks Italian"]
        mt.set_fact("Alice", "speaks", "French")  # setting THE value does
        assert _found(mt, "Alice speaks") == ["Alice speaks French"]
        assert [f["object"] for f in mt.recall_facts(subject="Alice")] == ["French"]


def test_forgetting_a_predicate_hides_it_from_search():
    with MemTree("forget_pred") as mt:
        mt.set_fact("api", "runs_on", "Fly")
        mt.set_fact("api", "owner", "Dana")
        assert mt.forget(predicate="runs_on") is True
        assert _found(mt, "api runs on owner") == ["api owner Dana"]


def test_forgetting_the_memory_forgets_the_fact():
    """Search shows a fact's id, so that is what a model will pass to forget."""
    with MemTree("forget_id") as mt:
        mt.set_fact("api", "runs_on", "Fly")
        (hit,) = mt.search("api runs on", threshold=0.0).records
        assert mt.forget(hit.id) is True
        assert mt.recall_facts(subject="api") == []
        mt.set_fact("api", "runs_on", "Fly")  # true again: both come back
        assert _found(mt, "api runs on") == ["api runs_on Fly"]
        assert len(mt.recall_facts(subject="api")) == 1


def test_a_future_dated_fact_can_be_corrected_once_forgotten():
    """A mistyped year (2062 for 2026) blocked every correction until 2062, even
    after the fact was forgotten: closed before it began, it had never held."""
    future = time.time() + 36 * 365 * 86400
    with MemTree("future") as mt:
        mt.set_fact("api", "runs_on", "Fly", at=future)
        with pytest.raises(MemTreeError, match="forget"):
            mt.set_fact("api", "runs_on", "Hetzner")  # while it stands, it is refused
        assert mt.search("api runs on", threshold=0.0).records == []  # not true yet
        (hit,) = mt.search("api runs on", threshold=0.0, at=future + 1).records
        assert mt.forget(hit.id) is True
        mt.set_fact("api", "runs_on", "Hetzner")
        assert [f["object"] for f in mt.recall_facts(subject="api")] == ["Hetzner"]
        assert _found(mt, "api runs on") == ["api runs_on Hetzner"]
        later = mt.recall_facts(subject="api", at=future + 1)
        assert [f["object"] for f in later] == ["Hetzner"]  # the forgotten one never holds


def test_a_correction_ends_a_value_that_was_due_to_end_later():
    """Mars, mistyped ten years ahead, set Fly to end then. Once Mars is forgotten a
    correction must end Fly too, or as-of reads find Fly and the correction at once."""
    with MemTree("cut_short") as mt:
        mars_at = time.time() + 10 * 365 * 86400
        mt.set_fact("api", "runs_on", "Fly", at=1000.0)
        mt.set_fact("api", "runs_on", "Mars", at=mars_at)
        (mars,) = mt.search("api runs on", threshold=0.0, at=mars_at + 1).records
        assert mt.forget(mars.id) is True
        mt.set_fact("api", "runs_on", "Hetzner")
        soon = time.time() + 86400
        assert [f["object"] for f in mt.recall_facts(subject="api", at=soon)] == ["Hetzner"]
        assert _found(mt, "api runs on", at=soon) == ["api runs_on Hetzner"]
        assert [f["object"] for f in mt.recall_facts(subject="api", at=2000.0)] == ["Fly"]


@pytest.mark.parametrize("writer", ["memtree", "kg"])
def test_now_is_read_once_per_write(monkeypatch, writer):
    """check_order read the clock again after the write took its time, so a value due
    to end in the future made a write at 'now' look older than now (failed on CI)."""
    with MemTree(f"one_now_{writer}") as mt:
        mars_at = time.time() + 86400
        mt.set_fact("api", "runs_on", "Fly", at=1000.0)
        mt.set_fact("api", "runs_on", "Mars", at=mars_at)
        (mars,) = mt.search("api runs on", threshold=0.0, at=mars_at + 1).records
        assert mt.forget(mars.id) is True
        clock = itertools.count(time.time() + 1, 0.001)  # every read is later
        monkeypatch.setattr(time, "time", lambda: next(clock))
        write = mt.set_fact if writer == "memtree" else mt.kg.set_fact
        write("api", "runs_on", "Hetzner")
        assert [f["object"] for f in mt.recall_facts(subject="api")] == ["Hetzner"]


def test_a_refused_note_stays_history_until_the_next_value_began():
    """reconcile keeps an outdated fact's note as history. It ended at the refusal's
    bound, which can be an end or now, so as-of search showed it beside the value."""
    with MemTree("refused_note") as mt:
        mt.set_fact("api", "runs_on", "B", at=1000.0)
        mt.kg.invalidate("api", "runs_on", "B", at=time.time() + 365 * 86400)
        _say(mt, ("api", "runs_on", "C"), at=500.0)
        assert _found(mt, "api runs on", at=700.0) == ["api runs_on C"]
        assert _found(mt, "api runs on", at=2000.0) == ["api runs_on B"]


def test_forget_ends_a_fact_that_was_due_to_end_later():
    with MemTree("forget_due") as mt:
        mt.set_fact("api", "runs_on", "Fly", at=1000.0)
        mt.kg.invalidate("api", "runs_on", "Fly", at=time.time() + 365 * 86400)
        (fly,) = mt.search("api runs on", threshold=0.0, at=time.time()).records
        assert mt.forget(fly.id) is True
        soon = time.time() + 86400
        assert mt.recall_facts(subject="api", at=soon) == []
        assert _found(mt, "api runs on", at=soon) == []


def test_the_forget_hint_can_be_followed():
    """Venus ended Mars; with Venus forgotten, Mars still blocked the pair, and Mars,
    already due to end, could not be forgotten: blocked for ten years."""
    future = time.time() + 10 * 365 * 86400
    with MemTree("hint") as mt:
        for obj, at in (("Fly", 1000.0), ("Mars", future), ("Venus", future + 86400)):
            mt.set_fact("api", "runs_on", obj, at=at)
        ids = dict(mt.store.con.execute("SELECT text, id FROM memories").fetchall())
        assert mt.forget(ids["api runs_on Venus"]) is True
        with pytest.raises(MemTreeError, match="forget"):
            mt.set_fact("api", "runs_on", "Hetzner")
        assert mt.forget(ids["api runs_on Mars"]) is True
        mt.set_fact("api", "runs_on", "Hetzner")
        later = mt.recall_facts(subject="api", at=future + 2 * 86400)
        assert [f["object"] for f in later] == ["Hetzner"]


def test_reconcile_sees_a_value_set_while_it_embeds(monkeypatch):
    """reconcile decided whether to replace before the slow embed and the write lock,
    so a value another process set in between stayed current beside the new one."""
    with MemTree("race") as mt, MemTree("race") as other:
        mt.set_fact("api", "runs_on", "A")
        real, fired = mt.embedder.embed, []

        def embed(texts):
            if not fired:
                fired.append(True)
                other.set_fact("api", "runs_on", "B")
            return real(texts)

        monkeypatch.setattr(mt.embedder, "embed", embed)
        _say(mt, ("api", "runs_on", "A"))  # said after B was set: A is current again
        assert [f["object"] for f in mt.recall_facts(subject="api")] == ["A"]
        assert _found(mt, "api runs on") == ["api runs_on A"]


def test_current_means_true_now():
    """A value due to end later is still current, and one dated ahead is not yet: a
    read without `at` used to disagree with the same read at time.time()."""
    with MemTree("true_now") as mt:
        mt.set_fact("api", "runs_on", "Fly", at=1000.0)
        mt.set_fact("api", "runs_on", "Mars", at=time.time() + 365 * 86400)
        assert [f["object"] for f in mt.recall_facts(subject="api")] == ["Fly"]
        assert _found(mt, "api runs on") == ["api runs_on Fly"]
        assert mt.stats()["active"] == 1


def test_a_memory_lasts_as_long_as_the_longest_fact_it_states():
    """It was retired when its last open fact closed, though another it states still
    held until a later end."""
    with MemTree("siblings") as mt:
        (mid,) = mt.add("the api runs on Fly in eu")
        mt.kg.set_fact("api", "runs_on", "Fly", source_id=mid)
        mt.kg.set_fact("api", "region", "eu", source_id=mid)
        mt.kg.invalidate("api", "runs_on", "Fly", at=time.time() + 365 * 86400)
        mt.set_fact("api", "region", "us")
        soon = time.time() + 30 * 86400
        runs_on = mt.recall_facts(subject="api", predicate="runs_on", at=soon)
        assert [f["object"] for f in runs_on] == ["Fly"]
        assert "the api runs on Fly in eu" in _found(mt, "api runs on Fly", at=soon)


def test_a_refused_note_never_shows_beside_a_value():
    """A note dated while A held, refused because B replaced A later, showed beside A."""
    with MemTree("note_inside") as mt:
        mt.set_fact("api", "runs_on", "A", at=1000.0)
        mt.set_fact("api", "runs_on", "B", at=2000.0)
        (mid,) = _say(mt, ("api", "runs_on", "C"), at=1500.0)
        assert _found(mt, "api runs on", at=1700.0) == ["api runs_on A"]
        assert mt.get(mid).text == "api runs_on C"  # kept, never lost


def test_forgetting_a_predicate_ends_a_value_due_to_end_later():
    """It closed only open facts: Fly, due to end when a mistyped Mars began, stayed
    current, and the reply still said the predicate was forgotten."""
    with MemTree("forget_pred") as mt:
        mt.set_fact("api", "runs_on", "Fly", at=1000.0)
        mt.set_fact("api", "runs_on", "Mars", at=time.time() + 365 * 86400)
        assert mt.forget(predicate="runs_on") is True
        assert mt.recall_facts(subject="api") == []
        assert _found(mt, "api runs on") == []
        assert [f["object"] for f in mt.recall_facts(subject="api", at=2000.0)] == ["Fly"]


def test_a_note_refused_by_a_future_fact_is_never_current():
    """Kept until the future fact began, it showed as current with no fact behind it,
    and then beside the value set once that fact was forgotten."""
    with MemTree("refused_now") as mt:
        mt.set_fact("api", "runs_on", "B", at=time.time() + 365 * 86400)
        _say(mt, ("api", "runs_on", "C"))
        assert _found(mt, "api runs on") == []
        ids = dict(mt.store.con.execute("SELECT text, id FROM memories").fetchall())
        assert mt.forget(ids["api runs_on B"]) is True
        mt.set_fact("api", "runs_on", "D")
        assert _found(mt, "api runs on") == ["api runs_on D"]


def test_the_timeline_names_the_memory_behind_each_fact():
    """A refusal says to forget a future-dated fact's memory: the timeline is where a
    model finds which one."""
    fact = {"subject": "api", "predicate": "runs_on", "object": "Mars", "at": 4_000_000_000.0}
    _call("memory_fact", {"project": "tl_ids", **fact})
    r = _call("memory_timeline", {"project": "tl_ids", "subject": "api"})
    (row,) = json.loads(r["result"]["content"][0]["text"].removeprefix(mcp_server.UNTRUSTED))
    with MemTree("tl_ids") as mt:
        assert mt.get(row["source_id"]).text == "api runs_on Mars"


def test_a_fact_that_never_held_does_not_keep_its_memory():
    with MemTree("never_held") as mt:
        (mid,) = mt.add("the api runs on Fly in eu")
        mt.kg.set_fact("api", "runs_on", "Fly", at=1000.0, source_id=mid)
        mt.kg.set_fact("api", "region", "eu", at=time.time() + 2 * 365 * 86400, source_id=mid)
        mt.kg.invalidate("api", "region", "eu", at=time.time() + 365 * 86400)  # never held
        mt.set_fact("api", "runs_on", "Hetzner")
        soon = time.time() + 86400
        assert "the api runs on Fly in eu" not in _found(mt, "api runs on Fly", at=soon)


def test_restating_a_value_due_to_end_later():
    """Writes saw only open facts: restating Fly split it into a second row and memory
    and dropped its planned end. Reconcile restating it changes nothing; setting it
    again is newer than the planned end, and clears it."""
    end = time.time() + 365 * 86400
    with MemTree("restate") as mt:
        mt.set_fact("api", "runs_on", "Fly", at=1000.0)
        mt.kg.invalidate("api", "runs_on", "Fly", at=end)
        _say(mt, ("api", "runs_on", "Fly"))
        assert [(r["object"], r["invalid_at"]) for r in mt.timeline("api")] == [("Fly", end)]
        mt.set_fact("api", "runs_on", "Fly")
        assert [(r["object"], r["invalid_at"]) for r in mt.timeline("api")] == [("Fly", None)]
        assert mt.stats()["total"] == 1
        assert _found(mt, "api runs on", at=end + 1) == ["api runs_on Fly"]


def test_a_value_a_forgotten_future_value_ended_is_set_again_by_hand():
    """Forgetting a mistyped Mars leaves Fly ending at the typo date: nothing infers
    that Mars set that end. Setting Fly again clears it."""
    mars_at = time.time() + 10 * 365 * 86400
    with MemTree("restore") as mt:
        mt.set_fact("api", "runs_on", "Fly", at=1000.0)
        mt.set_fact("api", "runs_on", "Mars", at=mars_at)
        assert mt.forget(_ids(mt)["api runs_on Mars"]) is True
        later = mars_at + 86400
        assert mt.recall_facts(subject="api", at=later) == []
        mt.set_fact("api", "runs_on", "Fly")
        assert [f["object"] for f in mt.recall_facts(subject="api", at=later)] == ["Fly"]
        assert _found(mt, "api runs on", at=later) == ["api runs_on Fly"]
        assert len(mt.timeline("api")) == 2  # Fly, and the forgotten Mars


def test_a_clock_stepped_back_does_not_undo_the_present(monkeypatch):
    """Reads followed the wall clock: stepped back two seconds, they showed Fly again."""
    with MemTree("clock_back") as mt:
        mt.set_fact("api", "runs_on", "Fly", at=1000.0)
        mt.set_fact("api", "runs_on", "Hetzner")
        back = time.time() - 2
        monkeypatch.setattr(time, "time", lambda: back)
        assert [f["object"] for f in mt.recall_facts(subject="api")] == ["Hetzner"]
        assert _found(mt, "api runs on") == ["api runs_on Hetzner"]


def test_the_store_clock_trusts_the_wall_clock_after_a_large_error():
    with MemTree("clock_far") as mt:
        con = mt.store.con
        for ahead, expected in ((30.0, "recorded"), (2 * CLOCK_STEP_BACK, "wall")):
            recorded = time.time() + ahead
            con.execute(
                "INSERT INTO meta(key,value) VALUES('clock',?)"
                " ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (repr(recorded),),
            )
            got = clock(con)
            assert abs(got - (recorded if expected == "recorded" else time.time())) < 1


def _ids(mt: MemTree) -> dict:
    return dict(mt.store.con.execute("SELECT text, id FROM memories").fetchall())


def test_forgetting_a_memory_ends_every_fact_it_states():
    """One memory states Fly and the future Mars meant to replace it: forgetting it ends
    both, now and after Mars was to begin."""
    future = time.time() + 365 * 86400
    with MemTree("both") as mt:
        (mid,) = mt.add("api moves from Fly to Mars", at=1000.0)
        mt.kg.set_fact("api", "runs_on", "Fly", at=1000.0, source_id=mid)
        mt.kg.set_fact("api", "runs_on", "Mars", at=future, source_id=mid)
        assert mt.forget(mid) is True
        for at in (time.time() + 1, future + 1):
            assert mt.recall_facts(subject="api", at=at) == []


def test_invalidating_a_pair_at_a_future_start_ends_all_of_it():
    """Invalidating the whole pair at Mars's start ends Fly there too, and Mars never
    holds."""
    future = time.time() + 365 * 86400
    with MemTree("pairwide") as mt:
        mt.set_fact("api", "runs_on", "Fly", at=1000.0)
        mt.set_fact("api", "runs_on", "Mars", at=future)
        mt.kg.invalidate("api", "runs_on", at=future)
        assert mt.recall_facts(subject="api", at=future + 1) == []
        assert _found(mt, "api runs on", at=future + 1) == []


def test_an_explicit_end_is_not_undone_by_forgetting_a_later_value():
    future = time.time() + 365 * 86400
    with MemTree("explicit_end") as mt:
        mt.set_fact("api", "runs_on", "Fly", at=1000.0)
        mt.kg.invalidate("api", "runs_on", "Fly", at=future)  # ends then, whatever follows
        mt.set_fact("api", "runs_on", "Mars", at=future)
        assert mt.forget(_ids(mt)["api runs_on Mars"]) is True
        assert mt.recall_facts(subject="api", at=future + 1) == []


def test_an_unreadable_store_clock_falls_back_to_the_wall_clock():
    """A corrupt meta value made float() raise on every read and write."""
    with MemTree("clock_bad") as mt:
        mt.store.con.execute(
            "INSERT INTO meta(key,value) VALUES('clock','garbage')"
            " ON CONFLICT(key) DO UPDATE SET value=excluded.value"
        )
        mt.store.con.commit()
        assert abs(clock(mt.store.con) - time.time()) < 1
        mt.set_fact("api", "runs_on", "Fly")
        assert [f["object"] for f in mt.recall_facts(subject="api")] == ["Fly"]


def test_writes_during_a_clock_step_back_stay_in_order(monkeypatch):
    """Within the stepped-back hour every write got the same instant, so A and B
    never held."""
    with MemTree("clock_order") as mt:
        mt.set_fact("api", "runs_on", "A")
        back = time.time() - 1800  # NTP stepped the clock back half an hour
        monkeypatch.setattr(time, "time", lambda: back)
        mt.set_fact("api", "runs_on", "B")
        mt.set_fact("api", "runs_on", "C")
        rows = mt.timeline("api")
        assert [r["object"] for r in rows] == ["A", "B", "C"]
        assert all(r["invalid_at"] is None or r["invalid_at"] > r["valid_from"] for r in rows)
        assert [f["object"] for f in mt.recall_facts(subject="api")] == ["C"]


def test_every_write_records_the_store_clock(monkeypatch):
    """A write with its own date did not record now, so a clock stepped back showed
    the fact it ended as current again."""
    with MemTree("clock_every") as mt:
        mt.set_fact("api", "runs_on", "Fly", at=1000.0)
        start = time.time()
        monkeypatch.setattr(time, "time", lambda: start + 20)
        mt.kg.invalidate("api", "runs_on", "Fly", at=start + 20)
        monkeypatch.setattr(time, "time", lambda: start + 10)  # stepped back 10 s
        assert mt.recall_facts(subject="api") == []


def test_a_value_ended_in_the_future_is_cut_short_by_a_new_one():
    now = time.time()
    with MemTree("planned_end") as mt:
        mt.set_fact("api", "runs_on", "Fly", at=now - 100)
        mt.kg.invalidate("api", "runs_on", "Fly", at=now + 200)
        mt.set_fact("api", "runs_on", "Hetzner", at=now + 100)
        later = [f["object"] for f in mt.recall_facts(subject="api", at=now + 150)]
        assert later == ["Hetzner"]
        assert _found(mt, "api runs on", at=now + 150) == ["api runs_on Hetzner"]


def test_a_forgotten_fact_still_bounds_history():
    """It held from 2000 until it was forgotten: an older write would overlap it."""
    with MemTree("bound") as mt:
        mt.set_fact("api", "runs_on", "Fly", at=2000.0)
        (hit,) = mt.search("api runs on", threshold=0.0).records
        assert mt.forget(hit.id) is True
        for at in (1000.0, 3000.0):  # before it began, and while it held
            with pytest.raises(MemTreeError):
                mt.set_fact("api", "runs_on", "Hetzner", at=at)
        mt.set_fact("api", "runs_on", "Hetzner")  # from now on is fine


def test_the_refusal_says_how_to_bring_the_old_value_back():
    """Forgetting the future value leaves the old one ending where it was to begin;
    only setting it again clears that, and reconcile would not."""
    with MemTree("hint_back") as mt:
        mt.set_fact("api", "runs_on", "Fly")
        mt.set_fact("api", "runs_on", "Mars", at=time.time() + 30 * 86400)
        with pytest.raises(MemTreeError, match=r"set_fact / memory_fact"):
            mt.set_fact("api", "runs_on", "Fly")


def test_a_memory_that_states_facts_is_not_retired_alone():
    """Store.invalidate retired the memory alone: recall kept its fact, search lost it."""
    with MemTree("store_inv") as mt:
        mt.set_fact("api", "runs_on", "Fly")
        (hit,) = mt.search("api runs on", threshold=0.0).records
        with pytest.raises(MemTreeError, match="forget"):
            mt.store.invalidate(hit.id)
        assert _found(mt, "api runs on") == ["api runs_on Fly"]


def test_forget_ends_the_facts_of_a_memory_retired_alone():
    """A memory retired by itself (an older Store.invalidate) left its fact open, and
    forgetting it returned False and left it so: a dead end."""
    with MemTree("retired_alone") as mt:
        mt.set_fact("api", "runs_on", "Mars", at=time.time() + 86400)
        mid = _ids(mt)["api runs_on Mars"]
        with immediate(mt.store.con):
            retire_memory(mt.store.con, mid, time.time())
        assert mt.forget(mid) is True
        mt.set_fact("api", "runs_on", "Fly")
        assert [f["object"] for f in mt.recall_facts(subject="api")] == ["Fly"]
        assert mt.forget(mid) is False  # nothing left to end


def test_store_invalidate_of_a_retired_memory_is_a_no_op():
    """It raised for a fact's memory retired long ago, pointing to a forget that does
    nothing."""
    with MemTree("inv_retired") as mt:
        mt.set_fact("db", "is", "pg", at=1000.0)
        mt.set_fact("db", "is", "mysql", at=2000.0)
        assert mt.store.invalidate(_ids(mt)["db is pg"]) is False


def test_store_invalidate_leaves_an_ended_note_as_recorded():
    """Dated before a note's recorded end, it cut that end back: rewriting history."""
    with MemTree("inv_ended") as mt:
        vec = mt.embedder.embed(["an old note"])[0]
        end = time.time() - 86400
        mid = mt.store.add(
            "an old note",
            embedding=vec,
            model=mt.embedder.model,
            dim=mt.embedder.dim,
            valid_from=1000.0,
            invalid_at=end,
        )
        assert mt.store.invalidate(mid, at=1500.0) is False
        assert mt.get(mid).invalid_at == end


def test_store_invalidate_ends_a_note_due_to_end_later():
    with MemTree("inv_due") as mt:
        vec = mt.embedder.embed(["a plain note"])[0]
        mid = mt.store.add(
            "a plain note",
            embedding=vec,
            model=mt.embedder.model,
            dim=mt.embedder.dim,
            invalid_at=time.time() + 86400,
        )
        assert _found(mt, "a plain note") == ["a plain note"]
        assert mt.store.invalidate(mid) is True
        assert _found(mt, "a plain note") == []


def test_forgetting_a_memory_leaves_the_same_fact_stated_by_another_alone():
    """Fly now, Mars from day 10, Fly again from day 20: forgetting the day-20 Fly also
    ended today's Fly, which another memory states, since facts closed by triple."""
    day = 86400
    with MemTree("same_triple") as mt:
        now = time.time()
        mt.set_fact("api", "runs_on", "Fly")
        mt.set_fact("api", "runs_on", "Mars", at=now + 10 * day)
        mt.set_fact("api", "runs_on", "Fly", at=now + 20 * day)
        (later_fly,) = mt.store.con.execute(
            "SELECT id FROM memories WHERE text='api runs_on Fly' ORDER BY valid_from DESC LIMIT 1"
        ).fetchone()
        assert mt.forget(later_fly) is True
        for at, obj in ((None, "Fly"), (now + 5 * day, "Fly"), (now + 15 * day, "Mars")):
            assert [f["object"] for f in mt.recall_facts(subject="api", at=at)] == [obj]


def test_forget_dated_back_leaves_a_recorded_end_alone():
    """Dated before a memory's recorded end, it moved that end, and the memory then
    disagreed with its fact."""
    with MemTree("forget_back") as mt:
        mt.set_fact("api", "runs_on", "Fly", at=1000.0)
        mt.set_fact("api", "runs_on", "Mars", at=2000.0)
        fly = _ids(mt)["api runs_on Fly"]
        assert mt.kg.forget_memory(fly, at=1500.0) is False
        assert mt.get(fly).invalid_at == 2000.0
        assert [f["object"] for f in mt.recall_facts(subject="api", at=1750.0)] == ["Fly"]
        assert _found(mt, "api runs on", at=1750.0) == ["api runs_on Fly"]


def test_a_refused_fact_leaves_no_memory():
    with MemTree("refused") as mt:
        mt.set_fact("api", "runs_on", "Hetzner", at=2000.0)
        with pytest.raises(MemTreeError):
            mt.set_fact("api", "runs_on", "Fly", at=1000.0)  # older than the current fact
        assert mt.stats()["total"] == 1


def test_a_memory_stays_while_any_fact_it_states_is_true():
    with MemTree("two_facts") as mt:
        (mid,) = mt.add("Dana moved to Milan and joined Acme")
        mt.kg.set_fact("Dana", "lives_in", "Milan", source_id=mid)
        mt.kg.set_fact("Dana", "works_at", "Acme", source_id=mid)
        mt.set_fact("Dana", "works_at", "Globex")
        assert mt.get(mid).invalid_at is None
        mt.set_fact("Dana", "lives_in", "Rome")
        assert mt.get(mid).invalid_at is not None


def test_retiring_a_memory_is_audited():
    with MemTree("audit_retire") as mt:
        mt.set_fact("api", "runs_on", "Fly")
        (old,) = mt.search("api runs on", threshold=0.0).records
        mt.set_fact("api", "runs_on", "Hetzner")
        events = mt.store.con.execute("SELECT event FROM history WHERE mid=?", (old.id,))
        assert [e["event"] for e in events] == ["add", "invalidate"]


def test_an_outdated_extracted_fact_is_kept_as_history_not_as_current():
    """It is refused as a fact, and its text used to stay behind as a live memory."""
    with MemTree("outdated") as mt:
        mt.set_fact("Alice", "lives_in", "Rome", at=200.0)
        _say(mt, ("Alice", "lives_in", "Turin"), at=100.0)
        assert _found(mt, "Alice lives in") == ["Alice lives_in Rome"]
        assert _found(mt, "Alice lives in", at=150.0) == ["Alice lives_in Turin"]


FACT = {"subject": "api", "predicate": "runs_on", "object": "Hetzner", "text": "api on Hetzner"}
NOTE = "We moved the api to Hetzner last week"


def _reconcile(mt: MemTree, reply: str) -> list[str]:
    llm = lambda system, user: reply  # noqa: E731
    return consolidate(mt.store, mt.embedder, mt.kg, NOTE, infer=True, llm=llm)


@pytest.mark.parametrize(
    "reply",
    [
        json.dumps([FACT]),
        f"```json\n{json.dumps([FACT], indent=2)}\n```",
        f"Here are the facts [extracted]:\n\n{json.dumps([FACT])}\n\nLet me know!",
        json.dumps({"facts": [FACT]}),
        json.dumps(FACT),
        f"<think>maybe {json.dumps([{**FACT, 'object': 'Fly'}])}?</think>\n{json.dumps([FACT])}",
        f"{json.dumps([FACT])} (see [1], or [] if you disagree)",
    ],
    ids=["plain", "fence", "chatty", "in an object", "a single fact", "thinking", "footnotes"],
)
def test_facts_are_read_however_the_llm_wraps_them(reply):
    with MemTree("wrapped") as mt:
        _reconcile(mt, reply)
        assert [f["object"] for f in mt.recall_facts(subject="api")] == ["Hetzner"]
        assert _found(mt, "api Hetzner") == ["api on Hetzner"]


OTHER = {"subject": "api", "predicate": "owner", "object": "Dana", "text": "api owned by Dana"}
UNUSABLE = {
    "cut off": json.dumps([FACT])[:-5],
    "cut off after one fact": json.dumps([FACT, OTHER])[:-5],
    "cut off around an inner list": '[{"subject": "api", "src": [{"text": "JUNK"}]',
    "cut off while thinking": f"<think>maybe {json.dumps([FACT])}",
    "two lists": f"{json.dumps([FACT])} and also {json.dumps([OTHER])}",
    "two objects": json.dumps(FACT) + json.dumps(OTHER),
    "two lists in an object": json.dumps({"results": [FACT], "more": [OTHER]}),
    "an example first": f"Example: {json.dumps([OTHER])}\nAnswer: {json.dumps([FACT])}",
    "words among facts": json.dumps([FACT, "and Dana owns it"]),
    "text without a fact": '[{"text": "hello"}]',
    "prose": "I could not find any JSON.",
    "none, in prose": "I would return [] here, but I am not sure.",
    "empty": "",
    "a list of words": '["api", "Hetzner"]',
    "an empty fact": "[{}]",
    "a number": "42",
    "endless brackets": "[" * 100_000,
    "a wall of brackets": "word [ " * 50_000,
    "not text": 42,
}


@pytest.mark.parametrize("reply", UNUSABLE.values(), ids=UNUSABLE.keys())
def test_a_note_survives_an_unusable_llm_reply(reply):
    """It used to be dropped, in whole or in part, without an error. Unless a reply is
    exactly one clear answer, the note itself is the safer thing to keep."""
    with MemTree("unusable") as mt:
        assert len(_reconcile(mt, reply)) == 1
        assert _found(mt, "api Hetzner") == [NOTE]


def test_reconcile_says_what_really_happened(monkeypatch):
    def reconcile(reply: str | None) -> str:
        fake = type("LLM", (), {"generate": lambda self, s, u: type("R", (), {"text": reply})})
        monkeypatch.setitem(mcp_server._shared(), "llm", fake() if reply is not None else None)
        r = _call("memory_reconcile", {"project": "honest", "observation": NOTE})
        return r["result"]["content"][0]["text"]

    assert "1 fact" in reconcile(json.dumps([FACT]))
    assert "as written" in reconcile("no JSON here")
    assert "as written" in reconcile(None)  # no LLM configured: nothing was extracted
    assert "nothing stored" in reconcile("```json\n[]\n```")  # the LLM found nothing lasting
    with MemTree("honest") as mt:
        mt.set_fact("api", "runs_on", "Mars", at=4_000_000_000.0)
    reply = reconcile(json.dumps([FACT]))
    assert "outdated" in reply  # kept as history, not as written
    assert "dated in the future" in reply and "forget" in reply  # why, and what to do


@pytest.mark.parametrize(
    "items",
    [
        [{"subject": "api", "predicate": "region", "object": "eu"}],
        [{"text": "the team likes Hetzner"}],
    ],
    ids=["beside a fact", "beside a note"],
)
def test_reconcile_reports_every_refusal(monkeypatch, items):
    """A refusal and its hint were dropped whenever the same note stored anything else,
    and beside a plain note the reply said only "stored as written"."""
    refused = {"subject": "api", "predicate": "runs_on", "object": "Hetzner"}
    reply = json.dumps([*items, refused])
    fake = type("LLM", (), {"generate": lambda self, s, u: type("R", (), {"text": reply})})
    monkeypatch.setitem(mcp_server._shared(), "llm", fake())
    with MemTree("mixed") as mt:
        mt.set_fact("api", "runs_on", "Fly")
        mt.set_fact("api", "runs_on", "Mars", at=4_000_000_000.0)
    r = _call("memory_reconcile", {"project": "mixed", "observation": NOTE})
    lines = r["result"]["content"][0]["text"].splitlines()
    assert any(line.startswith(("reconciled into 1", "stored as written")) for line in lines)
    assert any(line.startswith("already outdated") for line in lines)
    (history,) = [line.split(": ")[1] for line in lines if line.startswith("already outdated")]
    assert any(
        line.startswith(f"refused {history}: ") and "dated in the future" in line for line in lines
    )
    assert lines[0] == mcp_server.UNTRUSTED.strip()  # it echoes what the LLM extracted


def test_reconcile_counts_facts_not_memories(monkeypatch):
    """One memory states two facts; restating both said "reconciled into 1 fact(s)"."""
    reply = json.dumps(
        [
            {"subject": "api", "predicate": "runs_on", "object": "Fly"},
            {"subject": "api", "predicate": "region", "object": "eu"},
        ]
    )
    fake = type("LLM", (), {"generate": lambda self, s, u: type("R", (), {"text": reply})})
    monkeypatch.setitem(mcp_server._shared(), "llm", fake())
    with MemTree("count_facts") as mt:
        (mid,) = mt.add("the api runs on Fly in eu")
        mt.kg.set_fact("api", "runs_on", "Fly", source_id=mid)
        mt.kg.set_fact("api", "region", "eu", source_id=mid)
    r = _call("memory_reconcile", {"project": "count_facts", "observation": NOTE})
    assert r["result"]["content"][0]["text"] == f"reconciled into 2 fact(s): {mid}"


def test_odd_types_from_the_llm_do_not_stop_the_message():
    items = [
        {"subject": "api", "predicate": "port", "object": 5432},
        {"subject": ["api"], "predicate": "has", "object": {"a": 1}, "text": "an odd one"},
        {"subject": "api", "predicate": "owner", "object": "Dana", "text": ["not", "text"]},
    ]
    with MemTree("odd_types") as mt:
        llm = lambda system, user: json.dumps(items)  # noqa: E731
        consolidate(mt.store, mt.embedder, mt.kg, "m", infer=True, llm=llm)
        assert {f["object"] for f in mt.recall_facts(subject="api")} == {"5432", "Dana"}
        assert "an odd one" in _found(mt, "odd one api")


def test_a_fact_from_before_the_link_is_found_once_set_again():
    """Facts saved before every fact had a memory are edges with none beside them."""
    with MemTree("older_fact") as mt:
        mt.kg.set_fact("api", "runs_on", "Fly", at=100.0)
        assert _found(mt, "api runs on") == []
        mt.set_fact("api", "runs_on", "Fly", at=500.0)  # keeps its original start date
        assert len(mt.recall_facts(subject="api", at=200.0)) == 1
        assert _found(mt, "api runs on", at=200.0) == ["api runs_on Fly"]


SECRET = "hunter2hunter2xyz"


@pytest.mark.parametrize(
    "fact",
    [
        ("svc", "password", SECRET),
        ("prod", "DB_PASSWORD", SECRET),
        ("db", "password is", SECRET),
        ("password", "=", SECRET),
        ("api_key", ":", SECRET),
        ("password", f"= {SECRET}", "for prod"),
    ],
)
def test_a_secret_split_across_a_fact_is_redacted(fact):
    """Each part is harmless alone, so redacting them one by one misses it (rule P5)."""
    s, p, o = fact
    args = {"project": "splitsecret", "subject": s, "predicate": p, "object": o}
    reply = _call("memory_fact", args)["result"]["content"][0]["text"]
    assert SECRET not in reply
    with MemTree("splitsecret") as mt:
        assert mt.stats()["edges"] == 1
        mt.checkpoint()
        assert SECRET.encode() not in mt.store.path.read_bytes()


def test_a_secret_extracted_by_the_llm_is_redacted():
    with MemTree("llmsecret") as mt:
        _say(mt, ("svc", "password", SECRET), text="the {} uses {} {}")
        assert mt.stats()["edges"] == 1
        mt.checkpoint()
        assert SECRET.encode() not in mt.store.path.read_bytes()


@pytest.mark.parametrize(
    "fact",
    [
        ("api", "secret_store", "Vault"),
        ("svc", "api_key", "rotated monthly"),
        ("app", "password_policy", "12 characters"),
        ("prod", "database", "postgres://app@db.internal/main"),
    ],
)
def test_facts_about_secrets_are_not_secrets(fact):
    with MemTree("aboutsecrets") as mt:
        mt.set_fact(*fact)
        assert _found(mt, " ".join(fact)) == [" ".join(fact)]


@pytest.mark.parametrize("seed", range(25))
def test_search_and_recall_agree_after_any_sequence(seed):
    """Every memory here states a fact, so the live memories must be exactly the
    current facts after each step, whatever the order of events."""
    rng = random.Random(seed)
    clock = 1000.0

    def fact() -> tuple[str, str, str]:
        return rng.choice("ab"), rng.choice(["likes", "owns"]), rng.choice(["tea", "ink", "oak"])

    with MemTree("agree") as mt:
        for _ in range(30):
            clock += 1
            at = clock if rng.random() < 0.8 else rng.uniform(1000.0, clock)  # sometimes outdated
            step = rng.choice(["set", "set", "say", "say", "forget_id", "forget_predicate"])
            live = mt.store.con.execute("SELECT id FROM memories WHERE invalid_at IS NULL")
            ids = sorted(r["id"] for r in live)
            if step == "set":
                with contextlib.suppress(MemTreeError):  # refused when outdated
                    mt.set_fact(*fact(), at=at)
            elif step == "say":
                _say(mt, *(fact() for _ in range(rng.randint(1, 3))), at=at)
            elif step == "forget_id" and ids:
                mt.forget(rng.choice(ids))
            elif step == "forget_predicate":
                mt.forget(predicate=rng.choice(["likes", "owns"]))
            facts = [f"{f['subject']} {f['predicate']} {f['object']}" for f in mt.recall_facts()]
            assert _found(mt, "a b likes owns tea ink oak", k=99) == sorted(facts), step


def test_concurrent_corrections_leave_one_fact_and_one_memory():
    def correct(city: str) -> None:
        with MemTree("concurrent") as mt:
            mt.set_fact("user", "lives_in", city)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(correct, [f"City{i}" for i in range(24)]))
    with MemTree("concurrent") as mt:
        (fact,) = mt.recall_facts(subject="user")
        assert _found(mt, "user lives in", k=50) == [f"user lives_in {fact['object']}"]


def test_forget_ends_a_memory_whose_end_is_text():
    """Stores from before validation can hold text where a time goes: forget raised
    TypeError on one, and forget is how such a row is got rid of."""
    with MemTree("forget_text") as mt:
        a, b = mt.add("a legacy note"), mt.add("another legacy note")
        mt.store.con.execute("UPDATE memories SET invalid_at='soon'")
        mt.store.con.commit()
        assert mt.forget(a[0])
        assert mt.store.invalidate(b[0])
        assert all(isinstance(mt.get(m[0]).invalid_at, float) for m in (a, b))


@pytest.mark.parametrize("column", ["valid_from", "invalid_at"])
def test_search_survives_a_time_that_is_not_a_number(capsys, column):
    """One such fact memory made every search that mentions its subject raise. SQLite
    sorts text after every number: a text start has not come, nor has a text end."""
    project = f"search_text_{column}"
    with MemTree(project) as mt:
        mt.set_fact("api", "runs_on", "Fly", at=1000.0)
        mt.add("api deploy notes")
        mt.store.con.execute(f"UPDATE memories SET {column}='last week' WHERE text LIKE '%Fly'")
        mt.store.con.commit()
        texts = [r.text for r in mt.search("api runs on Fly", threshold=0.0).records]
        assert ("api runs_on Fly" in texts) == (column == "invalid_at")
        assert "api deploy notes" in texts
    main(["search", "--project", project, "--toon", "--threshold", "0", "api runs on Fly"])
    assert "api deploy notes" in capsys.readouterr().out


def test_reconcile_counts_only_the_facts_it_restated(monkeypatch):
    """It counted every fact the memory ever stated, ended ones and ones the
    observation never mentioned: "reconciled into 3 fact(s)" for one."""
    reply = json.dumps([{"subject": "api", "predicate": "runs_on", "object": "Fly"}])
    fake = type("LLM", (), {"generate": lambda self, s, u: type("R", (), {"text": reply})})
    monkeypatch.setitem(mcp_server._shared(), "llm", fake())
    with MemTree("count_restated") as mt:
        (mid,) = mt.add("the api runs on Fly in eu")
        mt.kg.set_fact("api", "region", "eu", source_id=mid)
        mt.kg.set_fact("api", "runs_on", "Hetzner", at=1000.0, source_id=mid)
        mt.kg.set_fact("api", "runs_on", "Fly", at=2000.0, source_id=mid)
    r = _call("memory_reconcile", {"project": "count_restated", "observation": NOTE})
    assert r["result"]["content"][0]["text"] == f"reconciled into 1 fact(s): {mid}"


def test_forget_dated_back_never_moves_a_recorded_end():
    """A fact due to end later was cut to `at`, and its memory's past end with it."""
    with MemTree("forget_recorded") as mt:
        (m,) = mt.add("the api runs on Fly", at=1000.0)
        mt.store.invalidate(m, at=1500.0)  # it states nothing yet
        mt.kg.set_fact("api", "runs_on", "Fly", at=1000.0, source_id=m)
        mt.kg.set_fact("api", "runs_on", "Mars", at=time.time() + 30 * 86400)
        assert mt.kg.forget_memory(m, at=1200.0)
        assert mt.get(m).invalid_at == 1500.0
        (fly,) = [e for e in mt.timeline("api") if e["object"] == "Fly"]
        assert fly["invalid_at"] == 1500.0  # its fact ends with it


def test_forget_dated_back_keeps_a_memory_as_long_as_its_facts():
    """The memory ended at `at` while a fact it states held until later."""
    with MemTree("forget_multi") as mt:
        (m,) = mt.add("the api runs on Fly in eu", at=1000.0)
        mt.kg.set_fact("api", "runs_on", "Fly", at=1000.0, source_id=m)
        mt.kg.set_fact("api", "region", "eu", at=1000.0, source_id=m)
        mt.kg.set_fact("api", "region", "us", at=3000.0)  # eu held until 3000
        assert mt.kg.forget_memory(m, at=2000.0)
        assert mt.get(m).invalid_at == 3000.0


def test_forget_dated_ahead_ends_the_facts_of_a_memory_that_already_ended():
    """A memory retired alone (as stores could be) kept its facts current until `at`,
    while search had already dropped it."""
    with MemTree("forget_ahead") as mt:
        (m,) = mt.add("the api runs on Fly", at=1000.0)
        mt.kg.set_fact("api", "runs_on", "Fly", at=1000.0, source_id=m)
        retire_memory(mt.store.con, m, 1500.0)
        mt.store.con.commit()
        assert mt.kg.forget_memory(m, at=time.time() + 30 * 86400)
        assert mt.recall_facts(subject="api") == []
        assert mt.get(m).invalid_at == 1500.0
