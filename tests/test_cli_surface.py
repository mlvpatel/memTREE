"""Exercise the CLI surface end-to-end (add/search/get/forget/stats/new-db/toon/
timeline + refusal) so the user-facing contract is locked."""

from memtree.cli import main
from memtree.core import MemTree


def test_add_search_get_forget_stats(capsys):
    main(["add", "--project", "cli_s", "hiking every weekend", "--source", "n1"])
    mid = capsys.readouterr().out.strip()

    main(["search", "--project", "cli_s", "weekend hiking", "--k", "3"])
    assert "hiking" in capsys.readouterr().out

    main(["get", "--project", "cli_s", mid])
    assert "hiking" in capsys.readouterr().out

    main(["forget", "--project", "cli_s", mid])
    assert "invalidated" in capsys.readouterr().out

    main(["stats", "--project", "cli_s"])
    assert '"total"' in capsys.readouterr().out

    main(["new-db", "--project", "cli_s2"])
    assert "ready" in capsys.readouterr().out


def test_search_refusal(capsys):
    main(["search", "--project", "cli_empty", "nothing stored here at all"])
    assert "(no memory)" in capsys.readouterr().out


def test_search_toon(capsys):
    main(["add", "--project", "cli_t", "alpha bravo charlie"])
    capsys.readouterr()
    main(["search", "--project", "cli_t", "alpha bravo", "--toon"])
    assert "alpha" in capsys.readouterr().out


def test_timeline_keeps_both(capsys):
    base = ["--project", "cli_tl", "--subject", "user", "--predicate", "lives_in"]
    main(["fact", *base, "--object", "Paris"])
    main(["fact", *base, "--object", "Berlin"])
    capsys.readouterr()
    main(["timeline", "--project", "cli_tl", "--subject", "user"])
    out = capsys.readouterr().out
    assert "Paris" in out and "Berlin" in out  # supersede keeps both


def test_timeline_shows_when_a_value_ends(capsys):
    """A value due to end later is current: the label alone hid that it ends."""
    base = ["--project", "cli_until", "--subject", "api", "--predicate", "runs_on"]
    main(["fact", *base, "--object", "Fly", "--at", "1000"])
    main(["fact", *base, "--object", "Mars", "--at", "4000000000"])
    capsys.readouterr()
    main(["timeline", "--project", "cli_until", "--subject", "api"])
    fly, mars = capsys.readouterr().out.splitlines()
    assert fly.startswith("[current] api runs_on Fly") and "until 2096-10-02" in fly
    assert mars.startswith("[planned] api runs_on Mars") and "until" not in mars


def test_timeline_gives_no_end_to_a_value_that_never_held(capsys):
    """A future value forgotten today printed "until today", as if it had held."""
    with MemTree("cli_never") as mt:
        mt.set_fact("api", "runs_on", "Mars", at=4_000_000_000.0)
        mt.forget(mt.search("api runs on", threshold=0.0, at=4_000_000_001.0).records[0].id)
    main(["timeline", "--project", "cli_never", "--subject", "api"])
    assert capsys.readouterr().out.splitlines() == ["[ended] api runs_on Mars"]


def test_timeline_survives_an_end_beyond_year_9999(capsys):
    """Stores from before timestamps were validated can hold one (a millisecond epoch)."""
    with MemTree("cli_far") as mt:
        mt.set_fact("api", "runs_on", "Fly", at=1000.0)
        mt.store.con.execute("UPDATE edges SET invalid_at=1.8e12")
        mt.store.con.commit()
    main(["timeline", "--project", "cli_far", "--subject", "api"])
    assert capsys.readouterr().out.splitlines() == [
        "[current] api runs_on Fly (until 1800000000000)"
    ]


def test_timeline_survives_a_timestamp_that_is_not_a_number(capsys):
    """Stores from before timestamps were validated can hold text where a time goes."""
    with MemTree("cli_text") as mt:
        mt.set_fact("api", "runs_on", "Fly", at=1000.0)
        mt.store.con.execute("UPDATE edges SET invalid_at='abc'")
        mt.store.con.commit()
    main(["timeline", "--project", "cli_text", "--subject", "api"])
    assert capsys.readouterr().out.splitlines() == ["[?] api runs_on Fly (until 'abc')"]


def test_timeline_prints_a_numeric_end_as_a_date_beside_a_text_start(capsys):
    with MemTree("cli_text_start") as mt:
        mt.set_fact("api", "runs_on", "Fly", at=1000.0)
        mt.store.con.execute("UPDATE edges SET valid_from='abc', invalid_at=2000.0")
        mt.store.con.commit()
    main(["timeline", "--project", "cli_text_start", "--subject", "api"])
    out = capsys.readouterr().out.splitlines()
    assert out == ["[?] api runs_on Fly (until 1970-01-01T00:33:20+00:00)"]
