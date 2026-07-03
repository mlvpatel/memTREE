"""Exercise the CLI surface end-to-end (add/search/get/forget/stats/new-db/toon/
timeline + refusal) so the user-facing contract is locked."""

from memtree.cli import main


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
