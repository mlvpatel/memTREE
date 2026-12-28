"""The LongMemEval runner in scripts/bench.py (decision 23), on a tiny made-up file."""

import importlib.util
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.setenv("MEMTREE_THRESHOLD", "0")  # the stub embedder is weak by design
    spec = importlib.util.spec_from_file_location("bench", ROOT / "scripts" / "bench.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _turn(role, content, has_answer=False):
    t = {"role": role, "content": content}
    return {**t, "has_answer": True} if has_answer else t


SHARED = [
    _turn("user", "I adopted a golden retriever called Rex"),
    _turn("assistant", "Congratulations on adopting Rex"),
]
MARKED = [
    _turn("user", "I adopted a golden retriever called Rex", has_answer=True),
    _turn("assistant", "Congratulations on adopting Rex"),
]
EVIDENCE = [
    _turn("user", "Our staging server now runs in Frankfurt", has_answer=True),
    _turn("assistant", "Noted: staging runs in Frankfurt"),
    _turn("user", "Thanks"),
]


def _q(qid, question, sessions, answer):
    return {
        "question_id": qid,
        "question_type": "single-session-user",
        "question": question,
        "answer": "x",
        "question_date": "2023/05/30 (Tue) 10:00",
        "haystack_session_ids": [sid for sid, _ in sessions],
        "haystack_dates": ["2023/05/20 (Sat) 02:21" for _ in sessions],
        "haystack_sessions": [turns for _, turns in sessions],
        "answer_session_ids": answer,
    }


@pytest.fixture
def data(tmp_path):
    questions = [
        _q("q1", "Where does the staging server run?", [("s1", SHARED), ("s2", EVIDENCE)], ["s2"]),
        # each question's copy of a session carries its own `has_answer` marks
        _q("q2", "What is my dog called?", [("s1", MARKED)], ["s1"]),
        _q("q3_abs", "What colour is my boat?", [("s1", SHARED)], []),
    ]
    path = tmp_path / "longmemeval_s_cleaned.json"
    path.write_text(json.dumps(questions))
    return path


def test_dates_are_read_as_utc(bench):
    want = datetime(2023, 5, 20, 2, 21, tzinfo=timezone.utc).timestamp()
    assert bench.parse_date("2023/05/20 (Sat) 02:21") == want


def test_a_turn_is_a_user_message_and_the_reply_after_it(bench, data):
    q = json.loads(data.read_text())[0]
    turns = bench.turn_memories(q)
    texts = [t.text for t in turns]
    assert texts[1] == (
        "User:\nOur staging server now runs in Frankfurt\n\nAssistant:\nNoted: staging runs in Frankfurt"
    )
    assert texts[2] == "User:\nThanks"  # a message with no reply after it
    assert [t.has_answer for t in turns] == [False, True, False]
    assert [t.session for t in turns] == ["s1", "s2", "s2"]


def test_the_run_scores_recall_refusal_and_latency(bench, data):
    s = bench.run_longmemeval(data, k=10)
    assert (s["answerable"], s["abstention"]) == (2, 1)
    assert s["session_recall"][10] == 1.0 and s["turn_recall"][10] == 1.0
    assert s["refusal_accuracy"] == 0.0  # threshold 0 refuses nothing
    assert s["false_refusal"] == 0.0
    assert s["p95_ms"] >= s["p50_ms"] > 0


def test_a_session_shared_between_questions_is_embedded_once(bench, data):
    s = bench.run_longmemeval(data, k=10)
    assert s["embedded"] == 3  # s1 holds one turn and s2 two; s1 is in all three histories


def test_limit_runs_the_first_questions(bench, data):
    assert bench.run_longmemeval(data, k=10, limit=1)["answerable"] == 1


def test_the_run_never_downloads_and_never_touches_the_real_home(bench, data):
    real = os.environ["MEMTREE_HOME"]
    bench.run_longmemeval(data, k=10)
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert not any(Path(real).glob("lme-*.db"))  # a fresh home of its own


def test_main_prints_and_writes_the_table_with_its_protocol(bench, data, tmp_path, capsys):
    out = tmp_path / "results.md"
    bench.main(["--longmemeval", str(data), "--out", str(out)])
    table = out.read_text()
    assert table == capsys.readouterr().out.strip() + "\n"
    for row in ("Session recall @1 / @5 / @10", "Refusal accuracy", "p50 / p95"):
        assert row in table
    assert "sha256" in table and data.name in table and "k = 10" in table


def test_with_no_flag_the_small_bench_still_runs(bench, capsys):
    bench.main([])
    assert "recall@3" in capsys.readouterr().out


def test_a_cache_file_keeps_turn_vectors_between_runs(bench, data, tmp_path):
    cache = tmp_path / "vectors.db"
    assert bench.run_longmemeval(data, k=10, cache=cache)["embedded"] == 3
    again = bench.run_longmemeval(data, k=10, cache=cache)
    assert again["embedded"] == 0  # every history turn came from the file
    assert again["session_recall"][10] == 1.0


def test_the_cache_never_keeps_a_question(bench, data, tmp_path):
    import sqlite3

    cache = tmp_path / "vectors.db"
    bench.run_longmemeval(data, k=10, cache=cache)
    with sqlite3.connect(cache) as con:
        assert con.execute("SELECT COUNT(*) FROM v").fetchone()[0] == 3  # turns only


def test_a_cached_vector_is_used_only_by_the_model_that_made_it(bench, tmp_path):
    class Fake:
        def __init__(self, model, value):
            self.model, self.dim, self.value = model, 2, value

        def embed(self, texts):
            return [[self.value, 0.0] for _ in texts]

    path = tmp_path / "vectors.db"
    a = bench.CachedEmbedder(Fake("a", 1.0), path)
    a.embed(["hello"])
    a.close()
    b = bench.CachedEmbedder(Fake("b", 2.0), path)
    assert b.embed(["hello"]) == [[2.0, 0.0]]
    b.close()


def test_the_run_counts_weak_results_on_both_kinds_of_question(bench, data, monkeypatch):
    from dataclasses import replace

    class Doubtful:
        calibrated = True

        def __call__(self, query, records):
            return [replace(r, score=0.01) for r in records]

    monkeypatch.setattr(bench, "make_reranker", Doubtful)
    s = bench.run_longmemeval(data, k=10)
    assert (s["weak_ok"], s["weak_wrong"]) == (1, 2)
    assert s["session_recall"][10] == 1.0  # weak only flags; MEMTREE_REFUSE_WEAK refuses
    assert "Flagged weak (abstention questions) | 1/1" in bench.markdown(s)
