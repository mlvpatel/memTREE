"""Retrieval benchmark: recall@k, refusal accuracy, latency (p50/p95).

With no flag: a tiny built-in corpus (quick, offline). With `--longmemeval FILE`: the
published benchmark on LongMemEval_S, retrieval only, with memTREE's refusal scored on
the 30 abstention questions (decision 23). It never downloads anything and never calls
an LLM: put the data in data/ first.

Uses whatever embedder is configured (the offline stub by default). Stub embeddings
are weak by design — for representative numbers run with a real local embedder:
    MEMTREE_EMBED=nomic  uv run python scripts/bench.py     # Ollama
    MEMTREE_EMBED=bge-m3 uv run python scripts/bench.py     # needs `uv sync --extra flag`
    uv run python scripts/bench.py --longmemeval data/longmemeval_s_cleaned.json \\
        --out data/longmemeval-results.md --cache data/vectors.db
`--cache` keeps the history vectors between runs, so a rerun only searches.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sqlite3
import statistics
import sys
import tempfile
import time
from array import array
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple, Optional

os.environ.setdefault("MEMTREE_HOME", tempfile.mkdtemp(prefix="memtree-bench-"))

from memtree import __version__  # noqa: E402
from memtree.capture import _parts  # noqa: E402
from memtree.config import get_profile  # noqa: E402
from memtree.core import MemTree  # noqa: E402
from memtree.errors import MemTreeError  # noqa: E402
from memtree.factory import make_embedder, make_reranker  # noqa: E402
from memtree.redact import redact  # noqa: E402

CORPUS = [
    ("py", "Python is my primary programming language for data work"),
    ("berlin", "I moved to Berlin in 2024 for a new job at a startup"),
    ("coffee", "I drink two cups of coffee every morning before work"),
    ("guitar", "I have been learning to play the guitar on weekends"),
    ("dog", "My dog Rex is a golden retriever who loves the park"),
    ("thesis", "My university thesis was about distributed consensus algorithms"),
]

# (query, expected source id) — expected None means the system SHOULD refuse.
QUERIES = [
    ("which programming language do I use", "py"),
    ("Berlin new job startup", "berlin"),
    ("golden retriever dog park", "dog"),
    ("learning guitar on weekends", "guitar"),
    ("what is the capital of Mongolia", None),
    ("distributed consensus thesis", "thesis"),
]

KS = (1, 5, 10)  # recall cut-offs reported, up to the search's k
EMBED_BATCH = 32  # texts per model call when filling the vector cache
PROGRESS_EVERY = 25  # questions between progress lines on stderr


def _pct(sorted_vals: list[float], q: float) -> float:
    return sorted_vals[min(len(sorted_vals) - 1, int(q * len(sorted_vals)))]


def toy() -> None:
    mt = MemTree("bench")
    for sid, text in CORPUS:
        mt.add(text, source=sid)

    k = 3
    hits = answerable = refusals_ok = refusal_total = 0
    lat_ms: list[float] = []
    for query, expect in QUERIES:
        t0 = time.perf_counter()
        res = mt.search(query, k=k)
        lat_ms.append((time.perf_counter() - t0) * 1000)
        if expect is None:
            refusal_total += 1
            refusals_ok += int(res.refused)
        else:
            answerable += 1
            hits += int(expect in [r.source for r in res.records[:k]])

    lat_ms.sort()
    profile = os.environ.get("MEMTREE_PROFILE", "accuracy-max")
    embed = os.environ.get("MEMTREE_EMBED", "(profile default)")
    print(f"profile={profile}  embed={embed}  corpus={len(CORPUS)}  k={k}")
    print(f"recall@{k}    : {hits}/{answerable}")
    print(f"refusal-acc  : {refusals_ok}/{refusal_total}")
    print(
        f"latency ms   : p50={statistics.median(lat_ms):.1f}  p95={_pct(lat_ms, 0.95):.1f}  max={max(lat_ms):.1f}"
    )
    mt.close()


# ---- LongMemEval_S (decision 23) ------------------------------------------------


class Turn(NamedTuple):
    text: str
    session: str
    at: float
    has_answer: bool


def parse_date(s: str) -> float:
    """LongMemEval's "2023/05/20 (Sat) 02:21", read as UTC."""
    return datetime.strptime(s, "%Y/%m/%d (%a) %H:%M").replace(tzinfo=timezone.utc).timestamp()


def turn_memories(q: dict) -> list[Turn]:
    """Each user message with the assistant reply after it, the way capture stores a turn
    (decision 22); a message with no reply is a turn of its own."""
    turns = []
    for sid, date, session in zip(
        q["haystack_session_ids"], q["haystack_dates"], q["haystack_sessions"], strict=True
    ):
        at, i = parse_date(date), 0
        while i < len(session):
            msg = session[i]
            nxt = session[i + 1] if i + 1 < len(session) else None
            reply = nxt if msg["role"] == "user" and nxt and nxt["role"] == "assistant" else None
            if msg["role"] == "user":
                text = f"User:\n{msg['content']}"
                if reply:
                    text += f"\n\nAssistant:\n{reply['content']}"
            else:
                text = f"Assistant:\n{msg['content']}"
            hit = bool(msg.get("has_answer")) or bool(reply and reply.get("has_answer"))
            turns.append(Turn(text, sid, at, hit))
            i += 2 if reply else 1
    return turns


class CachedEmbedder:
    """The configured embedder, its vectors kept by model and text so a session shared
    between histories is embedded once. In a SQLite file, not RAM: _S holds many turns.
    With `--cache` the file outlives the run. While `storing` is off (the search) a
    vector is computed but never kept, so a question is always embedded for real."""

    def __init__(self, inner, path: Path):
        self.inner = inner
        self.con = sqlite3.connect(path)
        self.con.execute("CREATE TABLE IF NOT EXISTS v(h TEXT PRIMARY KEY, vec BLOB)")
        self.computed = 0
        self.storing = True

    def __getattr__(self, name: str):  # model, dim, fallback_for: the embedder's own
        return getattr(self.inner, name)

    def _key(self, text: str) -> str:
        keyed = f"{self.inner.model}\n{text}".encode("utf-8", "surrogatepass")
        return hashlib.sha256(keyed).hexdigest()

    def embed(self, texts: list[str]) -> list[list[float]]:
        keys = [self._key(t) for t in texts]
        have: dict[str, bytes] = {}
        for h in set(keys):
            row = self.con.execute("SELECT vec FROM v WHERE h=?", (h,)).fetchone()
            if row:
                have[h] = row[0]
        todo = list({h: t for h, t in zip(keys, texts) if h not in have}.items())
        for i in range(0, len(todo), EMBED_BATCH):
            chunk = todo[i : i + EMBED_BATCH]
            vecs = self.inner.embed([t for _, t in chunk])
            for (h, _), vec in zip(chunk, vecs, strict=True):
                have[h] = array("f", vec).tobytes()
                if self.storing:
                    self.con.execute("INSERT OR REPLACE INTO v VALUES(?,?)", (h, have[h]))
            if self.storing:
                self.computed += len(chunk)
        self.con.commit()
        out = []
        for h in keys:
            a = array("f")
            a.frombytes(have[h])
            out.append(list(a))
        return out

    def close(self) -> None:
        self.con.close()


def _add(mt: MemTree, t: Turn) -> list[str]:
    try:
        return mt.add(t.text, source=t.session, at=t.at)
    except MemTreeError:  # over the size limit: split as capture splits a long turn
        parts = _parts(redact(t.text)[0])
        return [mid for p in parts for mid in mt.add(p, source=t.session, at=t.at)]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run_longmemeval(
    path, *, k: int = 10, limit: Optional[int] = None, cache: Optional[Path] = None
) -> dict:
    """One fresh store per question in a temporary home (never ~/.memtree): add its
    history turn by turn, dated, then search the question once as of its date.
    `cache` keeps the history vectors in that file between runs."""
    if k < 1:
        raise SystemExit("k must be at least 1")
    path = Path(path)
    questions = json.loads(path.read_text())[:limit]
    os.environ["HF_HUB_OFFLINE"] = "1"  # never download a model mid-run
    old_home = os.environ.get("MEMTREE_HOME")
    ks = [x for x in KS if x <= k] or [k]
    sess_hits = dict.fromkeys(ks, 0)
    turn_hits = dict.fromkeys(ks, 0)
    answerable = abstention = refused_ok = refused_wrong = embedded = 0
    weak_ok = weak_wrong = 0  # a weak result on an abstention question is right
    lat: list[float] = []
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="memtree-lme-") as home:
        os.environ["MEMTREE_HOME"] = home
        emb = CachedEmbedder(make_embedder(), Path(cache or Path(home) / "vectors.db"))
        reranker = make_reranker()
        try:
            for n, q in enumerate(questions):
                turns = turn_memories(q)
                before = emb.computed
                emb.embed([t.text for t in turns])  # batched; the adds below hit the cache
                embedded += emb.computed - before
                with MemTree(f"lme-{n}", embedder=emb, reranker=reranker) as mt:
                    evidence = {mid for t in turns for mid in _add(mt, t) if t.has_answer}
                    emb.storing = False  # the question is embedded inside the timing
                    t0 = time.perf_counter()
                    res = mt.search(q["question"], k=k, at=parse_date(q["question_date"]))
                    lat.append((time.perf_counter() - t0) * 1000)
                    emb.storing = True
                if q["question_id"].endswith("_abs"):
                    abstention += 1
                    refused_ok += res.refused
                    weak_ok += res.weak
                else:
                    answerable += 1
                    refused_wrong += res.refused
                    weak_wrong += res.weak
                    ranked = [] if res.refused else res.records
                    want = set(q["answer_session_ids"])
                    for x in ks:
                        sess_hits[x] += any(r.source in want for r in ranked[:x])
                        turn_hits[x] += any(r.id in evidence for r in ranked[:x])
                if (n + 1) % PROGRESS_EVERY == 0:
                    mins = (time.perf_counter() - started) / 60
                    print(f"{n + 1}/{len(questions)} questions, {mins:.1f} min", file=sys.stderr)
        finally:
            emb.close()
            if old_home is None:
                os.environ.pop("MEMTREE_HOME", None)
            else:
                os.environ["MEMTREE_HOME"] = old_home
    lat.sort()

    def rate(hit: int, total: int) -> float:
        return hit / total if total else 0.0

    return {
        "file": path.name,
        "sha256": _sha256(path),
        "questions": len(questions),
        "answerable": answerable,
        "abstention": abstention,
        "session_recall": {x: rate(sess_hits[x], answerable) for x in ks},
        "turn_recall": {x: rate(turn_hits[x], answerable) for x in ks},
        "refused_ok": refused_ok,
        "refusal_accuracy": rate(refused_ok, abstention),
        "refused_wrong": refused_wrong,
        "false_refusal": rate(refused_wrong, answerable),
        "weak_ok": weak_ok,
        "weak_wrong": weak_wrong,
        "p50_ms": statistics.median(lat) if lat else 0.0,
        "p95_ms": _pct(lat, 0.95) if lat else 0.0,
        "embedded": embedded,
        "k": k,
        "embedder": f"{emb.model}:{emb.dim}",
        "reranker": getattr(reranker, "name", None) or "off",
        "threshold": get_profile().grounding_threshold,
        "minutes": (time.perf_counter() - started) / 60,
    }


def markdown(s: dict) -> str:
    """The README table and the protocol it ran under."""
    ks = sorted(s["session_recall"])
    cut = " / ".join(f"@{x}" for x in ks)

    def row(d: dict) -> str:
        return " / ".join(f"{d[x]:.3f}" for x in ks)

    return "\n".join(
        [
            f"### LongMemEval_S retrieval (memTREE {__version__})",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Questions | {s['questions']} ({s['answerable']} answerable, "
            f"{s['abstention']} abstention) |",
            f"| Session recall {cut} | {row(s['session_recall'])} |",
            f"| Turn recall {cut} | {row(s['turn_recall'])} |",
            f"| Refusal accuracy (abstention questions) | {s['refused_ok']}/{s['abstention']} "
            f"({s['refusal_accuracy']:.1%}) |",
            f"| Wrongly refused (answerable questions) | {s['refused_wrong']}/{s['answerable']} "
            f"({s['false_refusal']:.1%}) |",
            f"| Flagged weak (abstention questions) | {s['weak_ok']}/{s['abstention']} |",
            f"| Flagged weak (answerable questions) | {s['weak_wrong']}/{s['answerable']} |",
            f"| Search latency p50 / p95 | {s['p50_ms']:.0f} ms / {s['p95_ms']:.0f} ms |",
            "",
            "Protocol:",
            f"- data: `{s['file']}`, sha256 `{s['sha256']}`",
            f"- embedder `{s['embedder']}`, reranker `{s['reranker']}`, "
            f"threshold {s['threshold']}, k = {s['k']}",
            "- recall: an evidence session (or turn) among the top k; a refusal counts as a miss",
            f"- machine: {platform.platform()}, {os.cpu_count()} CPUs, "
            f"Python {platform.python_version()}",
            f"- run time: {s['minutes']:.1f} min, {s['embedded']} history turns embedded",
        ]
    )


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--longmemeval", metavar="FILE", help="LongMemEval_S JSON (decision 23)")
    ap.add_argument("--k", type=int, default=10, help="results per search (default 10)")
    ap.add_argument("--limit", type=int, help="only the first N questions (a quick check)")
    ap.add_argument("--out", metavar="FILE", help="also write the table here")
    ap.add_argument(
        "--cache", metavar="FILE", help="keep history vectors here between runs (by model)"
    )
    args = ap.parse_args(argv)
    if not args.longmemeval:
        toy()
        return
    table = markdown(
        run_longmemeval(args.longmemeval, k=args.k, limit=args.limit, cache=args.cache)
    )
    print(table)
    if args.out:
        Path(args.out).write_text(table + "\n")


if __name__ == "__main__":
    main()
