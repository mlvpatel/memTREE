"""MemTree — the public facade wiring store + embedder + KG + retrieval +
consolidation + reranker + serialization. Every instance is one project (one DB)."""

from __future__ import annotations

import os
import sys
from typing import Optional

from .config import get_profile
from .consolidate import consolidate, record_fact
from .errors import EmbedderIdentityMismatchError, MemTreeError
from .factory import make_embedder, make_llm, make_reranker, requested_reranker
from .kg import KnowledgeGraph, kg_boost_fn
from .llm import as_callable
from .redact import redact, scrub_fact, scrub_warn
from .reflect import Observation, reflect as _reflect
from .retrieve import RetrievalResult, search
from .schema import clock
from .serialize import serialize
from .store import TIERS, Record, Store
from .validate import check_size, validate_text


_CONFIGURED = object()  # "use the configured reranker"; None means none


class MemTree:
    def __init__(self, project: str, *, embedder=None, llm=None, reranker=_CONFIGURED):
        self.project = project
        self.store = Store(project)
        self.embedder = embedder or make_embedder()
        self.kg = KnowledgeGraph(self.store.con)
        self._llm = llm if llm is not None else make_llm()
        self._reranker = make_reranker() if reranker is _CONFIGURED else reranker

    def add(
        self,
        text: str,
        *,
        tier: str = "episodic",
        source: Optional[str] = None,
        infer: bool = False,
        at: Optional[float] = None,
        entities: Optional[list] = None,
        refused: Optional[list[str]] = None,
        stated: Optional[list[str]] = None,
    ) -> list[str]:
        text = validate_text(text)
        if tier not in TIERS:
            raise MemTreeError(f"invalid tier {tier!r}; expected one of {TIERS}")
        if tier == "observation":
            raise MemTreeError("observations come from reflect, which records what each rests on")
        if tier in ("core", "proposed") and at is not None:
            # Backdated it would claim an older date; dated ahead it would count against
            # the limit while hidden from memory_core until it began (decision 21).
            raise MemTreeError("a pin holds from now: `at` cannot date one")
        if tier in ("core", "proposed") and infer:
            raise MemTreeError("a pin is stored as written: `infer` does not apply to it")
        text, secrets = redact(text)  # P5: scrub credentials before persist AND before any LLM
        check_size(text, hint="split it into several memories")
        if secrets:
            print(f"memTREE: redacted {len(secrets)} secret(s) before storing", file=sys.stderr)
        source = _source(source)
        llm_cb = None
        if infer and self._llm is not None:
            llm_cb = as_callable(self._llm)
        return consolidate(
            self.store,
            self.embedder,
            self.kg,
            text,
            tier=tier,
            infer=infer,
            llm=llm_cb,
            source=source,
            at=at,
            entities=entities,
            refused=refused,
            stated=stated,
        )

    def search(
        self,
        query: str,
        *,
        k: int = 8,
        tier: Optional[str] = None,
        at: Optional[float] = None,
        threshold: Optional[float] = None,
    ) -> RetrievalResult:
        try:
            self.embed_missing()  # captures land without a vector (decision 22)
        except EmbedderIdentityMismatchError:
            raise  # the search itself would refuse this store
        except Exception as e:  # noqa: BLE001 — a backend failure must not cost the search
            print(
                f"memTREE: could not embed memories stored without a vector "
                f"({type(e).__name__}: {e}); searching without them",
                file=sys.stderr,
            )
        return search(
            self.store,
            self.embedder,
            query,
            k=k,
            tier=tier,
            at=at,
            threshold=threshold,
            reranker=self._reranker,
            kg_boost=kg_boost_fn(self.kg),
        )

    def get(self, mid: str) -> Optional[Record]:
        return self.store.get(mid)

    def core(self) -> list[Record]:
        """The pinned memories that hold now, oldest first (decision 21)."""
        return self.store.core()

    def reflect(self, *, local_only: bool = False) -> list[Observation]:
        """Draw observations from the memories added since the last run (decision 24).
        With `local_only`, refuse an LLM off this machine: a run sends many memories."""
        if self._llm is None:
            raise MemTreeError("reflect needs an LLM: set MEMTREE_LLM (retrieval never does)")
        if local_only and self._llm.is_external:
            raise MemTreeError(
                "reflect would send this project's stored memories off this machine, so only "
                "its owner can start it: run `memtree reflect` in a terminal"
            )
        return _reflect(self.store, self.embedder, as_callable(self._llm))

    def forget(self, mid: Optional[str] = None, *, predicate: Optional[str] = None) -> bool:
        if predicate:
            return self.kg.invalidate_predicate(predicate) > 0
        if not mid:
            raise MemTreeError("forget requires an id or predicate")
        return self.kg.forget_memory(mid)  # and the facts it states

    def purge(self, mid: str) -> bool:
        """Hard-remove one memory's text everywhere (audited). Use `forget` for
        normal supersede — this is for a secret that must not survive."""
        return self.store.purge(mid)

    def reconcile(
        self,
        observation: str,
        *,
        source: Optional[str] = None,
        at: Optional[float] = None,
        refused: Optional[list[str]] = None,
        stated: Optional[list[str]] = None,
    ) -> list[str]:
        """`refused` collects why any fact was refused as out of order, and `stated` the
        id of the memory stating each fact recorded, one per fact."""
        return self.add(
            observation,
            tier="semantic",
            source=source,
            infer=True,
            at=at,
            refused=refused,
            stated=stated,
        )

    # ---- temporal knowledge graph (deterministic, no LLM required) ----
    def set_fact(
        self,
        subject: str,
        predicate: str,
        obj: str,
        *,
        at: Optional[float] = None,
        source: Optional[str] = None,
    ) -> None:
        """Assert subject-predicate-object, superseding any prior value (keep both).
        `recall_facts` and `search` both see the new value and stop seeing the old."""
        for part, name in zip((subject, predicate, obj), ("subject", "predicate", "object")):
            validate_text(part, what=f"a fact's {name}")
        fact = scrub_fact(subject, predicate, obj)
        check_size(" ".join(fact), what="a fact", hint="store long text as a note")
        if fact != (subject, predicate, obj):
            print("memTREE: redacted a secret in a fact before storing", file=sys.stderr)
        source = _source(source)
        record_fact(
            self.store, self.embedder, self.kg, fact, text=" ".join(fact), source=source, at=at
        )

    def recall_facts(
        self,
        *,
        subject: Optional[str] = None,
        predicate: Optional[str] = None,
        at: Optional[float] = None,
    ) -> list[dict]:
        """Currently-valid facts (or those valid at `at` for an as-of query)."""
        return self.kg.query(subject=subject, predicate=predicate, at=at)

    def timeline(self, subject: str) -> list[dict]:
        """All facts about a subject, valid and superseded, oldest first."""
        return self.kg.timeline(subject)

    def reembed(self) -> int:
        """Migrate this project's DB to the currently-configured embedder."""
        return self.store.reembed(self.embedder)

    def embed_missing(self) -> int:
        """Embed the memories stored without a vector, such as hook captures."""
        return self.store.embed_missing(self.embedder)

    def checkpoint(self) -> None:
        """Fold WAL into the main file — run before backing up the .db by copying it."""
        self.store.checkpoint()

    def stats(self) -> dict:
        con = self.store.con
        by_tier = {
            row["tier"]: row["c"]
            for row in con.execute("SELECT tier, COUNT(*) c FROM memories GROUP BY tier")
        }
        now = clock(con)  # active = true now
        active = con.execute(
            "SELECT COUNT(*) c FROM memories WHERE valid_from<=? AND "
            "(invalid_at IS NULL OR invalid_at>?)",
            (now, now),
        ).fetchone()["c"]
        edges = con.execute("SELECT COUNT(*) c FROM edges").fetchone()["c"]
        requested = os.environ.get("MEMTREE_EMBED") or get_profile().embedder
        runtime = getattr(self.embedder, "model", None)
        rr = self._reranker
        reranker = None if rr is None else getattr(rr, "name", type(rr).__name__)
        return {
            "project": self.project,
            "total": self.store.count(),
            "active": active,
            "by_tier": by_tier,
            "edges": edges,
            "embedder": self.store.embedder_identity(),
            "embedder_requested": requested,
            "embedder_runtime": runtime,
            "embedder_stub": runtime == "stub",
            "reranker_requested": requested_reranker(),
            "reranker": reranker,  # None: fused order
            "captures_dropped": self.store.dropped_captures(),  # turns lost to a busy store
            "db": str(self.store.path),
        }

    def serialize(self, records: list[Record]) -> str:
        return serialize(records)

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> "MemTree":
        return self

    def __exit__(self, *exc: object) -> None:
        """`with MemTree(project) as mt:` — closing matters: an open connection
        holds its sqlite file handles (and, after a failure, could hold a write
        lock) until the interpreter gets around to collecting it."""
        self.close()


def _source(source: Optional[str]) -> Optional[str]:
    """A source as stored: a string within the limit and valid Unicode (checked as
    given, so masking stays cheap), its secrets masked. None stays None."""
    if source is not None:
        if not isinstance(source, str):
            raise MemTreeError(f"a source must be a string, got {type(source).__name__}")
        check_size(source, what="a source", hint="shorten it")
        if source == "reflect":
            raise MemTreeError("the source `reflect` is kept for observations; name another")
    return scrub_warn(source, label="source")
