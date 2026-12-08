"""Typed errors. Some adapted from mempalace/backends/base.py (MIT)."""

from __future__ import annotations


class MemTreeError(Exception):
    pass


class ProjectNameError(MemTreeError):
    pass


class TimestampError(MemTreeError):
    pass


class FactOrderError(MemTreeError):
    """A fact older than the newest one for its subject+predicate, which began at `newest`."""

    def __init__(self, message: str, newest: float) -> None:
        super().__init__(message)
        self.newest = newest


class DimensionMismatchError(MemTreeError):
    pass


class EmbedderIdentityMismatchError(MemTreeError):
    pass


class SchemaVersionError(MemTreeError):
    pass


class CrossProjectAccessError(MemTreeError):
    pass
