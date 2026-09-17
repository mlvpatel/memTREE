"""Typed errors. Some adapted from mempalace/backends/base.py (MIT)."""

from __future__ import annotations


class MemTreeError(Exception):
    pass


class ProjectNameError(MemTreeError):
    pass


class TimestampError(MemTreeError):
    pass


class DimensionMismatchError(MemTreeError):
    pass


class EmbedderIdentityMismatchError(MemTreeError):
    pass


class SchemaVersionError(MemTreeError):
    pass


class CrossProjectAccessError(MemTreeError):
    pass
