"""Profile settings read from the environment."""

import pytest

from memtree.config import get_profile


@pytest.mark.parametrize("profile, default", [("accuracy-max", 0.30), ("lean", 0.12)])
def test_a_zero_threshold_is_kept_not_replaced_by_the_default(monkeypatch, profile, default):
    monkeypatch.setenv("MEMTREE_PROFILE", profile)
    monkeypatch.setenv("MEMTREE_THRESHOLD", "0")
    assert get_profile().grounding_threshold == 0.0
    monkeypatch.delenv("MEMTREE_THRESHOLD")
    assert get_profile().grounding_threshold == default
