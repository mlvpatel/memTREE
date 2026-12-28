"""`memtree up` renderer — pure template substitution (no docker needed).
Enforces isolation I2 (per-project volume) and I3 (name validation) at render time."""

import pytest

from memtree import docker_up
from memtree.errors import ProjectNameError


def test_render_substitutes_and_isolates():
    text = docker_up.render_compose("alpha")
    assert "memtree_alpha" in text  # per-project volume name
    assert "${PROJECT}" not in text  # structural placeholder resolved in Python
    assert f"context: {docker_up._REPO_ROOT}" in text  # CONTEXT: the absolute repo path
    assert "ports:" not in text  # local-first: no published ports
    assert "${MEMTREE_PROFILE:-accuracy-max}" in text  # runtime var left for compose


def test_render_rejects_bad_name():
    with pytest.raises(ProjectNameError):
        docker_up.render_compose("../evil")


def test_write_compose_creates_isolated_file():
    p = docker_up.write_compose("beta")
    assert p.exists() and p.name == "beta.compose.yml"
    assert "memtree_beta" in p.read_text()
