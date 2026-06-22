"""Unit tests for latest-checkpoint discovery."""

import pytest

from dr_forge.reward.checkpoint import latest_checkpoint

pytestmark = pytest.mark.unit


def test_picks_highest_iteration_not_lexicographic(tmp_path):
    for n in (0, 9, 50, 100):
        (tmp_path / f"model_{n}.pt").write_text("x")
    (tmp_path / "not_a_model.pt").write_text("x")
    assert latest_checkpoint(tmp_path).name == "model_100.pt"


def test_none_when_empty(tmp_path):
    assert latest_checkpoint(tmp_path) is None


def test_none_when_missing_dir(tmp_path):
    assert latest_checkpoint(tmp_path / "nope") is None
