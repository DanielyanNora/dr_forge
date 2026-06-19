"""Unit tests for reward-reflection metric formatting."""

import pytest

from dr_forge.reward.reflection import format_component_lines, format_global_lines

pytestmark = pytest.mark.unit


def _series(vals):
    return [(i, v) for i, v in enumerate(vals)]


SCALARS = {
    "Episode_Reward/base_height": _series([0.1, 0.5, 0.9]),
    "Episode_Reward/standing_bonus": _series([0.0, 2.0, 8.0]),
    "Episode_Reward/_oracle_upright": _series([0.0, 0.0, 0.0]),
    "Train/mean_reward": _series([5.0, 20.0, 40.0]),
    "Train/mean_episode_length": _series([100, 200, 250]),
    "Loss/value_function": _series([1.0, 0.5, 0.2]),
}


def test_component_lines_skip_oracle_and_nonreward():
    out = format_component_lines(SCALARS)
    assert "base_height" in out and "standing_bonus" in out
    assert "_oracle_upright" not in out  # zero-weight oracle hidden by default
    assert "Loss/value_function" not in out  # not an Episode_Reward tag
    assert "Max: 8.000" in out  # standing_bonus max


def test_component_lines_can_include_oracle():
    out = format_component_lines(SCALARS, include_zero_oracle=True)
    assert "_oracle_upright" in out


def test_global_lines():
    out = format_global_lines(SCALARS)
    assert "Train/mean_reward" in out and "Train/mean_episode_length" in out
    assert "Max: 40.000" in out


def test_subsampling_keeps_last_value():
    big = {"Episode_Reward/x": [(i, float(i)) for i in range(100)]}
    out = format_component_lines(big, n_points=5)
    assert "99.000" in out  # last value always retained
