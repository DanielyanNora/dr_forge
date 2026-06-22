"""Unit tests for the TaskSpec contract and registry."""

import pytest

from dr_forge.spec import (
    OracleKind,
    OracleSpec,
    get_spec,
    list_specs,
)

pytestmark = pytest.mark.unit


def test_recovery_spec_is_discoverable():
    assert "recovery_ayg" in list_specs()
    spec = get_spec("recovery_ayg")
    assert spec.gym_train_id == "Isaac-Recovery-Flat-Ayg-v0"
    assert spec.gym_play_id.endswith("-Play-v0")
    assert spec.oracle.kind == OracleKind.EVAL_SCRIPT
    assert {p.name for p in spec.params} >= {"friction", "added_base_mass", "push_velocity"}


def test_velocity_spec_proves_universality():
    # a second task onboarded as pure data, with a different (code-free) oracle strategy
    assert "velocity_ayg" in list_specs()
    spec = get_spec("velocity_ayg")
    assert spec.gym_train_id == "Isaac-Velocity-Flat-Ayg-v0"
    assert spec.oracle.kind == OracleKind.REWARD_TERM
    assert spec.oracle.fitness_tb_tag == "Train/mean_reward"


def test_unknown_spec_raises():
    with pytest.raises(KeyError):
        get_spec("does_not_exist")


def test_eval_script_oracle_requires_regex():
    with pytest.raises(ValueError):
        OracleSpec(kind=OracleKind.EVAL_SCRIPT, script_path="/x.py")  # missing stdout_regex


def test_with_overrides_is_immutable_copy():
    spec = get_spec("recovery_ayg")
    smaller = spec.with_overrides(k_reward=4, num_envs=1024)
    assert smaller.k_reward == 4 and smaller.num_envs == 1024
    assert spec.k_reward == 16  # original unchanged
