"""Unit tests for run-directory layout and config knob resolution."""

import pytest

from dr_forge.config import RunConfig
from dr_forge.spec import get_spec
from dr_forge.workspace import RunLayout

pytestmark = pytest.mark.unit


def test_layout_creates_subdirs(tmp_path):
    layout = RunLayout.create(tmp_path, "recovery_ayg", "2026-06-19_16-00-00")
    for d in (layout.reward_dir, layout.rapp_dir, layout.dr_dir, layout.llm_dir):
        assert d.is_dir()
    cand = layout.candidate_dir(0, 3)
    assert cand.is_dir() and cand.name == "cand3"
    assert layout.candidate_run_name(0, 3) == "recovery_ayg_i0_c3"


def test_layout_root_is_absolute_even_with_relative_runs_root():
    # paths handed to the container must be absolute so the launcher's mount map can translate them
    layout = RunLayout.create("runs", "recovery_ayg", "2026-06-19_16-00-00")
    assert layout.root.is_absolute()
    assert layout.candidate_dir(0, 0).is_absolute()


def test_runconfig_overrides_spec_knobs():
    spec = get_spec("recovery_ayg")
    cfg = RunConfig(k_reward=4, n_iters=2, num_envs=1024)
    resolved = cfg.resolved_spec(spec)
    assert resolved.k_reward == 4 and resolved.n_iters == 2 and resolved.num_envs == 1024
    # untouched knobs keep spec defaults
    assert resolved.k_dr == spec.k_dr
    # original spec unchanged
    assert spec.k_reward == 16


def test_runconfig_no_overrides_returns_same_spec():
    spec = get_spec("recovery_ayg")
    assert RunConfig().resolved_spec(spec) is spec
