"""Unit tests for run-all chaining + data flow, with fake stage classes (no GPU/LLM)."""

import types

import pytest

from dr_forge.exec.launcher import default_docker_launcher
from dr_forge.pipeline import run_all
from dr_forge.spec import get_spec
from dr_forge.workspace.layout import RunLayout

pytestmark = pytest.mark.unit


def _fake_reward(best_checkpoint="/ck/model_30.pt", best_dir="/run/reward/best"):
    class _FakeReward:
        def __init__(self, *a, **k):
            pass

        def run(self):
            return types.SimpleNamespace(
                best_fitness=88.0, best_checkpoint=best_checkpoint, best_dir=best_dir,
                best_iteration=0, best_candidate_dir="/run/reward/iter0/cand0",
            )

    return _FakeReward


def _capturing_rapp(captured):
    class _FakeRapp:
        def __init__(self, spec, layout, launcher, *, checkpoint, **k):
            captured["rapp_checkpoint"] = checkpoint

        def run(self):
            captured["rapp_ran"] = True
            return ["WINDOW_A", "WINDOW_B"]

    return _FakeRapp


def _capturing_dr(captured):
    class _FakeDr:
        def __init__(self, spec, layout, client, launcher, windows, *, rewards_dir=None, **k):
            captured["dr_windows"] = windows
            captured["dr_rewards_dir"] = rewards_dir

        def run(self):
            return types.SimpleNamespace(best_fitness=91.0, best_dir="/run/dr/best", best_index=0)

    return _FakeDr


def test_run_all_chains_reward_to_rapp_to_dr(tmp_path):
    captured = {}
    layout = RunLayout.create(tmp_path, "recovery_ayg", "t")
    result = run_all(
        get_spec("recovery_ayg"), layout, client=None, launcher=default_docker_launcher(),
        reward_stage_cls=_fake_reward(), rapp_stage_cls=_capturing_rapp(captured),
        dr_stage_cls=_capturing_dr(captured),
    )
    assert result.ok
    # reward's best checkpoint flows into RAPP; windows + reward best dir flow into DR
    assert captured["rapp_checkpoint"] == "/ck/model_30.pt"
    assert captured["dr_windows"] == ["WINDOW_A", "WINDOW_B"]
    assert captured["dr_rewards_dir"] == "/run/reward/best"
    assert result.dr.best_fitness == 91.0


def test_run_all_stops_if_reward_has_no_policy(tmp_path):
    layout = RunLayout.create(tmp_path, "recovery_ayg", "t")
    result = run_all(
        get_spec("recovery_ayg"), layout, client=None, launcher=default_docker_launcher(),
        reward_stage_cls=_fake_reward(best_checkpoint=None),
        rapp_stage_cls=_capturing_rapp({}), dr_stage_cls=_capturing_dr({}),
    )
    assert not result.ok and result.stopped_at == "reward"


def test_run_all_stops_if_no_rapp_eval_script(tmp_path):
    # velocity_ayg has rapp_eval_script=None -> RAPP/DR can't run
    layout = RunLayout.create(tmp_path, "velocity_ayg", "t")
    result = run_all(
        get_spec("velocity_ayg"), layout, client=None, launcher=default_docker_launcher(),
        reward_stage_cls=_fake_reward(), rapp_stage_cls=_capturing_rapp({}), dr_stage_cls=_capturing_dr({}),
    )
    assert not result.ok and result.stopped_at == "rapp" and "rapp_eval_script" in result.reason
