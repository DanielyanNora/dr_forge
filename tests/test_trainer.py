"""Unit tests for job arg-building and event-edit serialization."""

import json

import pytest

from dr_forge.exec.overrides import constant_edit
from dr_forge.exec.trainer import EvalJob, TrainJob, write_event_edits
from dr_forge.spec import get_spec

pytestmark = pytest.mark.unit


def test_train_job_args_with_rewards():
    job = TrainJob(
        shim_path="/d/train_shim.py", task="Isaac-Recovery-Flat-Ayg-v0", run_name="cand_0_0",
        num_envs=1024, max_iterations=50, seed=3, rewards_dir="/d/runs/cand0",
    )
    args = job.py_args()
    assert args[0] == "/d/train_shim.py"
    assert "--headless" in args
    assert args[args.index("--num_envs") + 1] == "1024"
    assert args[args.index("--run_name") + 1] == "cand_0_0"
    assert args[args.index("--dr_forge_rewards") + 1] == "/d/runs/cand0"
    assert "--dr_forge_events" not in args  # not provided


def test_train_job_args_with_events_and_overrides():
    job = TrainJob(
        shim_path="/d/s.py", task="T", run_name="r", num_envs=8, max_iterations=1,
        events_json="/d/e.json", extra_overrides=("agent.algorithm.entropy_coef=0.01",),
    )
    args = job.py_args()
    assert args[args.index("--dr_forge_events") + 1] == "/d/e.json"
    assert "agent.algorithm.entropy_coef=0.01" in args


def test_eval_job_args():
    job = EvalJob(
        eval_script="/d/eval_recovery.py", task="Isaac-Recovery-Flat-Ayg-Play-v0",
        checkpoint="/d/model.pt", num_envs=256, extra_args=("--num_episodes", "4"),
        extra_overrides=("env.events.physics_material.params.static_friction_range=[0.5,0.5]",),
    )
    args = job.py_args()
    assert args[args.index("--checkpoint") + 1] == "/d/model.pt"
    assert "--num_episodes" in args and "4" in args
    assert "env.events.physics_material.params.static_friction_range=[0.5,0.5]" in args


def test_write_event_edits_roundtrip(tmp_path):
    spec = get_spec("recovery_ayg")
    push = next(p for p in spec.params if p.name == "push_velocity")
    grav = next(p for p in spec.params if p.name == "gravity_z_offset")
    edits = [constant_edit(push, 2.0), constant_edit(grav, -3.0)]
    path = write_event_edits(edits, tmp_path / "events.json")
    data = json.loads(open(path).read())
    assert len(data) == 2
    assert data[0]["fabricate"] is True
    assert data[0]["interval_range_s"] == [0.5, 0.5]
    assert data[0]["param_updates"]["velocity_range"] == {"x": [-2.0, 2.0], "y": [-2.0, 2.0]}
    assert data[1]["event_fn"].endswith("randomize_physics_scene_gravity")
    assert data[1]["static_params"]["operation"] == "add"
