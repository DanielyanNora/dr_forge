"""Unit tests for launchers (path translation + command building)."""

import pytest

from dr_forge.exec.launcher import DockerLauncher, LocalLauncher, default_docker_launcher

pytestmark = pytest.mark.unit


def test_docker_translates_known_mounts():
    lc = default_docker_launcher()
    assert lc.translate_path("/home/nora-cf/dr_forge/runs/x/cand0") == "/workspace/dr_forge/runs/x/cand0"
    assert lc.translate_path("/home/nora-cf/cf/cf_lab/scripts/rsl_rl/eval_recovery.py") == (
        "/workspace/cf_lab/scripts/rsl_rl/eval_recovery.py"
    )


def test_docker_passes_through_unknown_paths_and_flags():
    lc = default_docker_launcher()
    assert lc.translate_path("--task") == "--task"
    assert lc.translate_path("/some/other/path") == "/some/other/path"


def test_docker_build_command_structure():
    lc = default_docker_launcher()
    cmd = lc.build_command(
        ["/home/nora-cf/dr_forge/src/dr_forge/exec/train_shim.py", "--task", "T"],
        env={"CUDA_VISIBLE_DEVICES": "0"},
    )
    assert cmd[:2] == ["docker", "compose"]
    assert cmd.count("-f") == 2
    assert "exec" in cmd and "-T" in cmd
    assert "-e" in cmd and "CUDA_VISIBLE_DEVICES=0" in cmd
    assert cmd[-3:] == ["/workspace/dr_forge/src/dr_forge/exec/train_shim.py", "--task", "T"]
    # workdir + service + Isaac Sim interpreter present
    assert "-w" in cmd and "/workspace/cf_lab" in cmd
    assert "cf-lab" in cmd and "/isaac-sim/python.sh" in cmd


def test_docker_up_command():
    lc = default_docker_launcher()
    up = lc.up_command()
    assert up[:2] == ["docker", "compose"]
    assert up[-2:] == ["up", "-d"]


def test_local_launcher_passthrough():
    lc = LocalLauncher(python="/opt/py")
    assert lc.translate_path("/x") == "/x"
    assert lc.build_command(["s.py", "--a"]) == ["/opt/py", "s.py", "--a"]
    assert lc.up_command() is None
