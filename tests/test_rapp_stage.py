"""Unit tests for the RAPP sweep orchestration + menu, with a fake eval runner."""

import json
import re
from pathlib import Path

import pytest

from dr_forge.exec.launcher import default_docker_launcher
from dr_forge.rapp.menu import render_menu
from dr_forge.rapp.stage import RappStage
from dr_forge.rapp.window import compute_window
from dr_forge.spec import get_spec
from dr_forge.workspace.layout import RunLayout

pytestmark = pytest.mark.unit


def _stage(tmp_path, success_fn):
    spec = get_spec("recovery_ayg")
    layout = RunLayout.create(tmp_path, spec.task_id, "2026-06-22_13-00-00")
    grids = {p.name: p.grid for p in spec.params}

    def fake_eval_runner(job, log_dir):
        # recover (param_name, grid_index) from the events-json path the stage wrote -> the actual value
        events_path = job.extra_args[-1]
        name, idx = re.search(r"/rapp/([^/]+)/val_(\d+)/events\.json$", events_path).groups()
        value = grids[name][int(idx)]
        return 0, f"  SUCCESS RATE (stand) : {success_fn(name, value):.1f}%\n"

    stage = RappStage(spec, layout, default_docker_launcher(), checkpoint="/ckpt/model_0.pt",
                      eval_runner=fake_eval_runner)
    return stage, layout, spec


def test_sweep_friction_contiguous_window(tmp_path):
    # friction feasible only in a mid band
    def success(term, v):
        return 90.0 if 0.1 <= v <= 5.0 else 10.0
    stage, layout, spec = _stage(tmp_path, success)
    friction = next(p for p in spec.params if p.name == "friction")
    win = stage.sweep_param(friction)
    assert win.any_feasible and (win.lo, win.hi) == (0.1, 5.0) and win.contiguous
    # per-param result.json written
    assert (layout.rapp_dir / "friction" / "result.json").exists()


def test_run_writes_windows_artifacts(tmp_path):
    stage, layout, spec = _stage(tmp_path, lambda term, v: 80.0)  # everything feasible
    friction = next(p for p in spec.params if p.name == "friction")
    windows = stage.run([friction])
    assert len(windows) == 1 and windows[0].any_feasible
    assert (layout.rapp_dir / "windows.json").exists()
    md = (layout.rapp_dir / "windows.md").read_text()
    assert "friction" in md and "feasible" in md


def test_fabricated_param_sweep_uses_events(tmp_path):
    # push_velocity is a fabricated term; sweep should still parse fitness and build a window
    stage, layout, spec = _stage(tmp_path, lambda term, v: 70.0 if v <= 1.0 else 20.0)
    push = next(p for p in spec.params if p.name == "push_velocity")
    win = stage.sweep_param(push)
    assert win.any_feasible and win.lo == 0.0 and win.hi == 1.0


def test_flaky_boot_crash_is_retried(tmp_path):
    # first attempt at every point "crashes" (unparseable, like an Isaac Sim boot segfault);
    # the retry succeeds -> no spurious -inf, window is fully feasible.
    spec = get_spec("recovery_ayg")
    layout = RunLayout.create(tmp_path, spec.task_id, "2026-06-22_14-00-00")
    seen: dict[str, int] = {}

    def flaky_eval_runner(job, log_dir):
        key = job.extra_args[-1]
        seen[key] = seen.get(key, 0) + 1
        if seen[key] == 1:
            return 139, "Segmentation fault (core dumped)\nThere was an error running python\n"
        return 0, "  SUCCESS RATE (stand) : 90.0%\n"

    stage = RappStage(spec, layout, default_docker_launcher(), checkpoint="/ckpt/model_0.pt",
                      eval_retries=2, eval_runner=flaky_eval_runner)
    friction = next(p for p in spec.params if p.name == "friction")
    win = stage.sweep_param(friction)
    assert win.any_feasible and win.contiguous  # no spurious gap from the first-attempt crashes
    assert all(v == 90.0 for v in win.success)


def test_render_menu_marks_noncontiguous_and_caveats():
    spec = get_spec("recovery_ayg")
    grav = next(p for p in spec.params if p.name == "gravity_z_offset")
    win = compute_window("gravity_z_offset", [-3, -1, 0, 1, 3], [90, 10, 90, 90, 90], threshold=50.0)
    menu = render_menu([win], [grav])
    assert "NON-CONTIGUOUS" in menu
    assert "same gravity for ALL envs" in menu  # param caveat surfaced
