"""Unit tests for the DR stage loop, with fakes for the container-coupled seams."""

import json
import re
from pathlib import Path

import pytest

from dr_forge.dr.stage import DrStage
from dr_forge.exec.launcher import default_docker_launcher
from dr_forge.exec.scheduler import RunResult
from dr_forge.llm.client import LlmReply
from dr_forge.rapp.window import compute_window
from dr_forge.spec import get_spec
from dr_forge.workspace.layout import RunLayout

pytestmark = pytest.mark.unit


def _windows():
    return [
        compute_window("friction", [0.0, 0.5, 1.0, 5.0], [10, 90, 90, 90], threshold=50.0),
        compute_window("added_base_mass", [-3, 0, 3], [90, 90, 90], threshold=50.0),
    ]


class _FakeClient:
    """Each candidate proposes a different friction range; candidate 1 returns no JSON (invalid)."""

    def __init__(self):
        self.calls = []

    def sample_k_sync(self, system, messages, k):
        self.calls.append({"system": system, "messages": messages, "k": k})
        out = []
        for i in range(k):
            if i == 1:
                out.append(LlmReply(text="I won't randomize anything, sorry."))  # no JSON
            else:
                hi = 1.0 + i  # cand0 -> [0.5,1.0], cand2 -> [0.5,3.0]
                out.append(LlmReply(text=f'```json\n{{"randomize": [{{"param": "friction", "lo": 0.5, "hi": {hi}}}]}}\n```'))
        return out


def _fake_train_runner(jobs, log_dir):
    results = []
    for i, job in enumerate(jobs):
        Path(job.logdir).mkdir(parents=True, exist_ok=True)
        (Path(job.logdir) / "model_0.pt").write_text("ckpt")
        results.append(RunResult(index=i, returncode=0, log_path=str(Path(job.logdir) / "t.log"), command=()))
    return results


def _fake_eval_runner(job, log_dir):
    # fitness encoded by the candidate index in the checkpoint path
    cand = int(re.search(r"cand(\d+)", job.checkpoint).group(1))
    return 0, f"  SUCCESS RATE (stand) : {50.0 + cand * 10:.1f}%\n"


def _stage(tmp_path):
    spec = get_spec("recovery_ayg").with_overrides(k_dr=3, num_envs=8, train_iters_final=10)
    layout = RunLayout.create(tmp_path, spec.task_id, "2026-06-22_18-00-00")
    stage = DrStage(spec, layout, _FakeClient(), default_docker_launcher(), _windows(),
                    train_runner=_fake_train_runner, eval_runner=_fake_eval_runner)
    return stage, layout


def test_dr_stage_selects_best_and_writes_config(tmp_path):
    stage, layout = _stage(tmp_path)
    result = stage.run()
    # candidate 2 has highest fitness (50 + 2*10 = 70); candidate 1 was invalid (no JSON)
    assert result.best_fitness == pytest.approx(70.0) and result.best_index == 2
    assert (Path(result.best_dir) / "events.json").exists()
    assert (Path(result.best_dir) / "dr_config.json").exists()
    # invalid candidate recorded
    summary = json.loads((layout.dr_dir / "stage_summary.json").read_text())
    cand1 = next(c for c in summary["candidates"] if c["index"] == 1)
    assert cand1["error"] and "JSON" in cand1["error"]


def test_dr_events_json_contains_clamped_friction(tmp_path):
    stage, layout = _stage(tmp_path)
    stage.run()
    events = json.loads((layout.dr_dir / "cand0" / "events.json").read_text())
    assert events[0]["term_path"] == "events.physics_material"
    assert events[0]["param_updates"]["static_friction_range"] == [0.5, 1.0]
