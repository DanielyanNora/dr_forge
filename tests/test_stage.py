"""Unit tests for the reward evolutionary loop, with fakes for the container-coupled seams."""

import re
from pathlib import Path

import pytest

from dr_forge.exec.launcher import default_docker_launcher
from dr_forge.exec.scheduler import RunResult
from dr_forge.llm.client import LlmReply
from dr_forge.reward.stage import CandidateResult, RewardStage, select_best
from dr_forge.spec import get_spec
from dr_forge.workspace.layout import RunLayout

pytestmark = pytest.mark.unit

GOOD_MDP = "import torch\ndef f(env):\n    return torch.zeros(env.num_envs)\n"
GOOD_CFG = "from isaaclab.utils import configclass\n@configclass\nclass GenRewardsCfg:\n    pass\n"


def _reply(idx: int, valid: bool = True) -> LlmReply:
    if not valid:
        return LlmReply(text=f"candidate {idx} oops", python_blocks=["only one block"])
    text = f"# candidate {idx}\n```python\n{GOOD_MDP}```\n```python\n{GOOD_CFG}```"
    return LlmReply(text=text, python_blocks=[GOOD_MDP, GOOD_CFG])


class _FakeClient:
    """Returns K replies; candidate index 1 is always invalid (too few blocks). Records calls."""

    def __init__(self):
        self.calls = []

    def sample_k_sync(self, system, messages, k):
        self.calls.append({"system": system, "messages": messages, "k": k})
        return [_reply(i, valid=(i != 1)) for i in range(k)]


def _fake_train_runner(jobs, log_dir):
    # simulate training: create a checkpoint in each job's logdir
    results = []
    for i, job in enumerate(jobs):
        Path(job.logdir).mkdir(parents=True, exist_ok=True)
        (Path(job.logdir) / "model_0.pt").write_text("ckpt")
        results.append(RunResult(index=i, returncode=0, log_path=str(Path(job.logdir) / "train.log"), command=()))
    return results


def _fake_eval_runner(job, log_dir):
    # fitness encoded by candidate index in the checkpoint path: higher index -> higher fitness
    cand = int(re.search(r"cand(\d+)", job.checkpoint).group(1))
    return 0, f"  SUCCESS RATE (stand) : {10.0 + cand * 5:.1f}%\n"


def _fake_tb_reader(log_dir):
    return {
        "Episode_Reward/base_height": [(0, 0.1), (1, 0.5)],
        "Train/mean_reward": [(0, 5.0), (1, 9.0)],
    }


def _make_stage(tmp_path, k=3, n=2):
    spec = get_spec("recovery_ayg").with_overrides(k_reward=k, n_iters=n, num_envs=8, train_iters_reward=10)
    layout = RunLayout.create(tmp_path, spec.task_id, "2026-06-22_12-00-00")
    return RewardStage(
        spec, layout, _FakeClient(), default_docker_launcher(),
        train_runner=_fake_train_runner, eval_runner=_fake_eval_runner, tb_reader=_fake_tb_reader,
    ), layout


def test_select_best_by_fitness_then_index():
    cands = [CandidateResult(index=0, fitness=5.0), CandidateResult(index=1, fitness=9.0),
             CandidateResult(index=2, fitness=9.0)]
    assert select_best(cands).index == 1  # tie broken by lower index


def test_full_loop_selects_highest_fitness_candidate(tmp_path):
    stage, layout = _make_stage(tmp_path, k=3, n=2)
    result = stage.run()
    # candidate 2 has the highest fitness (10 + 2*5 = 20); candidate 1 is invalid (excluded)
    assert result.best_fitness == pytest.approx(20.0)
    assert result.history and len(result.history) == 2
    # best reward code copied out
    assert (Path(result.best_dir) / "gen_rewards_cfg.py").exists()
    assert (Path(result.best_dir) / "best.json").exists()


def test_invalid_candidate_recorded_with_error(tmp_path):
    stage, layout = _make_stage(tmp_path, k=3, n=1)
    stage.run()
    cand1 = layout.candidate_dir(0, 1) / "fitness.json"
    import json
    data = json.loads(cand1.read_text())
    assert data["fitness"] is None and data["error"] and "expected 2" in data["error"]


def test_history_threading_pins_to_three_messages(tmp_path):
    stage, layout = _make_stage(tmp_path, k=2, n=2)
    stage.run()
    calls = stage.client.calls
    assert len(calls) == 2
    assert len(calls[0]["messages"]) == 1  # initial: just the user kickoff
    # second iteration: user(initial) + assistant(best code) + user(reflection)
    roles = [m["role"] for m in calls[1]["messages"]]
    assert roles == ["user", "assistant", "user"]


def test_reward_term_oracle_reads_tb_tag_without_eval(tmp_path):
    # the velocity spec uses OracleKind.REWARD_TERM -> fitness comes from a TB scalar, no eval subprocess
    spec = get_spec("velocity_ayg")
    layout = RunLayout.create(tmp_path, spec.task_id, "2026-06-22_14-00-00")
    eval_calls = []

    def eval_runner(job, log_dir):
        eval_calls.append(1)
        return 0, ""

    stage = RewardStage(
        spec, layout, _FakeClient(), default_docker_launcher(),
        eval_runner=eval_runner, tb_reader=lambda ld: {"Train/mean_reward": [(0, 5.0), (1, 12.5)]},
    )
    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    (log_dir / "model_0.pt").write_text("ckpt")
    cr = CandidateResult(index=0)
    stage._score_candidate(cr, RunResult(index=0, returncode=0, log_path="x.log", command=()), log_dir)
    assert cr.train_ok and cr.fitness == 12.5
    assert not eval_calls  # REWARD_TERM oracle must NOT invoke the eval script
