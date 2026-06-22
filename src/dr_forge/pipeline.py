"""run-all: chain reward generation -> RAPP -> DR generation in one run directory.

Pure orchestration glue over the three validated stages. Stage classes are injectable so the chaining
+ data flow (reward best policy -> RAPP checkpoint; RAPP windows + reward best -> DR) is unit-testable
without a GPU. Short-circuits with a clear reason if the reward stage yields no usable policy or the
task has no ``rapp_eval_script`` (RAPP/DR need one).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from dr_forge.dr.stage import DrStage
from dr_forge.exec.launcher import DockerLauncher
from dr_forge.llm.client import ClaudeClient
from dr_forge.rapp.stage import RappStage
from dr_forge.reward.stage import RewardStage
from dr_forge.spec.task_spec import TaskSpec
from dr_forge.workspace.layout import RunLayout


@dataclass
class PipelineResult:
    ok: bool
    stopped_at: str | None = None  # stage name if it short-circuited
    reason: str | None = None
    reward: Any = None
    windows: Any = None
    dr: Any = None


def run_all(
    spec: TaskSpec,
    layout: RunLayout,
    client: ClaudeClient,
    launcher: DockerLauncher,
    *,
    gpus: list[int] | None = None,
    per_gpu: int = 1,
    eval_num_envs: int = 256,
    num_episodes: int = 3,
    reward_stage_cls: type = RewardStage,
    rapp_stage_cls: type = RappStage,
    dr_stage_cls: type = DrStage,
) -> PipelineResult:
    gpus = gpus or [0]

    reward = reward_stage_cls(
        spec, layout, client, launcher, gpus=gpus, per_gpu=per_gpu, eval_num_envs=eval_num_envs
    ).run()
    if not reward.best_checkpoint:
        return PipelineResult(ok=False, stopped_at="reward", reason="no usable policy produced", reward=reward)

    if not spec.rapp_eval_script:
        return PipelineResult(
            ok=False, stopped_at="rapp",
            reason=f"spec {spec.task_id!r} has no rapp_eval_script; RAPP/DR need one", reward=reward,
        )

    windows = rapp_stage_cls(
        spec, layout, launcher, checkpoint=reward.best_checkpoint,
        gpus=gpus, per_gpu=per_gpu, num_episodes=num_episodes,
    ).run()

    dr = dr_stage_cls(
        spec, layout, client, launcher, windows, rewards_dir=reward.best_dir,
        gpus=gpus, per_gpu=per_gpu, eval_num_envs=eval_num_envs,
    ).run()

    return PipelineResult(ok=True, reward=reward, windows=windows, dr=dr)
