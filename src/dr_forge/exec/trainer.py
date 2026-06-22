"""Build candidate training / oracle-eval invocations as host-relative python arg lists.

A ``TrainJob`` / ``EvalJob`` produces the python args (script + flags, in HOST paths). A ``Launcher``
then translates paths and wraps the call (docker exec). Keeping job-building separate from launching
keeps both unit-testable and lets us swap docker -> local -> remote without touching job logic.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from dr_forge.exec.overrides import EventEdit


def write_event_edits(edits: Sequence[EventEdit], path: str | Path) -> str:
    """Serialize EventEdits to a JSON file the shim reads inside the container. Returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([e.as_dict() for e in edits], indent=2))
    return str(path)


@dataclass(frozen=True)
class TrainJob:
    """One candidate training run, launched through the dr_forge train shim."""

    shim_path: str
    """Host path to dr_forge's train_shim.py."""
    task: str
    """Gym training id."""
    run_name: str
    """Deterministic rsl_rl run_name (so the TB log dir is findable)."""
    num_envs: int
    max_iterations: int
    seed: int = 0
    rewards_dir: str | None = None
    """Host path to a dir containing gen_rewards_cfg.py (Stage-1 reward injection)."""
    events_json: str | None = None
    """Host path to a JSON of EventEdits to apply (Stage-3 DR training)."""
    logdir: str | None = None
    """Host path for this run's explicit log dir (kept under dr_forge/runs); launcher translates it."""
    rewards_attr: str = "rewards"
    extra_overrides: Sequence[str] = ()
    """Extra Hydra dotted-path overrides appended verbatim."""

    def py_args(self) -> list[str]:
        args = [
            self.shim_path,
            "--task", self.task,
            "--headless",
            "--num_envs", str(self.num_envs),
            "--max_iterations", str(self.max_iterations),
            "--seed", str(self.seed),
            "--run_name", self.run_name,
            "--dr_forge_rewards_attr", self.rewards_attr,
        ]
        if self.rewards_dir:
            args += ["--dr_forge_rewards", self.rewards_dir]
        if self.events_json:
            args += ["--dr_forge_events", self.events_json]
        if self.logdir:
            args += ["--dr_forge_logdir", self.logdir]
        args += list(self.extra_overrides)
        return args


@dataclass(frozen=True)
class EvalJob:
    """An oracle eval run (Stage-1 fitness): the task's own eval script + a checkpoint."""

    eval_script: str
    """Host path to the task's eval script (e.g. eval_recovery.py)."""
    task: str
    """Gym play id."""
    checkpoint: str
    """Host path to the checkpoint to evaluate."""
    num_envs: int
    extra_args: Sequence[str] = ()
    """Oracle-specific flags (e.g. --num_episodes 4)."""
    extra_overrides: Sequence[str] = field(default_factory=tuple)
    """Hydra overrides (used by RAPP to pin existing event-term params constant)."""

    def py_args(self) -> list[str]:
        args = [
            self.eval_script,
            "--task", self.task,
            "--headless",
            "--num_envs", str(self.num_envs),
            "--checkpoint", self.checkpoint,
            *self.extra_args,
        ]
        args += list(self.extra_overrides)
        return args
