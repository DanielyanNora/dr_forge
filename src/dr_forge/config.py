"""Run-level configuration: LLM model, compute, launcher, and knob overrides.

Knob fields default to ``None`` meaning "use the TaskSpec's value"; ``resolved_knobs`` overlays any
non-None overrides onto a spec. Kept separate from ``TaskSpec`` so the same task can run at different
scales (quick smoke vs full-size) without editing the spec.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from dr_forge.spec.task_spec import TaskSpec


@dataclass(frozen=True)
class RunConfig:
    # -- LLM --
    model: str = "claude-opus-4-8"
    max_tokens: int = 8192
    temperature: float = 1.0
    max_concurrent_llm: int = 16

    # -- compute --
    gpus: tuple[int, ...] = (0,)
    per_gpu: int = 1

    # -- launcher --
    launcher: str = "docker"  # "docker" | "local"
    cf_lab_root: str = "/home/nora-cf/cf/cf_lab"
    dr_forge_root: str = "/home/nora-cf/dr_forge"
    local_python: str = "python"

    # -- output --
    runs_root: str = "runs"

    # -- knob overrides (None -> use TaskSpec default) --
    k_reward: int | None = None
    n_iters: int | None = None
    k_dr: int | None = None
    train_iters_reward: int | None = None
    train_iters_final: int | None = None
    num_envs: int | None = None
    rapp_success_threshold: float | None = None

    def resolved_spec(self, spec: TaskSpec) -> TaskSpec:
        """Return a copy of ``spec`` with this config's non-None knob overrides applied."""
        overrides = {
            field: getattr(self, field)
            for field in (
                "k_reward", "n_iters", "k_dr", "train_iters_reward",
                "train_iters_final", "num_envs", "rapp_success_threshold",
            )
            if getattr(self, field) is not None
        }
        return replace(spec, **overrides) if overrides else spec
