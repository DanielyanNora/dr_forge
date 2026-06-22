"""Stage 2 -- RAPP: sweep each physics parameter against the FIXED policy, compute feasible windows.

For each ParamSpec, for each grid value: pin the parameter constant (or fabricate the event term),
roll out the trained checkpoint via the task's RAPP eval shim, parse the oracle success, and mark the
value feasible if it clears the threshold. Per-parameter window = [min feasible, max feasible] (no
expansion), with a non-contiguity flag. Writes windows.json + windows.md (the DR-stage menu).

No LLM is involved -- this stage is fully validatable offline against an existing checkpoint. The
container-coupled eval is behind an injectable ``eval_runner`` seam for unit testing.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path

from dr_forge.exec.launcher import DockerLauncher
from dr_forge.exec.overrides import constant_edit
from dr_forge.exec.scheduler import run_jobs
from dr_forge.exec.trainer import EvalJob, write_event_edits
from dr_forge.metrics.fitness import OracleParseError, parse_oracle_stdout
from dr_forge.rapp.menu import render_menu
from dr_forge.rapp.window import FeasibleWindow, compute_window
from dr_forge.spec.task_spec import ParamSpec, TaskSpec
from dr_forge.workspace.layout import RunLayout

NEG_INF = float("-inf")
EvalRunner = Callable[[EvalJob, Path], tuple[int, str]]


class RappStage:
    def __init__(
        self,
        spec: TaskSpec,
        layout: RunLayout,
        launcher: DockerLauncher,
        checkpoint: str,
        *,
        gpus: list[int] | None = None,
        per_gpu: int = 1,
        num_episodes: int = 3,
        eval_retries: int = 2,
        eval_runner: EvalRunner | None = None,
    ):
        if not spec.rapp_eval_script:
            raise ValueError(f"spec {spec.task_id!r} has no rapp_eval_script; RAPP cannot run.")
        self.spec = spec
        self.layout = layout
        self.launcher = launcher
        self.checkpoint = checkpoint
        self.gpus = gpus or [0]
        self.per_gpu = per_gpu
        self.num_episodes = num_episodes
        self.eval_retries = eval_retries
        self._eval_runner = eval_runner or self._default_eval_runner

    def _default_eval_runner(self, job: EvalJob, log_dir: Path) -> tuple[int, str]:
        res = run_jobs(self.launcher, [job], log_dir, gpus=self.gpus, per_gpu=self.per_gpu)[0]
        try:
            return res.returncode, Path(res.log_path).read_text(errors="ignore")
        except OSError:
            return res.returncode, ""

    def _eval_point(self, param: ParamSpec, idx: int, value: float) -> float:
        point_dir = self.layout.rapp_dir / param.name / f"val_{idx}"
        point_dir.mkdir(parents=True, exist_ok=True)
        events_json = write_event_edits([constant_edit(param, value)], point_dir / "events.json")
        job = EvalJob(
            eval_script=self.spec.rapp_eval_script,
            task=self.spec.gym_play_id,
            checkpoint=self.checkpoint,
            num_envs=self.spec.rapp_play_num_envs,
            extra_args=("--num_episodes", str(self.num_episodes), "--dr_forge_events", events_json),
        )
        # Isaac Sim boots are flaky (intermittent telemetry-plugin segfault / double-free), so a crash
        # or unparseable output is retried -- a genuinely infeasible value still parses (just low).
        for attempt in range(self.eval_retries + 1):
            _, stdout = self._eval_runner(job, point_dir)
            try:
                return parse_oracle_stdout(stdout, self.spec.oracle.stdout_regex,
                                           higher_is_better=self.spec.oracle.higher_is_better).value
            except OracleParseError:
                if attempt < self.eval_retries:
                    print(f"[dr_forge] {param.name}={value}: eval crashed/unparseable, retry {attempt + 1}")
        return NEG_INF

    def sweep_param(self, param: ParamSpec) -> FeasibleWindow:
        success = [self._eval_point(param, i, v) for i, v in enumerate(param.grid)]
        window = compute_window(
            param.name, param.grid, success, self.spec.rapp_success_threshold,
            higher_is_better=self.spec.oracle.higher_is_better, notes=param.notes,
        )
        (self.layout.rapp_dir / param.name / "result.json").write_text(json.dumps(window.as_dict(), indent=2))
        return window

    def run(self, params: Sequence[ParamSpec] | None = None) -> list[FeasibleWindow]:
        params = list(params) if params is not None else list(self.spec.params)
        windows = [self.sweep_param(p) for p in params]
        self._write_windows(windows, params)
        return windows

    def _write_windows(self, windows: list[FeasibleWindow], params: Sequence[ParamSpec]) -> None:
        (self.layout.rapp_dir / "windows.json").write_text(
            json.dumps({"checkpoint": self.checkpoint, "windows": [w.as_dict() for w in windows]}, indent=2)
        )
        menu = render_menu(windows, params)
        (self.layout.rapp_dir / "windows.md").write_text(
            f"# RAPP feasible windows\n\nCheckpoint: `{self.checkpoint}`\n"
            f"Success threshold: {self.spec.rapp_success_threshold} (oracle units)\n\n{menu}\n"
        )
