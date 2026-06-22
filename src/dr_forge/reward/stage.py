"""Stage 1 -- the reward evolutionary loop (DrEureka's reward generation for manager-based Isaac Lab).

Each iteration: sample K reward candidates from Claude -> materialize + syntax-gate each -> train the
valid ones (subprocess per candidate, GPU-pinned) -> score each by the reward-independent eval oracle
-> pick the best -> build a reflection from its TensorBoard trajectories -> feed it back. History is
pinned to the last round only (verified DrEureka behavior). Best-of-run reward code is copied to
reward/best/.

The two container-coupled operations -- training a batch and evaluating a checkpoint -- are behind
injectable callables (``train_runner`` / ``eval_runner``) so the loop is unit-testable with fakes.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from dr_forge.exec.launcher import DockerLauncher
from dr_forge.exec.scheduler import RunResult, run_jobs
from dr_forge.exec.trainer import EvalJob, TrainJob
from dr_forge.llm import prompt_builder as pb
from dr_forge.llm.client import ClaudeClient, LlmReply
from dr_forge.metrics.fitness import OracleParseError, parse_oracle_stdout
from dr_forge.metrics.tb_reader import read_scalars
from dr_forge.reward import inject
from dr_forge.reward.checkpoint import latest_checkpoint
from dr_forge.reward.reflection import format_component_lines, format_global_lines
from dr_forge.spec.task_spec import OracleKind, TaskSpec
from dr_forge.workspace.layout import RunLayout

NEG_INF = float("-inf")

# Real default seams ----------------------------------------------------------------------------

TrainRunner = Callable[[Sequence[TrainJob], Path], list[RunResult]]
EvalRunner = Callable[[EvalJob, Path], tuple[int, str]]
TbReader = Callable[[str], dict]


@dataclass
class CandidateResult:
    """Mutable per-candidate builder, updated as it moves through prepare -> train -> eval."""

    index: int
    reply: LlmReply | None = None
    cand_dir: str | None = None
    train_ok: bool = False
    fitness: float = NEG_INF
    log_dir: str | None = None
    checkpoint: str | None = None
    error: str | None = None

    @property
    def reply_text(self) -> str:
        return self.reply.text if self.reply else "(no output)"


@dataclass
class IterationResult:
    iteration: int
    best_index: int
    best_fitness: float
    n_trained: int
    n_valid: int


@dataclass
class RewardStageResult:
    best_fitness: float
    best_iteration: int
    best_candidate_dir: str | None
    best_dir: str | None
    best_checkpoint: str | None = None
    history: list[IterationResult] = field(default_factory=list)


def select_best(candidates: Sequence[CandidateResult]) -> CandidateResult:
    """Greedy best-of-K: highest fitness, ties broken by lowest index. Never empty-input."""
    return max(candidates, key=lambda c: (c.fitness, -c.index))


class RewardStage:
    def __init__(
        self,
        spec: TaskSpec,
        layout: RunLayout,
        client: ClaudeClient,
        launcher: DockerLauncher,
        *,
        gpus: list[int] | None = None,
        per_gpu: int = 1,
        eval_num_envs: int = 256,
        fitness_units: str = "%",
        train_runner: TrainRunner | None = None,
        eval_runner: EvalRunner | None = None,
        tb_reader: TbReader | None = None,
    ):
        self.spec = spec
        self.layout = layout
        self.client = client
        self.launcher = launcher
        self.gpus = gpus or [0]
        self.per_gpu = per_gpu
        self.eval_num_envs = eval_num_envs
        self.fitness_units = fitness_units
        self._train_runner = train_runner or self._default_train_runner
        self._eval_runner = eval_runner or self._default_eval_runner
        self._tb_reader = tb_reader or read_scalars
        # dr_forge shim host path (under the dr_forge mount root)
        self._shim_host = str(Path(__file__).resolve().parents[1] / "exec" / "train_shim.py")

    # -- default container-coupled implementations --
    def _default_train_runner(self, jobs: Sequence[TrainJob], log_dir: Path) -> list[RunResult]:
        return run_jobs(self.launcher, list(jobs), log_dir, gpus=self.gpus, per_gpu=self.per_gpu)

    def _default_eval_runner(self, job: EvalJob, log_dir: Path) -> tuple[int, str]:
        results = run_jobs(self.launcher, [job], log_dir, gpus=self.gpus, per_gpu=self.per_gpu)
        res = results[0]
        try:
            stdout = Path(res.log_path).read_text(errors="ignore")
        except OSError:
            stdout = ""
        return res.returncode, stdout

    # -- the loop --
    def run(self) -> RewardStageResult:
        spec = self.spec
        system = pb.reward_system_blocks(spec)
        messages = [{"role": "user", "content": pb.reward_initial_user()}]
        log_every = max(spec.train_iters_reward // 10, 1)

        best = RewardStageResult(best_fitness=NEG_INF, best_iteration=-1, best_candidate_dir=None, best_dir=None)

        for it in range(spec.n_iters):
            replies = self.client.sample_k_sync(system, messages, spec.k_reward)
            candidates = self._prepare_and_train(it, replies)
            best_cr = select_best(candidates)

            self._write_iteration_artifacts(it, candidates, best_cr)
            history_entry = IterationResult(
                iteration=it, best_index=best_cr.index, best_fitness=best_cr.fitness,
                n_trained=sum(c.train_ok for c in candidates),
                n_valid=sum(c.error is None or c.train_ok for c in candidates),
            )
            best.history.append(history_entry)

            if best_cr.fitness > best.best_fitness:
                best.best_fitness = best_cr.fitness
                best.best_iteration = it
                best.best_candidate_dir = best_cr.cand_dir
                best.best_checkpoint = best_cr.checkpoint
                best.best_dir = self._save_best(best_cr)

            messages = self._thread_messages(best_cr, log_every)

        self._write_summary(best)
        return best

    def _prepare_and_train(self, it: int, replies: list[LlmReply]) -> list[CandidateResult]:
        spec = self.spec
        candidates: list[CandidateResult] = []
        jobs: list[TrainJob] = []
        job_targets: list[tuple[CandidateResult, Path]] = []

        for k, reply in enumerate(replies):
            cand_dir = self.layout.candidate_dir(it, k)
            (cand_dir / "reply.txt").write_text(reply.text or (reply.error or ""))
            cr = CandidateResult(index=k, reply=reply, cand_dir=str(cand_dir))
            candidates.append(cr)
            if not reply.ok:
                cr.error = f"llm error: {reply.error}"
                continue
            prep = inject.prepare_candidate(cand_dir, reply.python_blocks)
            if not prep.ok:
                cr.error = prep.error
                continue
            log_dir = cand_dir / "logs"
            jobs.append(
                TrainJob(
                    shim_path=self._shim_host,
                    task=spec.gym_train_id,
                    run_name=self.layout.candidate_run_name(it, k),
                    num_envs=spec.num_envs,
                    max_iterations=spec.train_iters_reward,
                    seed=it * 1000 + k,
                    rewards_dir=str(cand_dir),
                    rewards_attr=spec.rewards_cfg_attr,
                    logdir=str(log_dir),
                )
            )
            job_targets.append((cr, log_dir))

        if jobs:
            train_results = self._train_runner(jobs, self.layout.reward_dir / f"iter{it}" / "train_logs")
            for (cr, log_dir), res in zip(job_targets, train_results):
                self._score_candidate(cr, res, log_dir)
        return candidates

    def _score_candidate(self, cr: CandidateResult, res: RunResult, log_dir: Path) -> None:
        if not res.ok:
            cr.error = f"train exited {res.returncode} (log: {res.log_path})"
            return
        ckpt = latest_checkpoint(log_dir)
        if ckpt is None:
            cr.error = "training produced no checkpoint"
            return
        cr.train_ok = True
        cr.log_dir = str(log_dir)
        cr.checkpoint = str(ckpt)
        oracle = self.spec.oracle

        if oracle.kind == OracleKind.REWARD_TERM:
            # code-free oracle: fitness is a TensorBoard scalar from the training run itself
            series = self._tb_reader(str(log_dir)).get(oracle.fitness_tb_tag, [])
            if series:
                cr.fitness = series[-1][1]
            else:
                cr.error = f"fitness tag {oracle.fitness_tb_tag!r} not found in training logs"
            return

        # EVAL_SCRIPT oracle: run the task's eval script and parse its stdout
        job = EvalJob(
            eval_script=oracle.script_path,
            task=self.spec.gym_play_id,
            checkpoint=str(ckpt),
            num_envs=self.eval_num_envs,
            extra_args=oracle.extra_args,
        )
        _, stdout = self._eval_runner(job, log_dir.parent / "eval_logs")
        try:
            cr.fitness = parse_oracle_stdout(stdout, oracle.stdout_regex, higher_is_better=oracle.higher_is_better).value
        except OracleParseError as exc:
            cr.error = f"oracle parse failed: {exc}"

    def _thread_messages(self, best_cr: CandidateResult, log_every: int) -> list[dict]:
        if best_cr.train_ok and best_cr.log_dir:
            scalars = self._tb_reader(best_cr.log_dir)
            reflection = pb.reward_reflection_user(
                fitness=best_cr.fitness,
                fitness_units=self.fitness_units,
                component_lines=format_component_lines(scalars),
                global_lines=format_global_lines(scalars),
                train_iters=self.spec.train_iters_reward,
                log_every=log_every,
            )
        else:
            reflection = (
                "Every candidate this round failed to train or evaluate. A representative error was:\n"
                f"{best_cr.error}\nRewrite the reward from scratch, using only the safe env API and "
                "outputting the two python code blocks."
            )
        return [
            {"role": "user", "content": pb.reward_initial_user()},
            {"role": "assistant", "content": best_cr.reply_text},
            {"role": "user", "content": reflection},
        ]

    # -- artifacts --
    def _write_iteration_artifacts(self, it: int, cands: list[CandidateResult], best_cr: CandidateResult) -> None:
        for cr in cands:
            if cr.cand_dir:
                (Path(cr.cand_dir) / "fitness.json").write_text(
                    json.dumps(
                        {"index": cr.index, "fitness": None if math.isinf(cr.fitness) else cr.fitness,
                         "train_ok": cr.train_ok, "checkpoint": cr.checkpoint, "error": cr.error},
                        indent=2,
                    )
                )
        summary = {
            "iteration": it,
            "best_index": best_cr.index,
            "best_fitness": None if math.isinf(best_cr.fitness) else best_cr.fitness,
            "candidates": [
                {"index": c.index, "fitness": None if math.isinf(c.fitness) else c.fitness, "error": c.error}
                for c in cands
            ],
        }
        (self.layout.reward_dir / f"iter{it}" / "summary.json").write_text(json.dumps(summary, indent=2))

    def _save_best(self, cr: CandidateResult) -> str | None:
        if not cr.cand_dir:
            return None
        best_dir = self.layout.reward_best_dir()
        for fname in (inject.MDP_FILENAME, inject.CFG_FILENAME):
            src = Path(cr.cand_dir) / fname
            if src.exists():
                (best_dir / fname).write_text(src.read_text())
        (best_dir / "best.json").write_text(
            json.dumps({"fitness": cr.fitness, "candidate_dir": cr.cand_dir, "checkpoint": cr.checkpoint}, indent=2)
        )
        return str(best_dir)

    def _write_summary(self, best: RewardStageResult) -> None:
        (self.layout.reward_dir / "stage_summary.json").write_text(
            json.dumps(
                {
                    "best_fitness": None if math.isinf(best.best_fitness) else best.best_fitness,
                    "best_iteration": best.best_iteration,
                    "best_dir": best.best_dir,
                    "history": [vars(h) for h in best.history],
                },
                indent=2,
            )
        )
