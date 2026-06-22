"""Stage 3 -- DR generation: LLM picks randomization ranges, train K final policies, select best.

One-shot (no evolution, matching DrEureka): sample K DR configurations from Claude given the RAPP
feasible-window menu, validate/clamp each into the windows, train a final policy per config (using
the Stage-1 best reward + the DR events via the train shim), score each by the oracle on the play env,
and keep the best for deployment. Container-coupled train/eval are behind injectable seams.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from dr_forge.dr.apply import DrConfig, menu_params, validate_and_build
from dr_forge.exec.launcher import DockerLauncher
from dr_forge.exec.scheduler import RunResult, run_jobs
from dr_forge.exec.trainer import EvalJob, TrainJob, write_event_edits
from dr_forge.llm import prompt_builder as pb
from dr_forge.llm.client import ClaudeClient, LlmReply
from dr_forge.llm.extract import extract_json_block
from dr_forge.metrics.fitness import OracleParseError, parse_oracle_stdout
from dr_forge.metrics.tb_reader import read_scalars
from dr_forge.rapp.menu import render_menu
from dr_forge.rapp.window import FeasibleWindow
from dr_forge.reward.checkpoint import latest_checkpoint
from dr_forge.spec.task_spec import OracleKind, TaskSpec
from dr_forge.workspace.layout import RunLayout

NEG_INF = float("-inf")
TrainRunner = Callable[[Sequence[TrainJob], Path], list[RunResult]]
EvalRunner = Callable[[EvalJob, Path], tuple[int, str]]


@dataclass
class DrCandidate:
    index: int
    reply: LlmReply | None = None
    cand_dir: str | None = None
    dr_config: DrConfig | None = None
    train_ok: bool = False
    fitness: float = NEG_INF
    checkpoint: str | None = None
    error: str | None = None


@dataclass
class DrStageResult:
    best_fitness: float
    best_index: int
    best_dir: str | None
    candidates: list[DrCandidate] = field(default_factory=list)


class DrStage:
    def __init__(
        self,
        spec: TaskSpec,
        layout: RunLayout,
        client: ClaudeClient,
        launcher: DockerLauncher,
        windows: Sequence[FeasibleWindow],
        *,
        rewards_dir: str | None = None,
        gpus: list[int] | None = None,
        per_gpu: int = 1,
        eval_num_envs: int = 256,
        train_runner: TrainRunner | None = None,
        eval_runner: EvalRunner | None = None,
        tb_reader: Callable[[str], dict] | None = None,
    ):
        self.spec = spec
        self.layout = layout
        self.client = client
        self.launcher = launcher
        self.windows = list(windows)
        self.rewards_dir = rewards_dir
        self.gpus = gpus or [0]
        self.per_gpu = per_gpu
        self.eval_num_envs = eval_num_envs
        self._train_runner = train_runner or self._default_train_runner
        self._eval_runner = eval_runner or self._default_eval_runner
        self._tb_reader = tb_reader or read_scalars
        self._shim_host = str(Path(__file__).resolve().parents[1] / "exec" / "train_shim.py")

    def _default_train_runner(self, jobs: Sequence[TrainJob], log_dir: Path) -> list[RunResult]:
        return run_jobs(self.launcher, list(jobs), log_dir, gpus=self.gpus, per_gpu=self.per_gpu)

    def _default_eval_runner(self, job: EvalJob, log_dir: Path) -> tuple[int, str]:
        res = run_jobs(self.launcher, [job], log_dir, gpus=self.gpus, per_gpu=self.per_gpu)[0]
        try:
            return res.returncode, Path(res.log_path).read_text(errors="ignore")
        except OSError:
            return res.returncode, ""

    def run(self) -> DrStageResult:
        spec = self.spec
        wins = {w.param: w for w in self.windows}
        params = menu_params(spec.params)
        menu = render_menu(self.windows, spec.params)
        system = pb.dr_system_blocks()
        messages = [{"role": "user", "content": pb.dr_user(spec, menu)}]

        replies = self.client.sample_k_sync(system, messages, spec.k_dr)
        candidates = self._prepare_and_train(replies, wins, params)

        best = max(candidates, key=lambda c: (c.fitness, -c.index)) if candidates else None
        result = DrStageResult(
            best_fitness=best.fitness if best else NEG_INF,
            best_index=best.index if best else -1,
            best_dir=self._save_best(best) if best and best.train_ok else None,
            candidates=candidates,
        )
        self._write_summary(result)
        return result

    def _prepare_and_train(self, replies, wins, params) -> list[DrCandidate]:
        candidates: list[DrCandidate] = []
        jobs: list[TrainJob] = []
        targets: list[tuple[DrCandidate, Path]] = []

        for k, reply in enumerate(replies):
            cand_dir = self.layout.dr_dir / f"cand{k}"
            cand_dir.mkdir(parents=True, exist_ok=True)
            (cand_dir / "reply.txt").write_text(reply.text or (reply.error or ""))
            cr = DrCandidate(index=k, reply=reply, cand_dir=str(cand_dir))
            candidates.append(cr)
            if not reply.ok:
                cr.error = f"llm error: {reply.error}"
                continue
            try:
                parsed = extract_json_block(reply.text)
            except ValueError as exc:
                cr.error = f"no JSON in reply: {exc}"
                continue
            cfg = validate_and_build(parsed, wins, params)
            cr.dr_config = cfg
            (cand_dir / "dr_config.json").write_text(json.dumps(cfg.as_dict(), indent=2))

            events_json = None
            if cfg.edits:
                events_json = write_event_edits(cfg.edits, cand_dir / "events.json")
            log_dir = cand_dir / "logs"
            jobs.append(
                TrainJob(
                    shim_path=self._shim_host,
                    task=self.spec.gym_train_id,
                    run_name=f"{self.spec.task_id}_dr_c{k}",
                    num_envs=self.spec.num_envs,
                    max_iterations=self.spec.train_iters_final,
                    seed=k,
                    rewards_dir=self.rewards_dir,
                    rewards_attr=self.spec.rewards_cfg_attr,
                    events_json=events_json,
                    logdir=str(log_dir),
                )
            )
            targets.append((cr, log_dir))

        if jobs:
            results = self._train_runner(jobs, self.layout.dr_dir / "train_logs")
            for (cr, log_dir), res in zip(targets, results):
                self._score(cr, res, log_dir)
        return candidates

    def _score(self, cr: DrCandidate, res: RunResult, log_dir: Path) -> None:
        if not res.ok:
            cr.error = f"train exited {res.returncode} (log: {res.log_path})"
            return
        ckpt = latest_checkpoint(log_dir)
        if ckpt is None:
            cr.error = "training produced no checkpoint"
            return
        cr.train_ok = True
        cr.checkpoint = str(ckpt)
        oracle = self.spec.oracle
        if oracle.kind == OracleKind.REWARD_TERM:
            series = self._tb_reader(str(log_dir)).get(oracle.fitness_tb_tag, [])
            if series:
                cr.fitness = series[-1][1]
            else:
                cr.error = f"fitness tag {oracle.fitness_tb_tag!r} not found"
            return
        job = EvalJob(
            eval_script=oracle.script_path, task=self.spec.gym_play_id, checkpoint=str(ckpt),
            num_envs=self.eval_num_envs, extra_args=oracle.extra_args,
        )
        _, stdout = self._eval_runner(job, log_dir.parent / "eval_logs")
        try:
            cr.fitness = parse_oracle_stdout(stdout, oracle.stdout_regex,
                                             higher_is_better=oracle.higher_is_better).value
        except OracleParseError as exc:
            cr.error = f"oracle parse failed: {exc}"

    def _save_best(self, cr: DrCandidate) -> str | None:
        if not cr.cand_dir:
            return None
        best_dir = self.layout.dr_dir / "best"
        best_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("events.json", "dr_config.json"):
            src = Path(cr.cand_dir) / fname
            if src.exists():
                (best_dir / fname).write_text(src.read_text())
        (best_dir / "best.json").write_text(
            json.dumps({"fitness": cr.fitness, "candidate_dir": cr.cand_dir, "checkpoint": cr.checkpoint}, indent=2)
        )
        return str(best_dir)

    def _write_summary(self, result: DrStageResult) -> None:
        (self.layout.dr_dir / "stage_summary.json").write_text(
            json.dumps({
                "best_fitness": None if result.best_fitness == NEG_INF else result.best_fitness,
                "best_index": result.best_index,
                "best_dir": result.best_dir,
                "candidates": [
                    {"index": c.index, "fitness": None if c.fitness == NEG_INF else c.fitness,
                     "error": c.error, "n_randomized": len(c.dr_config.edits) if c.dr_config else 0}
                    for c in result.candidates
                ],
            }, indent=2)
        )
