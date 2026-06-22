"""dr_forge command-line entry point.

    dr_forge reward  --spec recovery_ayg [--k 16 --iters 5 --num-envs 4096 --gpus 0]
    dr_forge rapp    ...   (M4)
    dr_forge dr      ...   (M5)
    dr_forge run-all ...   (M6)

Reward generation makes real Claude API calls (needs ANTHROPIC_API_KEY) and launches training in the
cf_lab container. Use small --k/--iters/--num-envs/--train-iters for a cheap end-to-end check.
"""

from __future__ import annotations

import argparse
from datetime import datetime

from dr_forge.config import RunConfig
from dr_forge.exec.launcher import default_docker_launcher
from dr_forge.llm.client import ClaudeClient
from dr_forge.spec import get_spec, list_specs
from dr_forge.workspace.layout import RunLayout


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--spec", required=True, help=f"Task spec id. Known: {', '.join(list_specs()) or '(none)'}")
    p.add_argument("--gpus", default="0", help="Comma-separated GPU ids (default: 0).")
    p.add_argument("--per-gpu", type=int, default=1, help="Concurrent jobs per GPU (default 1 = sequential).")
    p.add_argument("--num-envs", type=int, default=None, help="Override num_envs.")
    p.add_argument("--runs-root", default="runs", help="Where run dirs are written.")
    p.add_argument("--model", default="claude-opus-4-8", help="Claude model id.")
    p.add_argument("--cf-lab-root", default="/home/nora-cf/cf/cf_lab")
    p.add_argument("--dr-forge-root", default="/home/nora-cf/dr_forge")


def _build_context(args):
    cfg = RunConfig(
        model=args.model,
        gpus=tuple(int(g) for g in args.gpus.split(",")),
        per_gpu=args.per_gpu,
        num_envs=args.num_envs,
        k_reward=getattr(args, "k", None),
        n_iters=getattr(args, "iters", None),
        train_iters_reward=getattr(args, "train_iters", None),
        runs_root=args.runs_root,
        cf_lab_root=args.cf_lab_root,
        dr_forge_root=args.dr_forge_root,
    )
    spec = cfg.resolved_spec(get_spec(args.spec))
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    layout = RunLayout.create(cfg.runs_root, spec.task_id, timestamp)
    launcher = default_docker_launcher(cfg.cf_lab_root, cfg.dr_forge_root)
    return cfg, spec, layout, launcher


def cmd_reward(args) -> int:
    from dr_forge.reward.stage import RewardStage  # local import: pulls launcher/scheduler chain

    cfg, spec, layout, launcher = _build_context(args)
    client = ClaudeClient(model=cfg.model, max_concurrent=cfg.max_concurrent_llm)
    stage = RewardStage(
        spec, layout, client, launcher,
        gpus=list(cfg.gpus), per_gpu=cfg.per_gpu, eval_num_envs=args.eval_num_envs,
    )
    print(f"[dr_forge] reward stage: spec={spec.task_id} K={spec.k_reward} N={spec.n_iters} "
          f"num_envs={spec.num_envs} train_iters={spec.train_iters_reward} -> {layout.root}")
    result = stage.run()
    print(f"[dr_forge] DONE. best_fitness={result.best_fitness} at iter {result.best_iteration}; "
          f"best reward in {result.best_dir}")
    return 0


def cmd_rapp(args) -> int:
    from dr_forge.rapp.stage import RappStage

    cfg, spec, layout, launcher = _build_context(args)
    if args.rapp_num_envs:
        spec = spec.with_overrides(rapp_play_num_envs=args.rapp_num_envs)
    params = None
    if args.params:
        wanted = {n.strip() for n in args.params.split(",")}
        params = [p for p in spec.params if p.name in wanted]
        if not params:
            print(f"[dr_forge] no params matched {sorted(wanted)}; known: {[p.name for p in spec.params]}")
            return 1
    stage = RappStage(
        spec, layout, launcher, checkpoint=args.checkpoint,
        gpus=list(cfg.gpus), per_gpu=cfg.per_gpu, num_episodes=args.num_episodes,
    )
    sweep = list(params) if params is not None else list(spec.params)
    print(f"[dr_forge] RAPP: spec={spec.task_id} params={[p.name for p in sweep]} "
          f"checkpoint={args.checkpoint} -> {layout.rapp_dir}")
    windows = stage.run(params)
    print("[dr_forge] feasible windows:")
    for w in windows:
        rng = f"[{w.lo}, {w.hi}]" if w.any_feasible else "(none feasible)"
        print(f"  {w.param}: {rng}{'' if w.contiguous else '  NON-CONTIGUOUS'}")
    print(f"[dr_forge] menu written: {layout.rapp_dir / 'windows.md'}")
    return 0


def cmd_dr(args) -> int:
    import json

    from dr_forge.dr.stage import DrStage
    from dr_forge.rapp.window import FeasibleWindow

    cfg, spec, layout, launcher = _build_context(args)
    if args.k_dr:
        spec = spec.with_overrides(k_dr=args.k_dr)
    if args.train_iters:
        spec = spec.with_overrides(train_iters_final=args.train_iters)
    data = json.loads(open(args.windows).read())
    windows = [FeasibleWindow.from_dict(w) for w in data["windows"]]
    client = ClaudeClient(model=cfg.model, max_concurrent=cfg.max_concurrent_llm)
    stage = DrStage(
        spec, layout, client, launcher, windows, rewards_dir=args.rewards,
        gpus=list(cfg.gpus), per_gpu=cfg.per_gpu, eval_num_envs=args.eval_num_envs,
    )
    print(f"[dr_forge] DR generation: spec={spec.task_id} K={spec.k_dr} "
          f"train_iters={spec.train_iters_final} windows={args.windows} -> {layout.dr_dir}")
    result = stage.run()
    print(f"[dr_forge] DONE. best_fitness={result.best_fitness} (cand {result.best_index}); "
          f"DR config in {result.best_dir}")
    return 0


def cmd_run_all(args) -> int:
    from dr_forge.pipeline import run_all

    cfg, spec, layout, launcher = _build_context(args)
    if args.k_dr:
        spec = spec.with_overrides(k_dr=args.k_dr)
    if args.dr_train_iters:
        spec = spec.with_overrides(train_iters_final=args.dr_train_iters)
    client = ClaudeClient(model=cfg.model, max_concurrent=cfg.max_concurrent_llm)
    print(f"[dr_forge] run-all: spec={spec.task_id} -> {layout.root}")
    result = run_all(
        spec, layout, client, launcher,
        gpus=list(cfg.gpus), per_gpu=cfg.per_gpu,
        eval_num_envs=args.eval_num_envs, num_episodes=args.num_episodes,
    )
    if not result.ok:
        print(f"[dr_forge] stopped at '{result.stopped_at}': {result.reason}")
        if result.reward is not None:
            print(f"[dr_forge]   reward best_fitness={result.reward.best_fitness}, dir={result.reward.best_dir}")
        return 1
    print(f"[dr_forge] DONE. reward best={result.reward.best_fitness} | "
          f"DR best={result.dr.best_fitness} -> {result.dr.best_dir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dr_forge", description="LLM-guided sim-to-real RL automation.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_reward = sub.add_parser("reward", help="Stage 1: evolve a reward function.")
    _add_common(p_reward)
    p_reward.add_argument("--k", type=int, default=None, help="Candidates per iteration.")
    p_reward.add_argument("--iters", type=int, default=None, help="Evolution iterations.")
    p_reward.add_argument("--train-iters", type=int, default=None, help="PPO iters per candidate.")
    p_reward.add_argument("--eval-num-envs", type=int, default=256, help="Envs for the oracle eval.")
    p_reward.set_defaults(func=cmd_reward)

    p_rapp = sub.add_parser("rapp", help="Stage 2: sweep physics params -> feasible windows (no LLM).")
    _add_common(p_rapp)
    p_rapp.add_argument("--checkpoint", required=True, help="Host path to the fixed policy checkpoint.")
    p_rapp.add_argument("--params", default=None, help="Comma-separated subset of param names to sweep.")
    p_rapp.add_argument("--num-episodes", type=int, default=3, help="Eval episodes per grid value.")
    p_rapp.add_argument("--rapp-num-envs", type=int, default=None, help="Override rapp_play_num_envs.")
    p_rapp.set_defaults(func=cmd_rapp)

    p_dr = sub.add_parser("dr", help="Stage 3: LLM picks DR ranges (bounded by RAPP) -> train finals.")
    _add_common(p_dr)
    p_dr.add_argument("--windows", required=True, help="Path to a RAPP windows.json.")
    p_dr.add_argument("--rewards", default=None, help="Stage-1 best reward dir (else task default rewards).")
    p_dr.add_argument("--k-dr", type=int, default=None, help="Number of DR configs to sample/train.")
    p_dr.add_argument("--train-iters", type=int, default=None, help="PPO iters per final policy.")
    p_dr.add_argument("--eval-num-envs", type=int, default=256, help="Envs for the oracle eval.")
    p_dr.set_defaults(func=cmd_dr)

    p_runall = sub.add_parser("run-all", help="Chain Stage 1->2->3 (reward -> RAPP -> DR) in one run.")
    _add_common(p_runall)
    p_runall.add_argument("--k", type=int, default=None, help="Reward candidates per iteration.")
    p_runall.add_argument("--iters", type=int, default=None, help="Reward evolution iterations.")
    p_runall.add_argument("--train-iters", type=int, default=None, help="PPO iters per reward candidate.")
    p_runall.add_argument("--k-dr", type=int, default=None, help="DR configs to sample/train.")
    p_runall.add_argument("--dr-train-iters", type=int, default=None, help="PPO iters per final DR policy.")
    p_runall.add_argument("--num-episodes", type=int, default=3, help="RAPP eval episodes per grid value.")
    p_runall.add_argument("--eval-num-envs", type=int, default=256, help="Envs for oracle evals.")
    p_runall.set_defaults(func=cmd_run_all)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
