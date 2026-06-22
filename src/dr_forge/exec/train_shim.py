# Copyright (c) 2026 Nora. MIT License.
#
# Adapted from cf_lab/scripts/rsl_rl/train.py (BSD-3-Clause, The Isaac Lab Project Developers).
# Only the dr_forge injection block (reward-cfg swap + event edits before gym.make) is added; the
# surrounding training flow mirrors the upstream script so behavior is identical otherwise.
"""dr_forge train shim -- runs INSIDE the Isaac Lab container.

Mirrors cf_lab's rsl_rl train.py but, after Hydra yields ``env_cfg`` and BEFORE ``gym.make``:
  * if ``--dr_forge_rewards <dir>`` is given, imports ``gen_rewards_cfg`` from that dir and sets
    ``env_cfg.<rewards_attr> = GenRewardsCfg()`` (manager-based reward injection -- no monkeypatch);
  * if ``--dr_forge_events <json>`` is given, applies/fabricates event terms (DR / RAPP).

Self-contained: needs only isaaclab + the target task package (both present in the container) and
stdlib. Does NOT import dr_forge. Run via the DockerLauncher.
"""

"""Launch Isaac Sim Simulator first."""

import argparse
import importlib
import json
import os
import sys

from isaaclab.app import AppLauncher

# cf_lab's train.py imports a sibling ``cli_args`` module; make it importable here.
_CF_LAB_SCRIPTS = os.environ.get("DR_FORGE_CF_LAB_SCRIPTS", "/workspace/cf_lab/scripts/rsl_rl")
if _CF_LAB_SCRIPTS not in sys.path:
    sys.path.insert(0, _CF_LAB_SCRIPTS)

import cli_args  # isort: skip  # noqa: E402

parser = argparse.ArgumentParser(description="dr_forge train shim (RSL-RL, reward/event injection).")
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--task", type=str, default=None)
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--max_iterations", type=int, default=None)
# dr_forge-specific:
parser.add_argument("--dr_forge_rewards", type=str, default=None, help="Dir with gen_rewards_cfg.py.")
parser.add_argument("--dr_forge_rewards_attr", type=str, default="rewards", help="env_cfg attr to swap.")
parser.add_argument("--dr_forge_events", type=str, default=None, help="JSON file of event edits.")
parser.add_argument("--dr_forge_logdir", type=str, default=None, help="Explicit log dir (overrides cwd-relative).")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnvCfg  # noqa: E402
from isaaclab.managers import EventTermCfg, SceneEntityCfg  # noqa: E402
from isaaclab.utils.io import dump_yaml  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg  # noqa: E402

from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from cf_lab.wrappers import RslRlVecEnvWrapperFiltered  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

import cf_lab.tasks  # noqa: F401, E402


def _resolve(dotted: str, root):
    """Resolve a dotted attribute path from a root object (e.g. 'events.physics_material')."""
    obj = root
    for part in dotted.split("."):
        obj = getattr(obj, part)
    return obj


def _import_callable(path: str):
    """Import 'pkg.mod.func' -> the callable."""
    module_path, _, name = path.rpartition(".")
    return getattr(importlib.import_module(module_path), name)


def _coerce(value):
    """Turn a serialized param value into a runtime value, eval-ing string expressions in context."""
    if isinstance(value, str):
        # static-param expressions like 'SceneEntityCfg("robot")' or "'add'"
        return eval(value, {"SceneEntityCfg": SceneEntityCfg})  # noqa: S307 - trusted, internal
    if isinstance(value, list):
        return [_coerce(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_coerce(v) for v in value)
    return value


def _apply_event_edits(env_cfg, edits: list[dict]) -> None:
    events = env_cfg.events
    for edit in edits:
        _, _, term_name = edit["term_path"].rpartition(".")
        params = {k: _coerce(v) for k, v in edit["param_updates"].items()}
        static = {k: _coerce(v) for k, v in edit.get("static_params", {}).items()}
        interval = tuple(edit["interval_range_s"]) if edit.get("interval_range_s") else None
        if edit.get("fabricate") and not hasattr(events, term_name):
            term = EventTermCfg(
                func=_import_callable(edit["event_fn"]),
                mode=edit["mode"],
                params={**static, **params},
            )
            if interval is not None:
                term.interval_range_s = interval
            setattr(events, term_name, term)
            print(f"[dr_forge] fabricated event term {term_name!r} ({edit['event_fn']})")
        else:
            term = getattr(events, term_name)
            term.params.update(params)
            if interval is not None:
                term.interval_range_s = interval
            print(f"[dr_forge] updated event term {term_name!r} params={list(params)}")


def _apply_reward_cfg(env_cfg, rewards_dir: str, attr: str) -> None:
    if rewards_dir not in sys.path:
        sys.path.insert(0, rewards_dir)
    importlib.invalidate_caches()
    cfg_mod = importlib.import_module("gen_rewards_cfg")
    setattr(env_cfg, attr, cfg_mod.GenRewardsCfg())
    print(f"[dr_forge] injected GenRewardsCfg from {rewards_dir} into env_cfg.{attr}")


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg.max_iterations = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    )
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # === dr_forge injection (BEFORE gym.make) ===
    if args_cli.dr_forge_rewards:
        _apply_reward_cfg(env_cfg, args_cli.dr_forge_rewards, args_cli.dr_forge_rewards_attr)
    if args_cli.dr_forge_events:
        with open(args_cli.dr_forge_events) as f:
            _apply_event_edits(env_cfg, json.load(f))
    # ============================================

    if args_cli.dr_forge_logdir:
        # orchestrator-controlled, deterministic log dir (kept under dr_forge/runs)
        log_dir = args_cli.dr_forge_logdir
    else:
        from datetime import datetime  # noqa: E402

        log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        log_dir = os.path.join(log_root_path, f"{stamp}_{agent_cfg.run_name}" if agent_cfg.run_name else stamp)
    env_cfg.log_dir = log_dir

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)
    env = RslRlVecEnvWrapperFiltered(env, clip_actions=agent_cfg.clip_actions)

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    runner.add_git_repo_to_log(__file__)
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)

    print(f"[dr_forge] training -> {log_dir}")
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
