# Copyright (c) 2026 Nora. MIT License.
#
# Adapted from cf_lab/scripts/rsl_rl/eval_recovery.py (BSD-3-Clause, The Cyber-Fusion Developers):
# same geometric success measurement, with dr_forge event injection added before gym.make so RAPP can
# sweep a physics parameter (held constant / fabricated) against the fixed policy.
"""RAPP eval shim for the recovery task -- runs INSIDE the Isaac Lab container.

Applies a dr_forge EventEdit JSON (a single physics parameter pinned constant, possibly a fabricated
term) to the play env, rolls out a fixed checkpoint, and prints the recovery success rate in the same
format as eval_recovery.py (so the same OracleSpec.stdout_regex parses it):

    SUCCESS RATE (stand) : XX.X%
"""

import argparse
import os
import sys

from isaaclab.app import AppLauncher

_CF_LAB_SCRIPTS = os.environ.get("DR_FORGE_CF_LAB_SCRIPTS", "/workspace/cf_lab/scripts/rsl_rl")
if _CF_LAB_SCRIPTS not in sys.path:
    sys.path.insert(0, _CF_LAB_SCRIPTS)

import cli_args  # isort: skip  # noqa: E402

parser = argparse.ArgumentParser(description="dr_forge RAPP eval shim (recovery).")
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--task", type=str, default="Isaac-Recovery-Flat-Ayg-Play-v0")
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--num_episodes", type=int, default=3)
parser.add_argument("--dr_forge_events", type=str, default=None, help="JSON of event edits to apply.")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnvCfg  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg  # noqa: E402

from cf_lab.wrappers import RslRlVecEnvWrapperFiltered  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

import cf_lab.tasks  # noqa: F401, E402

from event_apply import apply_event_edits_file  # noqa: E402

# success thresholds (identical to cf_lab eval_recovery.py)
HEIGHT_OK = 0.30
UPRIGHT_OK = 0.85
LINVEL_OK = 0.5
ANGVEL_OK = 1.5


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    if not args_cli.checkpoint:
        raise SystemExit("RAPP eval requires --checkpoint")
    from isaaclab.utils.assets import retrieve_file_path

    resume_path = retrieve_file_path(args_cli.checkpoint)

    # === dr_forge: pin the swept physics parameter (constant / fabricated) BEFORE gym.make ===
    if args_cli.dr_forge_events:
        apply_event_edits_file(env_cfg, args_cli.dr_forge_events)

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)
    env = RslRlVecEnvWrapperFiltered(env, clip_actions=agent_cfg.clip_actions)

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    policy_nn = runner.alg.policy if hasattr(runner.alg, "policy") else runner.alg.actor_critic

    robot = env.unwrapped.scene["robot"]
    max_steps = int(env.unwrapped.max_episode_length)
    n_envs = env.unwrapped.num_envs
    foot_ids, _ = robot.find_bodies(".*_Foot")
    print(f"[dr_forge RAPP] num_envs={n_envs}, episode={max_steps} steps, episodes={args_cli.num_episodes}")

    def measure():
        h = robot.data.root_pos_w[:, 2] - robot.data.body_pos_w[:, foot_ids, 2].mean(dim=1)
        up = -robot.data.projected_gravity_b[:, 2]
        linv = robot.data.root_lin_vel_b.norm(dim=1)
        angv = robot.data.root_ang_vel_b.norm(dim=1)
        return ((h >= HEIGHT_OK) & (up >= UPRIGHT_OK) & (linv < LINVEL_OK) & (angv < ANGVEL_OK)).float().mean().item()

    obs = env.get_observations()
    successes = []
    with torch.inference_mode():
        for _ in range(args_cli.num_episodes):
            for _ in range(max_steps - 1):
                obs, _, dones, _ = env.step(policy(obs))
                policy_nn.reset(dones)
            successes.append(measure())
            obs, _, dones, _ = env.step(policy(obs))  # trigger timeout reset
            policy_nn.reset(dones)

    rate = 100.0 * sum(successes) / len(successes)
    print(f"  SUCCESS RATE (stand) : {rate:.1f}%")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
