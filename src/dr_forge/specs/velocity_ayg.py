"""Second example TaskSpec: Ayg velocity locomotion (cf_lab manager-based).

Its purpose is to prove dr_forge is task-agnostic: onboarding a completely different task is pure
DATA, with ZERO changes to the framework core. It also exercises the second oracle strategy --
``OracleKind.REWARD_TERM`` -- where fitness is read straight from a TensorBoard scalar of the
training run (no separate eval script), which is the right fit for tasks (like velocity tracking)
that don't ship a geometric success script the way recovery does.

Note: ``rapp_eval_script`` is left None here -- RAPP/DR for velocity would need a velocity success
eval shim (analogous to rapp_eval_recovery.py). The reward stage works as-is.
"""

from __future__ import annotations

from dr_forge.spec import (
    OracleKind,
    OracleSpec,
    ParamSpec,
    RewardContext,
    TaskSpec,
    register_spec,
)

CF_LAB = "/home/nora-cf/cf/cf_lab"

_OBSERVATION_DOC = """\
Policy observes (with noise): base linear & angular velocity, projected gravity, the commanded base
velocity (vx, vy, yaw-rate) from the velocity command, relative joint positions/velocities, and last
action. Actions are joint-position targets for all 12 joints."""

_SAFE_ENV_API = """\
Inside a reward function `def f(env, ...) -> torch.Tensor` of shape (env.num_envs,), read ONLY:
  asset = env.scene["robot"]                  # isaaclab Articulation
  asset.data.root_lin_vel_b                   # (N,3) base linear velocity, base frame
  asset.data.root_ang_vel_b                   # (N,3) base angular velocity, base frame
  asset.data.projected_gravity_b              # (N,3)
  asset.data.joint_pos / joint_vel / joint_acc / applied_torque   # (N,12) each
  asset.data.body_pos_w                       # (N, n_bodies, 3)
  env.command_manager.get_command("base_velocity")  # (N,3) commanded [vx, vy, yaw_rate]
  env.scene.sensors["contact_forces"].data.net_forces_w_history   # (N, hist, n_bodies, 3)
  env.num_envs, env.device, env.step_dt
Do NOT use attributes outside this list."""

_EXISTING_HELPERS = """\
Stock mdp helpers importable via `from cf_lab.tasks.manager_based.velocity import mdp` include the
usual locomotion terms (track_lin_vel_xy_exp, track_ang_vel_z_exp, lin_vel_z_l2, ang_vel_xy_l2,
joint_torques_l2, joint_acc_l2, action_rate_l2, feet_air_time, undesired_contacts, flat_orientation_l2).
Reuse them and/or author new functions."""

_ORACLE_DOC = """\
There is no separate geometric success script; fitness is the policy's mean episodic return
(TensorBoard 'Train/mean_reward'). Design the reward so that maximizing it yields stable, accurate
velocity tracking with smooth, low-energy gaits suitable for a real robot."""

_CODE_TEMPLATE = '''\
# --- gen_rewards_mdp.py ---
import torch
from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

def track_velocity(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command("base_velocity")
    # ... return a (env.num_envs,) tensor using ONLY the safe env API ...
    raise NotImplementedError

# --- gen_rewards_cfg.py ---
from isaaclab.managers import RewardTermCfg as RewTerm, SceneEntityCfg
from isaaclab.utils import configclass
from cf_lab.tasks.manager_based.velocity import mdp
import gen_rewards_mdp as g

@configclass
class GenRewardsCfg:
    track = RewTerm(func=g.track_velocity, weight=1.0)
    # ... add tracking + smoothness/energy terms; every term needs a NON-ZERO weight ...
'''

_PHYS_PARAMS = [
    ParamSpec(
        name="friction", event_term="events.physics_material", mode="startup",
        grid=(0.0, 0.1, 0.5, 1.0, 2.0, 5.0),
        set_constant={"static_friction_range": "[{v}, {v}]", "dynamic_friction_range": "[{v}, {v}]"},
        dr_apply={"static_friction_range": "[{lo}, {hi}]", "dynamic_friction_range": "[{lo}, {hi}]"},
    ),
    ParamSpec(
        name="added_base_mass", event_term="events.add_base_mass", mode="reset",
        grid=(-3.0, -1.0, 0.0, 1.0, 3.0, 5.0),
        set_constant={"mass_distribution_params": "[{v}, {v}]"},
        dr_apply={"mass_distribution_params": "[{lo}, {hi}]"},
    ),
]

VELOCITY_AYG = TaskSpec(
    task_id="velocity_ayg",
    import_module="cf_lab.tasks",
    gym_train_id="Isaac-Velocity-Flat-Ayg-v0",
    gym_play_id="Isaac-Velocity-Flat-Ayg-Play-v0",
    train_script=f"{CF_LAB}/scripts/rsl_rl/train.py",
    isaaclab_python="python",
    description="A 12-DOF quadruped (Ayg) must track commanded base velocities (vx, vy, yaw-rate) "
                "on flat ground with a stable, efficient gait.",
    safety_instruction="The policy is for a real robot: reward accurate velocity tracking but keep "
                       "motion smooth and low-energy. Penalize action rate, joint accelerations and "
                       "torques gently, and discourage vertical bouncing and body tilt. Keep "
                       "regularizer scales small so tracking is not overwhelmed.",
    reward_context=RewardContext(
        observation_doc=_OBSERVATION_DOC,
        safe_env_api=_SAFE_ENV_API,
        existing_helpers=_EXISTING_HELPERS,
        oracle_doc=_ORACLE_DOC,
        code_template=_CODE_TEMPLATE,
    ),
    oracle=OracleSpec(kind=OracleKind.REWARD_TERM, fitness_tb_tag="Train/mean_reward", higher_is_better=True),
    params=_PHYS_PARAMS,
    rewards_cfg_attr="rewards",
    experiment_name="ayg_flat",
    rapp_eval_script=None,  # velocity RAPP/DR would need a velocity success eval shim (future)
)

register_spec(VELOCITY_AYG)
