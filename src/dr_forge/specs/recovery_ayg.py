"""Example TaskSpec: Ayg quadruped fall-recovery (cf_lab, manager-based, rsl_rl).

This is the first target task and the reference for how to onboard any policy. Nothing here is
framework code -- it is pure data describing the task. The values below are verified against
``cf_lab/.../recovery/recovery_env_cfg.py``, ``mdp/rewards.py`` and ``scripts/rsl_rl/eval_recovery.py``.

Paths assume cf_lab lives at /home/nora-cf/cf/cf_lab. ``isaaclab_python`` is the interpreter that
owns isaaclab/rsl_rl; on this setup training runs inside the Isaac Lab docker container, so the
runner (M1) wraps it accordingly -- left as a plain "python" placeholder here and overridable via
the run config.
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
Policy observes (history of 5, with noise): base angular velocity (base_ang_vel), projected gravity
in the base frame (projected_gravity; its z is -1 when upright, +1 when belly-up), relative joint
positions (joint_pos_rel), relative joint velocities (joint_vel_rel), and last action. The critic
additionally sees privileged episode_progress (t/T in [0,1]). Actions are RELATIVE joint-position
targets for all 12 joints (scale 0.25)."""

_SAFE_ENV_API = """\
Inside a reward function `def f(env, ...) -> torch.Tensor` of shape (env.num_envs,), you may ONLY
read these (all verified to exist):
  asset = env.scene["robot"]            # an isaaclab Articulation
  asset.data.projected_gravity_b        # (N,3); [:,2] is -1 upright, +1 belly-up
  asset.data.root_pos_w                 # (N,3) base world position; [:,2] is world height
  asset.data.body_pos_w                 # (N, n_bodies, 3) per-body world position
  asset.data.root_lin_vel_b             # (N,3) base linear velocity, base frame
  asset.data.root_ang_vel_b             # (N,3) base angular velocity, base frame
  asset.data.joint_pos                  # (N, 12) joint positions
  asset.data.joint_vel                  # (N, 12) joint velocities
  asset.data.joint_acc                  # (N, 12) joint accelerations
  asset.data.applied_torque             # (N, 12) applied joint torques
  asset.find_joints(regex) -> (ids,_) ; asset.find_bodies(regex) -> (ids,_) ; asset.num_joints
  env.scene.sensors["contact_forces"].data.net_forces_w_history  # (N, hist, n_bodies, 3)
  env.num_envs, env.device, env.step_dt
Feet bodies match the regex ".*_Foot". A real "stand" has base ~0.36 m above the feet.
Do NOT invent attributes outside this list; introducing unknown attributes will crash training."""

_EXISTING_HELPERS = """\
Reusable terms importable as `from cf_lab.tasks.manager_based.recovery import mdp` and `mdp.<name>`:
  mdp.upright_reward(env, asset_cfg=...)             -> [0,1] orientation-only (gamed by lying prone)
  mdp.base_height_reward(env, asset_cfg=...)         -> [0,1] terrain-relative height factor (key driver)
  mdp.foot_contact_reward(env, sensor_cfg, threshold, asset_cfg) -> fraction of feet in contact, gated
  mdp.JointPoseReward (class, params: std)           -> exp pose match, gated by (upright x height)
  mdp.StandingBonus  (class, params: std)            -> upright x height x sharp-pose-match (heavy weight)
  mdp.ang_vel_threshold_penalty(env, threshold)      -> deadband penalty on base ang vel excess
  mdp.joint_vel_threshold_penalty(env, threshold)    -> deadband penalty on joint vel excess
  mdp.joint_torques_l2, mdp.joint_acc_l2, mdp.action_rate_l2, mdp.body_lin_acc_l2, mdp.feet_slide (stock)
You MAY reuse these and/or author new functions in the generated helpers module."""

_ORACLE_DOC = """\
Success is geometric and reward-independent (measured at the end of each episode): a robot counts as
recovered iff base height >= 0.30 m above its feet AND uprightness (-projected_gravity_b.z) >= 0.85
AND it is settled (|base lin vel| < 0.5 m/s and |base ang vel| < 1.5 rad/s). The reported fitness is
the percentage of robots that recover."""

_CODE_TEMPLATE = '''\
# Generated reward for the Ayg recovery task. Fill in BOTH files.
# --- gen_rewards_mdp.py : your custom reward helper functions ---
import torch
from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

def rise_progress(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    # ... return a (env.num_envs,) tensor using ONLY the safe env API ...
    raise NotImplementedError

# --- gen_rewards_cfg.py : the RewardsCfg the trainer will use ---
from isaaclab.managers import RewardTermCfg as RewTerm, SceneEntityCfg
from isaaclab.utils import configclass
from cf_lab.tasks.manager_based.recovery import mdp        # existing helpers (allowed)
import gen_rewards_mdp as g                                # your helpers (same dir, on sys.path)

@configclass
class GenRewardsCfg:
    # task terms (author freely; reuse mdp.* or your g.* functions)
    base_height = RewTerm(func=mdp.base_height_reward, weight=2.0)
    rise = RewTerm(func=g.rise_progress, weight=1.0)
    # ... add/replace terms; scale regularizers small ...
    # NOTE: every term needs a NON-ZERO weight -- Isaac Lab's RewardManager skips weight==0 terms
    # entirely (they are not even logged). Fitness comes from the geometric eval oracle, not the reward.
'''

RECOVERY_AYG = TaskSpec(
    task_id="recovery_ayg",
    import_module="cf_lab.tasks",
    gym_train_id="Isaac-Recovery-Flat-Ayg-v0",
    gym_play_id="Isaac-Recovery-Flat-Ayg-Play-v0",
    train_script=f"{CF_LAB}/scripts/rsl_rl/train.py",
    isaaclab_python="python",  # resolved inside the Isaac Lab container/env; override in RunConfig
    description=(
        "A 12-DOF quadruped (Ayg) must rise from an arbitrary fallen pose -- including fully "
        "inverted (belly-up) -- to a stable, upright stand on its four feet, on flat ground."
    ),
    safety_instruction=(
        "The policy is destined for a real robot. Reward stable, smooth standing, not orientation "
        "alone (lying belly-down also points body-z up and must NOT be rewarded as success). Drive "
        "primarily on base HEIGHT above the feet and gate pose/contact terms on (upright x height). "
        "Penalize joint torques, accelerations and action-rate gently so the real motors are not "
        "burned out, but use deadband (thresholded) velocity penalties so the large fast motions "
        "needed to flip over are not punished. Keep regularizer scales small."
    ),
    reward_context=RewardContext(
        observation_doc=_OBSERVATION_DOC,
        safe_env_api=_SAFE_ENV_API,
        existing_helpers=_EXISTING_HELPERS,
        oracle_doc=_ORACLE_DOC,
        code_template=_CODE_TEMPLATE,
    ),
    oracle=OracleSpec(
        kind=OracleKind.EVAL_SCRIPT,
        script_path=f"{CF_LAB}/scripts/rsl_rl/eval_recovery.py",
        stdout_regex=r"SUCCESS RATE \(stand\)\s*:\s*([\d.]+)%",
        extra_args=("--num_episodes", "4"),
        higher_is_better=True,
    ),
    params=[
        # -- real terms already in the recovery EventCfg --
        ParamSpec(
            name="friction",
            event_term="events.physics_material",
            grid=(0.0, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0),
            set_constant={
                "static_friction_range": "[{v}, {v}]",
                "dynamic_friction_range": "[{v}, {v}]",
            },
            dr_apply={
                "static_friction_range": "[{lo}, {hi}]",
                "dynamic_friction_range": "[{lo}, {hi}]",
            },
            mode="startup",
        ),
        ParamSpec(
            name="restitution",
            event_term="events.physics_material",
            grid=(0.0, 0.1, 0.3, 0.5, 0.8, 1.0),
            set_constant={"restitution_range": "[{v}, {v}]"},
            dr_apply={"restitution_range": "[{lo}, {hi}]"},
            mode="startup",
        ),
        ParamSpec(
            name="added_base_mass",
            event_term="events.add_base_mass",
            grid=(-5.0, -3.0, -1.0, 0.0, 1.0, 3.0, 5.0, 10.0),
            set_constant={"mass_distribution_params": "[{v}, {v}]"},
            dr_apply={"mass_distribution_params": "[{lo}, {hi}]"},
            mode="reset",
        ),
        # -- fabricated terms (recovery task has none of these; RAPP injects them) --
        ParamSpec(
            name="push_velocity",
            event_term="events.dr_forge_push",
            grid=(0.0, 0.5, 1.0, 2.0, 3.0),
            set_constant={"velocity_range": "{{'x': [-{v}, {v}], 'y': [-{v}, {v}]}}"},
            dr_apply={"velocity_range": "{{'x': [-{hi}, {hi}], 'y': [-{hi}, {hi}]}}"},
            event_fn="isaaclab.envs.mdp.push_by_setting_velocity",
            mode="interval",
            transient_interval_s=0.5,         # RAPP eval: fire within the short rollout
            dr_interval_range_s=(5.0, 10.0),  # DR training: realistic periodic shove cadence
            static_params={"asset_cfg": 'SceneEntityCfg("robot")'},
            notes="Mid-episode shove; magnitude in m/s added to base xy velocity.",
        ),
        ParamSpec(
            name="gravity_z_offset",
            event_term="events.dr_forge_gravity",
            grid=(-3.0, -1.0, 0.0, 1.0, 3.0),
            set_constant={"gravity_distribution_params": "([0.0, 0.0, {v}], [0.0, 0.0, {v}])"},
            dr_apply={"gravity_distribution_params": "([0.0, 0.0, {lo}], [0.0, 0.0, {hi}])"},
            event_fn="isaaclab.envs.mdp.randomize_physics_scene_gravity",
            mode="reset",
            static_params={"operation": "'add'"},
            notes="Offset added to gravity z (base -9.8). CAVEAT: same gravity for ALL envs.",
        ),
    ],
    rewards_cfg_attr="rewards",
    experiment_name="ayg_recovery_flat",
    rapp_eval_script="/home/nora-cf/dr_forge/src/dr_forge/exec/rapp_eval_recovery.py",
)

register_spec(RECOVERY_AYG)
