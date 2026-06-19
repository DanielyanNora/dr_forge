# Copyright (c) 2026 Nora. MIT License.
"""Hand-written GenRewardsCfg for the M1 injection smoke test.

Mirrors the known-good recovery RewardsCfg (so a short run should behave like the baseline) and
adds (a) a tiny dr_forge custom-helper term to exercise the ``g.*`` path and (b) zero-weight oracle
terms that the RewardManager still logs as ``Episode_Reward/_oracle_*`` for correlation. If this
trains and those TB tags appear, the manager-based reward-injection mechanism is proven.
"""

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from cf_lab.tasks.manager_based.recovery import mdp  # existing helpers (allowed)

import gen_rewards_mdp as g  # custom helpers (same dir, on sys.path)


@configclass
class GenRewardsCfg:
    # -- task terms (mirror the baseline recovery reward) --
    upright = RewTerm(func=mdp.upright_reward, weight=0.5)
    base_height = RewTerm(func=mdp.base_height_reward, weight=2.0)
    joint_pose = RewTerm(func=mdp.JointPoseReward, weight=1.5, params={"std": 0.5})
    foot_contact = RewTerm(
        func=mdp.foot_contact_reward,
        weight=0.5,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_Foot"), "threshold": 1.0},
    )
    standing_bonus = RewTerm(func=mdp.StandingBonus, weight=10.0, params={"std": 0.2})

    # -- thresholded penalties --
    ang_vel = RewTerm(func=mdp.ang_vel_threshold_penalty, weight=-0.02, params={"threshold": 4.0})
    joint_vel = RewTerm(func=mdp.joint_vel_threshold_penalty, weight=-1.0e-3, params={"threshold": 8.0})

    # -- regularizers --
    joint_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=-1.0e-5)
    joint_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-1.0e-7)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-1.0e-3)
    body_lin_acc_l2 = RewTerm(
        func=mdp.body_lin_acc_l2, weight=-1.0e-3, params={"asset_cfg": SceneEntityCfg("robot", body_names="Base")}
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.1,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_Foot"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_Foot"),
        },
    )

    # -- dr_forge custom-helper smoke term (exercises the g.* path) --
    height_shaping = RewTerm(func=g.height_above_feet, weight=0.05)

    # -- zero-weight oracle terms (logged, non-gradient) for correlation --
    _oracle_upright = RewTerm(func=mdp.upright_reward, weight=0.0)
    _oracle_height = RewTerm(func=mdp.base_height_reward, weight=0.0)
