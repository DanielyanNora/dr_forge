"""The universal task-onboarding contract.

Everything robot/task-specific in dr_forge lives in one ``TaskSpec``. The orchestrator,
LLM client, RAPP engine, and DR engine are all task-agnostic and consume only these
dataclasses. Onboarding a new policy = writing one ``TaskSpec`` (data, not code).

All specs are frozen (immutable) per the project's immutability convention.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum


class OracleKind(str, Enum):
    """How task fitness ("success") is measured for a trained policy.

    EVAL_SCRIPT  -- run an external eval script as a subprocess and regex its stdout for a
                    float (e.g. cf_lab's ``eval_recovery.py`` prints ``SUCCESS RATE (stand): X%``).
                    This is the most robust and is reward-independent by construction.
    REWARD_TERM  -- read a TensorBoard scalar tag as fitness (e.g. ``Train/mean_reward`` or a
                    specific ``Episode_Reward/<term>``). No extra eval pass needed.
    SUCCESS_EXPR -- (planned) evaluate a torch boolean expression over end-of-episode state.
                    A code-free fallback for tasks lacking a dedicated eval script.
    """

    EVAL_SCRIPT = "eval_script"
    REWARD_TERM = "reward_term"
    SUCCESS_EXPR = "success_expr"


@dataclass(frozen=True)
class OracleSpec:
    """Pluggable success/fitness oracle. See ``OracleKind`` for the three strategies."""

    kind: OracleKind

    # -- EVAL_SCRIPT --
    script_path: str | None = None
    """Absolute path to the eval script (runs under the Isaac Lab python)."""
    stdout_regex: str | None = None
    r"""Regex with ONE capture group yielding a float, e.g. r"SUCCESS RATE \(stand\)\s*:\s*([\d.]+)%"."""
    extra_args: Sequence[str] = ()
    """Extra CLI args for the eval script, e.g. ("--num_episodes", "4")."""

    # -- REWARD_TERM --
    fitness_tb_tag: str = "Train/mean_reward"
    """TensorBoard scalar tag used as fitness when kind == REWARD_TERM."""

    # -- SUCCESS_EXPR --
    success_expr: str | None = None
    """A torch boolean expression over a provided state dict (planned)."""

    higher_is_better: bool = True
    """Direction of optimization for the fitness scalar."""

    def __post_init__(self) -> None:
        if self.kind == OracleKind.EVAL_SCRIPT:
            if not self.script_path or not self.stdout_regex:
                raise ValueError("EVAL_SCRIPT oracle requires both script_path and stdout_regex.")
        elif self.kind == OracleKind.SUCCESS_EXPR and not self.success_expr:
            raise ValueError("SUCCESS_EXPR oracle requires success_expr.")


@dataclass(frozen=True)
class ParamSpec:
    """One randomizable physics parameter: how to SWEEP it (RAPP) and how to DR it (Stage 3).

    A single logical parameter (e.g. "friction") may drive several event-term fields at once
    (e.g. both static and dynamic friction ranges) -- hence the template dicts below map a
    single scalar / range onto possibly multiple event params.
    """

    name: str
    """Logical id used in prompts and artifacts, e.g. "friction"."""
    event_term: str
    """Dotted cfg path of the event term, relative to env, e.g. "events.physics_material"."""
    grid: Sequence[float]
    """RAPP sweep values, low -> high, e.g. (0.0, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0)."""
    set_constant: Mapping[str, str]
    """Map event-param name -> a {v}-templated literal that pins it CONSTANT for a RAPP point.
    Example: {"static_friction_range": "[{v}, {v}]", "dynamic_friction_range": "[{v}, {v}]"}."""
    dr_apply: Mapping[str, str]
    """Map event-param name -> a {lo}/{hi}-templated literal for the chosen DR range.
    Example: {"static_friction_range": "[{lo}, {hi}]"}."""

    # -- metadata used when RAPP must FABRICATE a term the base task lacks --
    event_fn: str | None = None
    """Fully qualified mdp event function (e.g. "isaaclab.envs.mdp.push_by_setting_velocity").
    Required only if the base task has no ``event_term`` and RAPP must inject one."""
    mode: str = "startup"
    """Event mode: prestartup | startup | reset | interval."""
    transient_interval_s: float | None = None
    """If set, override the term's interval_range_s to (v, v) during the SHORT RAPP eval so a
    transient disturbance (push/gravity) reliably fires. Only meaningful for mode == "interval"."""
    dr_interval_range_s: tuple[float, float] | None = None
    """Periodic interval (lo, hi) seconds for an interval-mode term during DR *training* (a realistic
    disturbance cadence, unlike the short RAPP-eval value). Required for fabricated interval terms;
    defaults to (5.0, 10.0) if a fabricated interval term leaves it unset."""
    static_params: Mapping[str, str] = field(default_factory=dict)
    """Extra constant params needed when fabricating the term (e.g. asset_cfg expression, num_buckets)."""

    distribution: str = "uniform"
    """DR sampling distribution: uniform | log_uniform | gaussian."""
    notes: str = ""
    """Free-text caveats surfaced into the DR menu (e.g. gravity is same-for-all-envs)."""


@dataclass(frozen=True)
class RewardContext:
    """The static context block shown to the LLM during reward generation (prompt-cached).

    Pure documentation strings -- this is the only thing standing between the LLM and a
    crash from referencing a non-existent env attribute, so ``safe_env_api`` must be honest.
    """

    observation_doc: str
    """What the policy/critic observe and the meaning of each term."""
    safe_env_api: str
    """The WHITELIST of env attributes the LLM may read (verified to exist on the task's asset),
    e.g. ``env.scene[asset].data.root_pos_w``, ``...projected_gravity_b``, ``...joint_pos``."""
    existing_helpers: str
    """Signatures + one-line descriptions of reusable ``mdp.*`` reward helpers the LLM may call."""
    oracle_doc: str
    """Natural-language description of what counts as task success (mirrors the oracle)."""
    code_template: str
    """The exact ``RewardsCfg`` skeleton the LLM must fill (shows both function- and class-style terms)."""


@dataclass(frozen=True)
class TaskSpec:
    """Complete, immutable description of one task for the full 3-stage pipeline."""

    task_id: str
    """Short slug, e.g. "recovery_ayg"."""
    import_module: str
    """Module to import so ``gym.register`` fires for the task (e.g. "cf_lab.tasks")."""
    gym_train_id: str
    """Gym id used for training (e.g. "Isaac-Recovery-Flat-Ayg-v0")."""
    gym_play_id: str
    """Reduced -Play- gym id used for RAPP/eval (e.g. "Isaac-Recovery-Flat-Ayg-Play-v0")."""
    train_script: str
    """Absolute path to the task's rsl_rl train.py (the shim mirrors it)."""
    isaaclab_python: str
    """Absolute path to the python interpreter that owns isaaclab/rsl_rl (the Isaac Lab env)."""

    description: str
    """Natural-language task description shown to the LLM."""
    safety_instruction: str
    """Sim-to-real safety guidance concatenated into the task prompt (DrEureka's safety lever)."""

    reward_context: RewardContext
    oracle: OracleSpec
    params: Sequence[ParamSpec]

    rewards_cfg_attr: str = "rewards"
    """Attribute on env_cfg holding the RewardsCfg (the shim swaps env_cfg.<this>)."""
    experiment_name: str = ""
    """rsl_rl experiment_name -> logs/rsl_rl/<experiment_name>/... (for TB log discovery)."""
    rapp_eval_script: str | None = None
    """Abs path to a RAPP eval shim that applies event edits + prints the oracle line (event-injection
    capable, unlike a plain eval script). Required for the RAPP stage. For recovery this is dr_forge's
    rapp_eval_recovery.py."""

    # -- loop knobs (defaults match DrEureka) --
    k_reward: int = 16
    n_iters: int = 5
    k_dr: int = 16
    train_iters_reward: int = 1500
    train_iters_final: int = 3000
    num_envs: int = 4096
    eval_num_envs: int = 512

    # -- RAPP knobs --
    rapp_success_threshold: float = 50.0
    """A grid value is "feasible" if oracle fitness >= this (in the oracle's own units, e.g. %)."""
    rapp_play_num_envs: int = 256

    def with_overrides(self, **changes: object) -> "TaskSpec":
        """Return a copy with knob overrides (immutability-preserving)."""
        from dataclasses import replace

        return replace(self, **changes)  # type: ignore[arg-type]
