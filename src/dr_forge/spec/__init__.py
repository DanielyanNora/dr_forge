"""Task specification layer: the universal onboarding contract + a registry to resolve specs."""

from dr_forge.spec.registry import get_spec, list_specs, register_spec
from dr_forge.spec.task_spec import (
    OracleKind,
    OracleSpec,
    ParamSpec,
    RewardContext,
    TaskSpec,
)

__all__ = [
    "OracleKind",
    "OracleSpec",
    "ParamSpec",
    "RewardContext",
    "TaskSpec",
    "get_spec",
    "list_specs",
    "register_spec",
]
