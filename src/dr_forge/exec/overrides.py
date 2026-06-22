"""Turn a ``ParamSpec`` + a value into concrete event-config edits.

Two consumers:
  * RAPP (Stage 2) pins a single physics parameter CONSTANT at a grid value.
  * DR generation (Stage 3) sets a parameter's randomization range to the LLM's chosen [lo, hi].

We represent an edit as an ``EventEdit`` (a structured, immutable description) rather than a raw
Hydra string, because the robust injection path is the train/eval *shim* mutating ``env_cfg``
directly via ``setattr`` -- this does not depend on whether the task registered its event ``params``
dict as a Hydra-overridable structured node. ``to_hydra_overrides`` is provided for the cases where
plain CLI overrides do work (and for human-readable logging).

The template strings in ``ParamSpec.set_constant`` / ``dr_apply`` are ``str.format`` templates that,
once filled, are valid Python literals parsed by ``ast.literal_eval``. For dict-valued event params,
double the literal braces in the spec, e.g. ``"{{'x': [{v}, {v}], 'y': [{v}, {v}]}}"``.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Any

from dr_forge.spec.task_spec import ParamSpec


@dataclass(frozen=True)
class EventEdit:
    """A structured edit to one event term, applied by the shim before ``gym.make``."""

    term_path: str
    """Dotted path relative to env_cfg, e.g. "events.physics_material"."""
    param_updates: dict[str, Any]
    """Event-term ``params`` keys -> parsed Python values."""
    interval_range_s: tuple[float, float] | None = None
    """If set, override the term's ``interval_range_s`` (RAPP interval-shortening trick)."""
    fabricate: bool = False
    """True if the base task lacks this term and the shim must CREATE it (RAPP)."""
    event_fn: str | None = None
    """Fully-qualified mdp function to use when fabricating."""
    mode: str = "startup"
    """Event mode when fabricating."""
    static_params: dict[str, Any] = field(default_factory=dict)
    """Extra constant params (parsed) needed when fabricating."""

    def as_dict(self) -> dict[str, Any]:
        """JSON-serializable view consumed by the train/eval shim inside the container."""
        return {
            "term_path": self.term_path,
            "param_updates": self.param_updates,
            "interval_range_s": list(self.interval_range_s) if self.interval_range_s else None,
            "fabricate": self.fabricate,
            "event_fn": self.event_fn,
            "mode": self.mode,
            "static_params": self.static_params,
        }


def _fill(template: str, **kw: float) -> Any:
    """Fill a format template and parse the result as a Python literal."""
    rendered = template.format(**kw)
    try:
        return ast.literal_eval(rendered)
    except (ValueError, SyntaxError) as exc:  # pragma: no cover - surfaced clearly
        raise ValueError(f"Template {template!r} -> {rendered!r} is not a valid Python literal: {exc}") from exc


def _parse_static(static_params: dict[str, str]) -> dict[str, Any]:
    """Parse static-param templates that may NOT be literals (e.g. SceneEntityCfg(...) expressions).

    Values that parse as literals are parsed; everything else is passed through verbatim as a string
    for the shim to ``eval`` in the isaaclab namespace (e.g. an ``asset_cfg`` expression).
    """
    out: dict[str, Any] = {}
    for key, raw in static_params.items():
        try:
            out[key] = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            out[key] = raw  # shim evaluates in isaaclab context
    return out


def constant_edit(param: ParamSpec, value: float) -> EventEdit:
    """Build the edit that pins ``param`` CONSTANT at ``value`` for a RAPP sweep point."""
    updates = {k: _fill(tpl, v=value) for k, tpl in param.set_constant.items()}
    interval = None
    if param.transient_interval_s is not None:
        interval = (param.transient_interval_s, param.transient_interval_s)
    return EventEdit(
        term_path=param.event_term,
        param_updates=updates,
        interval_range_s=interval,
        fabricate=param.event_fn is not None,
        event_fn=param.event_fn,
        mode=param.mode,
        static_params=_parse_static(dict(param.static_params)),
    )


def dr_edit(param: ParamSpec, lo: float, hi: float) -> EventEdit:
    """Build the edit that sets ``param``'s randomization range to [lo, hi] for Stage 3.

    Interval-mode terms get a realistic periodic ``interval_range_s`` for DR training (the Isaac Lab
    EventManager rejects an interval term without one); fabricated interval terms default to (5, 10)s.
    """
    updates = {k: _fill(tpl, lo=lo, hi=hi) for k, tpl in param.dr_apply.items()}
    interval = None
    if param.mode == "interval":
        interval = param.dr_interval_range_s or (5.0, 10.0)
    return EventEdit(
        term_path=param.event_term,
        param_updates=updates,
        interval_range_s=interval,
        fabricate=param.event_fn is not None,
        event_fn=param.event_fn,
        mode=param.mode,
        static_params=_parse_static(dict(param.static_params)),
    )


def to_hydra_overrides(edit: EventEdit, *, root: str = "env") -> list[str]:
    """Render an EventEdit as Hydra CLI override strings (best-effort, for logging / simple cases).

    Note: list/dict values are emitted without spaces (Hydra is whitespace-sensitive).
    """

    def _fmt(value: Any) -> str:
        return repr(value).replace(" ", "")

    base = f"{root}.{edit.term_path}.params"
    overrides = [f"{base}.{key}={_fmt(val)}" for key, val in edit.param_updates.items()]
    if edit.interval_range_s is not None:
        overrides.append(f"{root}.{edit.term_path}.interval_range_s={_fmt(list(edit.interval_range_s))}")
    return overrides
