"""Render prompts from Jinja templates and assemble Claude system/message payloads.

Caching strategy: the large, per-task-static context (task description, safety, observations, safe
API, helpers, code template) goes into a SYSTEM block marked ``cache_control: ephemeral``. Across the
K parallel samples of one iteration and across N iterations this prefix is cached; only the small
per-iteration reflection (a user message) is uncached.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from dr_forge.spec.task_spec import TaskSpec

_PROMPT_DIR = Path(__file__).parent / "prompts"


@lru_cache(maxsize=1)
def _env() -> Environment:
    return Environment(
        loader=FileSystemLoader(str(_PROMPT_DIR)),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
    )


def _render(template: str, **ctx: Any) -> str:
    return _env().get_template(template).render(**ctx)


def reward_system_blocks(spec: TaskSpec) -> list[dict[str, Any]]:
    """Build Claude ``system`` content blocks for reward generation (context block is cached)."""
    rc = spec.reward_context
    system_text = _render("reward_system.j2", safety_instruction=spec.safety_instruction)
    context_text = _render(
        "reward_context.j2",
        description=spec.description,
        oracle_doc=rc.oracle_doc,
        observation_doc=rc.observation_doc,
        safe_env_api=rc.safe_env_api,
        existing_helpers=rc.existing_helpers,
        code_template=rc.code_template,
    )
    return [
        {"type": "text", "text": system_text},
        {"type": "text", "text": context_text, "cache_control": {"type": "ephemeral"}},
    ]


def reward_initial_user() -> str:
    return _render("reward_initial.j2")


def reward_reflection_user(
    *,
    fitness: float,
    fitness_units: str,
    component_lines: str,
    global_lines: str,
    train_iters: int,
    log_every: int,
) -> str:
    return _render(
        "reward_reflection.j2",
        fitness=f"{fitness:.3f}",
        fitness_units=fitness_units,
        component_lines=component_lines,
        global_lines=global_lines,
        train_iters=train_iters,
        log_every=log_every,
    )


def dr_system_blocks() -> list[dict[str, Any]]:
    """Claude ``system`` content for DR generation (one small block)."""
    return [{"type": "text", "text": _render("dr_system.j2")}]


def dr_user(spec: TaskSpec, windows_menu: str) -> str:
    return _render("dr_user.j2", description=spec.description, windows_menu=windows_menu)
