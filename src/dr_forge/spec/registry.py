"""A tiny in-process registry mapping ``task_id`` -> ``TaskSpec``.

Specs self-register by calling ``register_spec`` at import time (see ``specs/``). The CLI
resolves ``--spec <task_id>`` by importing the ``dr_forge_specs`` namespace and looking it up.
Keeping this decoupled from the core means new tasks never touch framework code.
"""

from __future__ import annotations

import importlib
import pkgutil

from dr_forge.spec.task_spec import TaskSpec

_REGISTRY: dict[str, TaskSpec] = {}


def register_spec(spec: TaskSpec) -> TaskSpec:
    """Register a TaskSpec by its ``task_id``. Raises on duplicate ids."""
    if spec.task_id in _REGISTRY and _REGISTRY[spec.task_id] is not spec:
        raise ValueError(f"Duplicate TaskSpec id: {spec.task_id!r}")
    _REGISTRY[spec.task_id] = spec
    return spec


def _discover() -> None:
    """Import every module under ``dr_forge.specs`` so the shipped example specs self-register.

    User-defined specs living outside the package can be registered by importing their module
    (e.g. ``--spec-module my_pkg.my_spec`` on the CLI) before resolution.
    """
    try:
        specs_pkg = importlib.import_module("dr_forge.specs")
    except ModuleNotFoundError:
        return
    for mod in pkgutil.iter_modules(specs_pkg.__path__):
        importlib.import_module(f"dr_forge.specs.{mod.name}")


def get_spec(task_id: str) -> TaskSpec:
    """Resolve a registered TaskSpec by id, discovering the ``specs`` package on demand."""
    if task_id not in _REGISTRY:
        _discover()
    if task_id not in _REGISTRY:
        raise KeyError(f"Unknown spec {task_id!r}. Known: {sorted(_REGISTRY)}")
    return _REGISTRY[task_id]


def list_specs() -> list[str]:
    """List all known spec ids (after discovery)."""
    _discover()
    return sorted(_REGISTRY)
