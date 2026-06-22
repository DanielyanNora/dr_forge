# Copyright (c) 2026 Nora. MIT License.
"""Apply dr_forge EventEdits to an Isaac Lab ``env_cfg`` (container-side, before ``gym.make``).

Shared by the train shim (DR-stage training) and the RAPP eval shim (constant-pin sweeps). Consumes
the JSON produced by ``exec.overrides.EventEdit.as_dict``. Imports isaaclab lazily so the module can
be byte-compiled on the host; it is only *executed* inside the container.
"""

from __future__ import annotations

import importlib
import json
from typing import Any


def _import_callable(path: str):
    """Import 'pkg.mod.func' -> the callable."""
    module_path, _, name = path.rpartition(".")
    return getattr(importlib.import_module(module_path), name)


def _coerce(value: Any):
    """Turn a serialized param value into a runtime value, eval-ing string expressions in context."""
    from isaaclab.managers import SceneEntityCfg  # lazy

    if isinstance(value, str):
        # static-param expressions like 'SceneEntityCfg("robot")' or "'add'"
        return eval(value, {"SceneEntityCfg": SceneEntityCfg})  # noqa: S307 - trusted internal templates
    if isinstance(value, list):
        return [_coerce(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_coerce(v) for v in value)
    return value


def apply_event_edits(env_cfg, edits: list[dict]) -> None:
    """Apply/fabricate event terms on ``env_cfg.events`` from a list of serialized EventEdits."""
    from isaaclab.managers import EventTermCfg  # lazy

    events = env_cfg.events
    for edit in edits:
        term_name = edit["term_path"].rpartition(".")[2]
        params = {k: _coerce(v) for k, v in edit["param_updates"].items()}
        static = {k: _coerce(v) for k, v in edit.get("static_params", {}).items()}
        interval = tuple(edit["interval_range_s"]) if edit.get("interval_range_s") else None
        if edit.get("fabricate") and not hasattr(events, term_name):
            term = EventTermCfg(func=_import_callable(edit["event_fn"]), mode=edit["mode"], params={**static, **params})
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


def apply_event_edits_file(env_cfg, path: str) -> None:
    """Load a JSON file of EventEdits and apply them."""
    with open(path) as f:
        apply_event_edits(env_cfg, json.load(f))
