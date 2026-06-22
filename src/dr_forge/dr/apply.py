"""Validate the LLM's chosen DR ranges against the RAPP windows and build EventEdits.

The LLM returns ``{"randomize": [{"param","lo","hi"}, ...]}``. We trust the LLM's *selection* but
enforce the safety guarantee in code: every chosen range is clamped into that parameter's feasible
window (the largest contiguous sub-interval when the window is non-contiguous), and any unknown or
fully-out-of-window choice is rejected. This is the hard backstop behind the prompt-level instruction.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from dr_forge.exec.overrides import EventEdit, dr_edit
from dr_forge.rapp.window import FeasibleWindow
from dr_forge.spec.task_spec import ParamSpec


@dataclass(frozen=True)
class DrChoice:
    param: str
    lo: float
    hi: float
    clamped: bool
    note: str = ""


@dataclass(frozen=True)
class DrConfig:
    edits: list[EventEdit]
    choices: list[DrChoice]
    rejected: list[str]

    def as_dict(self) -> dict[str, Any]:
        return {
            "choices": [vars(c) for c in self.choices],
            "rejected": self.rejected,
        }


def _feasible_bounds(win: FeasibleWindow) -> tuple[float, float]:
    """The interval the DR range must fit inside: the largest contiguous feasible sub-interval."""
    if win.contiguous:
        return win.lo, win.hi  # type: ignore[return-value]
    return win.contiguous_lo, win.contiguous_hi  # type: ignore[return-value]


def validate_and_build(
    parsed: Mapping[str, Any],
    windows: Mapping[str, FeasibleWindow],
    params: Mapping[str, ParamSpec],
) -> DrConfig:
    """Validate the LLM's JSON choice and produce clamped EventEdits + a report."""
    edits: list[EventEdit] = []
    choices: list[DrChoice] = []
    rejected: list[str] = []

    for item in parsed.get("randomize", []):
        try:
            name = str(item["param"])
            lo, hi = float(item["lo"]), float(item["hi"])
        except (KeyError, TypeError, ValueError):
            rejected.append(f"{item!r}: malformed entry")
            continue
        if lo > hi:
            lo, hi = hi, lo

        win = windows.get(name)
        ps = params.get(name)
        if win is None or ps is None:
            rejected.append(f"{name}: unknown parameter")
            continue
        if not win.any_feasible:
            rejected.append(f"{name}: no feasible window — cannot randomize")
            continue

        wlo, whi = _feasible_bounds(win)
        clo, chi = max(lo, wlo), min(hi, whi)
        if clo > chi:
            rejected.append(f"{name}: requested [{lo}, {hi}] lies entirely outside feasible [{wlo}, {whi}]")
            continue
        clamped = (clo != lo) or (chi != hi)
        note = f"clamped to feasible [{wlo}, {whi}]" if clamped else ""
        choices.append(DrChoice(param=name, lo=clo, hi=chi, clamped=clamped, note=note))
        edits.append(dr_edit(ps, clo, chi))

    return DrConfig(edits=edits, choices=choices, rejected=rejected)


def menu_params(params: Sequence[ParamSpec]) -> dict[str, ParamSpec]:
    """Convenience: name -> ParamSpec map."""
    return {p.name: p for p in params}
