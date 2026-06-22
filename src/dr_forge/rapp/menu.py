"""Render RAPP feasible windows into the menu shown to the DR-generation LLM (and windows.md).

One line per parameter stating the feasible range, contiguity, the event it maps to, and any caveat.
Pure string formatting -- unit-testable.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from dr_forge.rapp.window import FeasibleWindow
from dr_forge.spec.task_spec import ParamSpec


def _line(win: FeasibleWindow, param: ParamSpec | None) -> str:
    event = (param.event_fn or param.event_term) if param else "?"
    note = f"  [{win.notes}]" if win.notes else ""
    extra = f"  event={event}"
    if param and param.notes:
        extra += f"  ({param.notes})"
    if not win.any_feasible:
        return f"- {win.param}: NO feasible value found in the swept grid -- do not randomize.{extra}"
    if win.contiguous:
        return f"- {win.param}: feasible [{win.lo}, {win.hi}] (contiguous){extra}{note}"
    return (
        f"- {win.param}: feasible spans [{win.lo}, {win.hi}] but is NON-CONTIGUOUS; "
        f"stay within [{win.contiguous_lo}, {win.contiguous_hi}].{extra}{note}"
    )


def render_menu(windows: Sequence[FeasibleWindow], params: Sequence[ParamSpec] = ()) -> str:
    """Render the windows as a bulleted menu. ``params`` (optional) adds event/caveat context."""
    by_name: Mapping[str, ParamSpec] = {p.name: p for p in params}
    return "\n".join(_line(w, by_name.get(w.param)) for w in windows)
