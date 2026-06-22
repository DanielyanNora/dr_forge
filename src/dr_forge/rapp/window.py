"""Compute a parameter's feasible window from a RAPP grid sweep.

For each grid value we held the parameter constant in sim, rolled out the Stage-1 policy, and
recorded the oracle fitness. A value is *feasible* if fitness clears the threshold. The window is
``[min feasible, max feasible]`` (the DrEureka definition -- NO multiplicative expansion).

A subtlety DrEureka glosses over: feasibility can be NON-CONTIGUOUS (feasible at 0.1 and 5.0 but
not at 1.0). Reporting ``[0.1, 5.0]`` would then be a lie. We detect this and also expose the
largest *contiguous* feasible sub-interval, which Stage 3 uses to avoid straddling an infeasible gap.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class FeasibleWindow:
    """Result of a single parameter's RAPP sweep."""

    param: str
    grid: tuple[float, ...]
    success: tuple[float, ...]
    threshold: float
    feasible_mask: tuple[bool, ...]
    any_feasible: bool
    lo: float | None
    """Min feasible grid value (None if nothing feasible)."""
    hi: float | None
    """Max feasible grid value (None if nothing feasible)."""
    contiguous: bool
    """True if every grid value between lo and hi is also feasible."""
    contiguous_lo: float | None
    """Lo of the LARGEST contiguous feasible run (== lo when contiguous)."""
    contiguous_hi: float | None
    """Hi of the largest contiguous feasible run (== hi when contiguous)."""
    notes: str = ""

    def as_dict(self) -> dict:
        """JSON-serializable view for artifacts."""
        return {
            "param": self.param,
            "grid": list(self.grid),
            "success": list(self.success),
            "threshold": self.threshold,
            "feasible_mask": list(self.feasible_mask),
            "any_feasible": self.any_feasible,
            "lo": self.lo,
            "hi": self.hi,
            "contiguous": self.contiguous,
            "contiguous_lo": self.contiguous_lo,
            "contiguous_hi": self.contiguous_hi,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "FeasibleWindow":
        """Reconstruct a window from its ``as_dict`` form (e.g. loading windows.json)."""
        return cls(
            param=d["param"], grid=tuple(d["grid"]), success=tuple(d["success"]),
            threshold=d["threshold"], feasible_mask=tuple(d["feasible_mask"]),
            any_feasible=d["any_feasible"], lo=d["lo"], hi=d["hi"],
            contiguous=d["contiguous"], contiguous_lo=d["contiguous_lo"],
            contiguous_hi=d["contiguous_hi"], notes=d.get("notes", ""),
        )


def _largest_true_run(mask: Sequence[bool]) -> tuple[int, int] | None:
    """Return (start, end) inclusive indices of the longest run of True, or None."""
    best: tuple[int, int] | None = None
    best_len = 0
    run_start: int | None = None
    for i, flag in enumerate(mask):
        if flag and run_start is None:
            run_start = i
        if (not flag or i == len(mask) - 1) and run_start is not None:
            run_end = i if flag else i - 1
            run_len = run_end - run_start + 1
            if run_len > best_len:
                best, best_len = (run_start, run_end), run_len
            run_start = None
    return best


def compute_window(
    param: str,
    grid: Sequence[float],
    success: Sequence[float],
    threshold: float,
    *,
    higher_is_better: bool = True,
    notes: str = "",
) -> FeasibleWindow:
    """Compute the feasible window for one parameter from its sweep results."""
    if len(grid) != len(success):
        raise ValueError(f"grid ({len(grid)}) and success ({len(success)}) length mismatch for {param!r}")
    if not grid:
        raise ValueError(f"empty grid for {param!r}")

    mask = tuple((s >= threshold) if higher_is_better else (s <= threshold) for s in success)
    feasible_idx = [i for i, ok in enumerate(mask) if ok]

    if not feasible_idx:
        return FeasibleWindow(
            param=param, grid=tuple(grid), success=tuple(success), threshold=threshold,
            feasible_mask=mask, any_feasible=False, lo=None, hi=None,
            contiguous=False, contiguous_lo=None, contiguous_hi=None,
            notes=(notes + " | NO feasible value found").strip(" |"),
        )

    lo_i, hi_i = feasible_idx[0], feasible_idx[-1]
    contiguous = all(mask[i] for i in range(lo_i, hi_i + 1))
    run = _largest_true_run(mask)
    c_lo = grid[run[0]] if run else None
    c_hi = grid[run[1]] if run else None
    note = notes
    if not contiguous:
        note = (note + " | NON-CONTIGUOUS feasibility; using largest contiguous sub-interval for DR").strip(" |")

    return FeasibleWindow(
        param=param, grid=tuple(grid), success=tuple(success), threshold=threshold,
        feasible_mask=mask, any_feasible=True,
        lo=grid[lo_i], hi=grid[hi_i],
        contiguous=contiguous, contiguous_lo=c_lo, contiguous_hi=c_hi, notes=note,
    )
