"""Locate the latest rsl_rl checkpoint in a run's log dir.

rsl_rl writes ``model_<iteration>.pt`` (verified: model_0, model_50, ... and a final model_<last>).
The latest is the highest iteration number, NOT lexicographic (model_50 > model_100 lexically).
"""

from __future__ import annotations

import re
from pathlib import Path

_MODEL_RE = re.compile(r"model_(\d+)\.pt$")


def latest_checkpoint(log_dir: str | Path) -> Path | None:
    """Return the ``model_<n>.pt`` with the highest n in ``log_dir``, or None if none exist."""
    log_dir = Path(log_dir)
    if not log_dir.is_dir():
        return None
    best: tuple[int, Path] | None = None
    for p in log_dir.glob("model_*.pt"):
        m = _MODEL_RE.search(p.name)
        if m:
            n = int(m.group(1))
            if best is None or n > best[0]:
                best = (n, p)
    return best[1] if best else None
