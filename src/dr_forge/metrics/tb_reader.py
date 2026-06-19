"""Read rsl_rl TensorBoard scalars after a run.

rsl_rl logs per-reward-term episode values as ``Episode_Reward/<term>`` and totals as
``Train/mean_reward`` / ``Train/mean_episode_length`` (verified, Isaac Lab 2.3.2). We read them
back to (a) build reward-stage reflection trajectories and (b) compute oracle correlation against
zero-weight logging terms.

Adapted from IsaacLabEureka's ``load_tensorboard_logs`` (Apache-2.0); reworked to use tbparse when
available with an EventAccumulator fallback, and to expose latest-run discovery.
"""

from __future__ import annotations

import os
from pathlib import Path


def latest_run_dir(experiment_dir: str | os.PathLike[str], run_name: str | None = None) -> Path:
    """Return the most recent ``<timestamp>[_<run_name>]`` run dir under an experiment dir.

    If ``run_name`` is given, only dirs ending with that suffix are considered (the dr_forge
    convention is to pass a deterministic run_name per candidate so the dir is unambiguous).
    """
    exp = Path(experiment_dir)
    if not exp.is_dir():
        raise FileNotFoundError(f"Experiment dir does not exist: {exp}")
    candidates = [p for p in exp.iterdir() if p.is_dir()]
    if run_name:
        candidates = [p for p in candidates if p.name.endswith(f"_{run_name}")]
    if not candidates:
        raise FileNotFoundError(f"No run dirs found under {exp} (run_name={run_name!r})")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def read_scalars(run_dir: str | os.PathLike[str]) -> dict[str, list[tuple[int, float]]]:
    """Read all scalar tags from a run dir -> {tag: [(step, value), ...]} sorted by step."""
    run_dir = str(run_dir)
    try:
        return _read_with_tbparse(run_dir)
    except ImportError:
        return _read_with_event_accumulator(run_dir)


def read_scalar(run_dir: str | os.PathLike[str], tag: str) -> list[tuple[int, float]]:
    """Read a single scalar tag's (step, value) series. Empty list if the tag is absent."""
    return read_scalars(run_dir).get(tag, [])


def final_value(run_dir: str | os.PathLike[str], tag: str) -> float:
    """Return the last value of ``tag`` (highest step). Raises if the tag is missing/empty."""
    series = read_scalar(run_dir, tag)
    if not series:
        raise KeyError(f"Scalar tag {tag!r} not found in {run_dir}")
    return series[-1][1]


def _read_with_tbparse(run_dir: str) -> dict[str, list[tuple[int, float]]]:
    from tbparse import SummaryReader  # type: ignore

    df = SummaryReader(run_dir).scalars
    out: dict[str, list[tuple[int, float]]] = {}
    if df is None or len(df) == 0:
        return out
    for tag, group in df.groupby("tag"):
        ordered = group.sort_values("step")
        out[str(tag)] = list(zip(ordered["step"].astype(int), ordered["value"].astype(float)))
    return out


def _read_with_event_accumulator(run_dir: str) -> dict[str, list[tuple[int, float]]]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # type: ignore

    acc = EventAccumulator(run_dir)
    acc.Reload()
    out: dict[str, list[tuple[int, float]]] = {}
    for tag in acc.Tags().get("scalars", []):
        out[tag] = [(int(e.step), float(e.value)) for e in acc.Scalars(tag)]
    return out
