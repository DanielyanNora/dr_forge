"""Format trained-policy TensorBoard metrics into the reward-reflection feedback text.

Mirrors DrEureka/Eureka's feedback: per-component episode-reward trajectories (sub-sampled to ~10
points) with Max/Mean/Min, plus a few global metrics. Pure functions over the scalar dict returned
by ``metrics.tb_reader.read_scalars`` -- fully unit-testable.
"""

from __future__ import annotations

from collections.abc import Sequence

Series = Sequence[tuple[int, float]]
Scalars = dict[str, list[tuple[int, float]]]

DEFAULT_GLOBAL_TAGS = ("Train/mean_reward", "Train/mean_episode_length")
REWARD_PREFIX = "Episode_Reward/"


def _values(series: Series) -> list[float]:
    return [v for _, v in series]


def _subsample(values: Sequence[float], n_points: int) -> list[float]:
    """Evenly sub-sample to at most ``n_points`` values (always keeps the last)."""
    if len(values) <= n_points:
        return list(values)
    step = max(len(values) // n_points, 1)
    sampled = list(values[::step])
    if sampled[-1] != values[-1]:
        sampled.append(values[-1])
    return sampled


def _stat_line(name: str, values: Sequence[float], n_points: int) -> str:
    if not values:
        return f"{name}: (no data)"
    trace = ", ".join(f"{v:.3f}" for v in _subsample(values, n_points))
    return f"{name}: [{trace}], Max: {max(values):.3f}, Mean: {sum(values)/len(values):.3f}, Min: {min(values):.3f}"


def format_component_lines(scalars: Scalars, *, prefix: str = REWARD_PREFIX, n_points: int = 10,
                           include_zero_oracle: bool = False) -> str:
    """One line per ``Episode_Reward/<term>`` scalar. Skips ``_oracle_*`` terms unless asked."""
    lines = []
    for tag in sorted(scalars):
        if not tag.startswith(prefix):
            continue
        term = tag[len(prefix):]
        if term.startswith("_oracle_") and not include_zero_oracle:
            continue
        lines.append(_stat_line(term, _values(scalars[tag]), n_points))
    return "\n".join(lines) if lines else "(no per-component reward data found)"


def format_global_lines(scalars: Scalars, *, tags: Sequence[str] = DEFAULT_GLOBAL_TAGS,
                        n_points: int = 10) -> str:
    """One line per global metric tag that is present."""
    lines = [_stat_line(tag, _values(scalars[tag]), n_points) for tag in tags if tag in scalars]
    return "\n".join(lines) if lines else "(no global metrics found)"
