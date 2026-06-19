"""Parse a fitness scalar out of an oracle eval script's stdout.

The EVAL_SCRIPT oracle convention: the eval script prints exactly one line matching
``OracleSpec.stdout_regex`` whose single capture group is a float. We fail LOUDLY (raise) on
no match rather than silently returning 0 -- a missed match is almost always a real breakage
(script crashed, output format drifted) that must surface, not be averaged into the loop.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class FitnessResult:
    """A parsed fitness value plus provenance for the audit trail."""

    value: float
    """The fitness scalar in the oracle's own units (e.g. percent for recovery)."""
    matched_text: str
    """The exact substring the regex matched (for logging)."""
    higher_is_better: bool = True


class OracleParseError(RuntimeError):
    """Raised when the oracle regex finds no match in stdout."""


def parse_oracle_stdout(stdout: str, stdout_regex: str, *, higher_is_better: bool = True) -> FitnessResult:
    """Extract the fitness float from ``stdout`` using ``stdout_regex`` (one capture group).

    Uses the LAST match if several lines match (the final summary line wins over progress lines).
    """
    matches = list(re.finditer(stdout_regex, stdout))
    if not matches:
        tail = "\n".join(stdout.strip().splitlines()[-20:])
        raise OracleParseError(
            f"Oracle regex {stdout_regex!r} found no match in stdout. Last 20 lines:\n{tail}"
        )
    last = matches[-1]
    try:
        value = float(last.group(1))
    except (IndexError, ValueError) as exc:  # pragma: no cover - surfaced clearly
        raise OracleParseError(f"Regex matched but capture group is not a float: {last.group(0)!r}") from exc
    return FitnessResult(value=value, matched_text=last.group(0).strip(), higher_is_better=higher_is_better)
