"""Unit tests for oracle-stdout fitness parsing against the real eval_recovery.py format."""

import pytest

from dr_forge.metrics.fitness import OracleParseError, parse_oracle_stdout

pytestmark = pytest.mark.unit

RECOVERY_REGEX = r"SUCCESS RATE \(stand\)\s*:\s*([\d.]+)%"

SUMMARY = """\
================ RECOVERY EVAL SUMMARY ================
  episodes=4  envs=512  total robot-episodes=2048
  SUCCESS RATE (stand) : 99.8%
  tall (h>=0.3m)     : 99.9%
  upright (>= 0.85)   : 99.8%
  settled              : 99.9%
  mean base height     : 0.357 m  (target 0.36)
======================================================
"""


def test_parses_recovery_success_rate():
    result = parse_oracle_stdout(SUMMARY, RECOVERY_REGEX)
    assert result.value == pytest.approx(99.8)
    assert "99.8%" in result.matched_text


def test_takes_last_match_when_multiple():
    text = "SUCCESS RATE (stand) : 10.0%\n...\nSUCCESS RATE (stand) : 88.5%\n"
    assert parse_oracle_stdout(text, RECOVERY_REGEX).value == pytest.approx(88.5)


def test_no_match_raises_loudly():
    with pytest.raises(OracleParseError):
        parse_oracle_stdout("training crashed, no summary here", RECOVERY_REGEX)
