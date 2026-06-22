"""Unit tests for DR range validation + EventEdit building."""

import pytest

from dr_forge.dr.apply import menu_params, validate_and_build
from dr_forge.rapp.window import compute_window
from dr_forge.spec import get_spec

pytestmark = pytest.mark.unit

SPEC = get_spec("recovery_ayg")
PARAMS = menu_params(SPEC.params)


def _win(name, lo, hi, grid, success):
    return compute_window(name, grid, success, threshold=50.0)


def test_in_window_range_kept():
    wins = {"friction": _win("friction", None, None, [0.0, 0.5, 1.0, 5.0], [10, 90, 90, 90])}
    cfg = validate_and_build({"randomize": [{"param": "friction", "lo": 0.6, "hi": 3.0}]}, wins, PARAMS)
    assert len(cfg.edits) == 1 and not cfg.choices[0].clamped
    assert cfg.choices[0].lo == 0.6 and cfg.choices[0].hi == 3.0


def test_out_of_window_is_clamped():
    wins = {"friction": _win("friction", None, None, [0.0, 0.5, 1.0, 5.0], [10, 90, 90, 90])}  # feasible [0.5,5.0]
    cfg = validate_and_build({"randomize": [{"param": "friction", "lo": 0.0, "hi": 9.0}]}, wins, PARAMS)
    c = cfg.choices[0]
    assert c.clamped and c.lo == 0.5 and c.hi == 5.0


def test_fully_outside_window_rejected():
    wins = {"friction": _win("friction", None, None, [0.0, 0.5, 1.0], [90, 90, 90])}  # feasible [0,1]
    cfg = validate_and_build({"randomize": [{"param": "friction", "lo": 5.0, "hi": 9.0}]}, wins, PARAMS)
    assert not cfg.edits and cfg.rejected and "outside" in cfg.rejected[0]


def test_unknown_param_rejected():
    cfg = validate_and_build({"randomize": [{"param": "nope", "lo": 0, "hi": 1}]}, {}, PARAMS)
    assert not cfg.edits and "unknown" in cfg.rejected[0]


def test_non_contiguous_clamps_to_largest_run():
    # feasible at 0,0.5 and 5 (gap at 1) -> largest contiguous run is [0,0.5]
    w = _win("friction", None, None, [0.0, 0.5, 1.0, 5.0], [90, 90, 10, 90])
    assert not w.contiguous
    cfg = validate_and_build({"randomize": [{"param": "friction", "lo": 0.0, "hi": 5.0}]}, {"friction": w}, PARAMS)
    c = cfg.choices[0]
    assert c.clamped and c.lo == 0.0 and c.hi == 0.5


def test_lo_hi_swapped_is_normalized():
    wins = {"added_base_mass": _win("added_base_mass", None, None, [-3, 0, 3], [90, 90, 90])}
    cfg = validate_and_build({"randomize": [{"param": "added_base_mass", "lo": 3.0, "hi": -3.0}]}, wins, PARAMS)
    assert cfg.choices[0].lo == -3.0 and cfg.choices[0].hi == 3.0
