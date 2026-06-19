"""Unit tests for RAPP feasible-window computation, including the non-contiguity guard."""

import pytest

from dr_forge.rapp.window import compute_window

pytestmark = pytest.mark.unit


def test_contiguous_window():
    grid = [0.0, 0.1, 0.5, 1.0, 5.0, 10.0]
    success = [10.0, 80.0, 95.0, 90.0, 60.0, 20.0]  # feasible at idx 1..4
    w = compute_window("friction", grid, success, threshold=50.0)
    assert w.any_feasible
    assert (w.lo, w.hi) == (0.1, 5.0)
    assert w.contiguous
    assert (w.contiguous_lo, w.contiguous_hi) == (0.1, 5.0)


def test_non_contiguous_flagged_and_largest_run_chosen():
    grid = [0.0, 0.1, 1.0, 5.0, 10.0]
    success = [90.0, 90.0, 10.0, 90.0, 90.0]  # feasible at 0,1 and 3,4 -> gap at idx2
    w = compute_window("p", grid, success, threshold=50.0)
    assert (w.lo, w.hi) == (0.0, 10.0)  # raw min/max spans the gap
    assert w.contiguous is False
    # two runs of length 2; largest_true_run returns the FIRST of equal length
    assert (w.contiguous_lo, w.contiguous_hi) == (0.0, 0.1)
    assert "NON-CONTIGUOUS" in w.notes


def test_no_feasible_value():
    w = compute_window("p", [0.0, 1.0, 2.0], [1.0, 2.0, 3.0], threshold=50.0)
    assert w.any_feasible is False
    assert w.lo is None and w.hi is None


def test_lower_is_better_direction():
    # e.g. a "tracking error" oracle where lower is better
    grid = [0.0, 1.0, 2.0, 3.0]
    err = [0.2, 0.4, 5.0, 9.0]  # feasible (<= 1.0) at idx 0,1
    w = compute_window("p", grid, err, threshold=1.0, higher_is_better=False)
    assert (w.lo, w.hi) == (0.0, 1.0)
    assert w.contiguous


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        compute_window("p", [0.0, 1.0], [1.0], threshold=1.0)
