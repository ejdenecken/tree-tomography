"""Fast checks of the toolbox (about 10 s). Run: pytest"""
import runpy
from pathlib import Path

import numpy as np
import pytest

import treetomo as tt

ROOT = Path(__file__).resolve().parents[1]


def test_verification_script_passes():
    """The nine numerical checks of simulations/01-verification.py (it asserts on failure)."""
    runpy.run_path(str(ROOT / "simulations" / "01-verification.py"), run_name="__main__")


@pytest.mark.parametrize("shape", ["circle", "ellipse", "lobed"])
def test_specimen_is_reproducible(shape):
    a = tt.specimen(shape, "decay", "peripheral", 101)
    b = tt.specimen(shape, "decay", "peripheral", 101)
    assert a == b and a["ratio"] == tt.geometry.DECAY_FACTOR


def test_cavity_and_slow_inclusion_give_identical_first_arrivals():
    """The paper's central finding: first arrivals go around a 0.4 c0 inclusion."""
    cavity = tt.specimen("circle", "cavity", "central", 101)
    inclusion = tt.specimen("circle", "decay", "central", 101, ratio=0.4)
    t_cavity, _, _ = tt.graph_arrivals(cavity, 0.0, n=61)
    t_inclusion, _, _ = tt.graph_arrivals(inclusion, 0.0, n=61)
    assert np.allclose(t_cavity, t_inclusion, rtol=0, atol=1e-12)


def test_crossover_contrast():
    assert tt.crossover_contrast(0.25, 1.0) == pytest.approx(0.89, abs=0.01)
    assert tt.crossover_contrast(0.05, 1.0) > tt.crossover_contrast(0.5, 1.0)
