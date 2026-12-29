"""treetomo: a small numerical benchmark for acoustic tree tomography.

Pipeline: make a synthetic trunk (geometry), simulate travel times (forward),
reconstruct a speed map with straight rays (inverse) or bent rays (bent),
and score the map against the known defect (scoring). theory holds the
analytic crossover contrast. All quantities are SI units.
"""
from .geometry import RADIUS, EXTENT, boundary, inside, defect_mask, speed, \
    direction_factor, specimen, sensor_positions, lattice
from .forward import graph_arrivals, straight_arrivals
from .inverse import METHODS, METHOD_LABELS, inverse_grid, chord_operator, \
    gradient, solve, reconstruct
from .scoring import evaluate
from .bent import reconstruct_bent, bent_operator
from .theory import detour_length, crossover_contrast

__version__ = "1.0.0"
