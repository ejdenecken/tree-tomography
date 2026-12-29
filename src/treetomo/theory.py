# >---------------------------------------------------------------------< #
# treetomo.theory: when does a first arrival cross a slow disc?
# Esteban Denecken C.
# >---------------------------------------------------------------------< #
"""Analytic crossover contrast for a straight ray through the centre of a disc.

Two sensors face each other at distance d from the centre of a disc of radius r.
The direct path crosses the disc at speed rho*c0; the detour follows the two
tangent lines and the shorter arc around it at speed c0. The direct path is the
first arrival only when rho > rho_star(r/d).
"""
import numpy as np


def detour_length(r, d):
    """Tangent-arc-tangent path length around a disc of radius r, sensors at +-d."""
    return 2*np.sqrt(d*d-r*r) + r*(np.pi-2*np.arccos(r/d))


def crossover_contrast(r, d):
    """Speed ratio rho_star above which the straight path through the disc arrives first."""
    return 2*r/(detour_length(r, d)-2*d+2*r)
