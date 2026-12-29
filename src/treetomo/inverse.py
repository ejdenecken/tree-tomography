# >---------------------------------------------------------------------< #
# treetomo.inverse: straight-ray reconstruction
# Esteban Denecken C.
# >---------------------------------------------------------------------< #
"""Straight-ray travel-time inversion on a coarse cell grid.

Unknown: normalised slowness q = c0/c per cell. Solve
    min ||A q - c0 t||^2 + lam^2 ||D q||^2 + beta^2 ||q - 1||^2,  0.6 <= q <= 5
where A holds (directionally weighted) ray lengths per cell and D is the
difference between neighbouring cells. Rays are never bent.

Methods (G = geometry, A = anisotropy; 0 = not given, 1 = given exactly):
    G0A0  circle, isotropic        G1A0  true contour, isotropic
    G0A1  circle, directional      G1A1  true contour, directional
"""
import numpy as np
from scipy import sparse
from scipy.optimize import lsq_linear

from .geometry import RADIUS, EXTENT, inside, direction_factor

METHODS = ("G0A0", "G1A0", "G0A1", "G1A1")
METHOD_LABELS = ("Circle / isotropic", "Contour / isotropic",
                 "Circle / directional", "Contour / directional")


def inverse_grid(case, geometry, n):
    """n x n cells; with geometry=False the trunk is assumed to be the equal-area circle."""
    edges = np.linspace(-EXTENT, EXTENT, n+1)
    centers = (edges[:-1]+edges[1:])/2
    x, y = np.meshgrid(centers, centers)
    xy = np.stack([x, y], axis=-1)
    model_case = case if geometry else dict(case, shape="circle", rotation=0.0)
    mask = inside(xy, model_case)
    index = np.full(mask.shape, -1, dtype=int)
    index[mask] = np.arange(mask.sum())
    return edges, xy, mask, index


def chord_operator(points, pairs, edges, index, strength, samples=512):
    """Sparse matrix A: row = sensor pair, column = wood cell, value = weighted length in cell."""
    rows, cols, values = [], [], []
    n = len(edges)-1
    u = (np.arange(samples)+0.5)/samples
    cell = edges[1]-edges[0]
    for row, (i, j) in enumerate(pairs):
        delta = points[j]-points[i]
        xy = points[i]+u[:, None]*delta
        ix = np.floor((xy[:, 0]-edges[0])/cell).astype(int)
        iy = np.floor((xy[:, 1]-edges[0])/cell).astype(int)
        valid = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
        ix, iy, selected = ix[valid], iy[valid], xy[valid]
        ids = index[iy, ix]
        keep = ids >= 0
        ids, selected = ids[keep], selected[keep]
        weight = np.linalg.norm(delta)/samples*direction_factor(
            selected, np.arctan2(delta[1], delta[0]), strength)
        rows.extend([row]*len(ids))
        cols.extend(ids.tolist())
        values.extend(weight.tolist())
    return sparse.csr_matrix((values, (rows, cols)), shape=(len(pairs), int((index >= 0).sum())))


def gradient(index):
    """First-difference matrix D between horizontally and vertically adjacent wood cells."""
    rows, cols, values = [], [], []
    for y, x in zip(*np.where(index >= 0)):
        for dy, dx in ((0, 1), (1, 0)):
            yy, xx = y+dy, x+dx
            if yy < index.shape[0] and xx < index.shape[1] and index[yy, xx] >= 0:
                row = len(rows)//2
                rows.extend([row, row])
                cols.extend([index[y, x], index[yy, xx]])
                values.extend([1., -1.])
    return sparse.csr_matrix((values, (rows, cols)), shape=(len(rows)//2, int((index >= 0).sum())))


def solve(a, times, index, c0, lam=0.02, beta=0.002):
    """Bounded regularised least squares. Returns (cell speeds in m/s, residual RMSE in us)."""
    d = gradient(index)
    system = sparse.vstack([a, lam*d, beta*sparse.eye(a.shape[1])], format="csr")
    rhs = np.r_[c0*times, np.zeros(d.shape[0]), np.full(a.shape[1], beta)]
    fit = lsq_linear(system, rhs, bounds=(0.6, 5.0), tol=1e-7,
                     lsmr_tol=1e-8, max_iter=120)
    if not fit.success:
        raise RuntimeError(f"Inverse did not converge: {fit.message}")
    residual = float(np.sqrt(np.mean((a@fit.x/c0-times)**2))*1e6)
    return c0/fit.x, residual


def reconstruct(case, times, measured, pairs, geometry, directional, strength,
                n=18, lam=0.02, beta=0.002):
    """Reconstruct a speed image from measured times and sensor positions.

    geometry=False projects the sensors onto the circle 0.95*RADIUS and uses a
    circular domain; directional=False ignores the anisotropy strength.
    Returns (image n x n with NaN outside, cell centres, mask, residual us, % uncovered cells).
    """
    edges, xy, mask, index = inverse_grid(case, geometry, n)
    points = measured.copy()
    if not geometry:
        angle = np.arctan2(points[:, 1], points[:, 0])
        points = 0.95*RADIUS*np.column_stack([np.cos(angle), np.sin(angle)])
    a = chord_operator(points, pairs, edges, index, strength if directional else 0)
    velocity, residual = solve(a, times, index, case["c0"], lam, beta)
    image = np.full(mask.shape, np.nan)
    image[mask] = velocity
    uncovered = float(np.mean(np.asarray(a.sum(axis=0)).ravel() == 0)*100)
    return image, xy, mask, residual, uncovered
