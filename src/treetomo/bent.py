# >---------------------------------------------------------------------< #
# treetomo.bent: ray-bending (path-updating) reconstruction
# Esteban Denecken C.
# >---------------------------------------------------------------------< #
"""Iterative straight-to-bent ray inversion.

Iteration k:
    1. Trace first-arrival paths through the current speed map on a graph
       (a coarser grid than the forward model, to avoid an inverse crime).
    2. Build the path-length matrix A_k from those bent paths.
    3. Solve the same bounded, regularised least squares as the straight-ray inverse.
    4. Damp the update: q_k = (1 - w) q_{k-1} + w q_new.
Iteration 0 uses straight rays, so it equals the straight-ray method.
The inverse knows the trunk domain (or the circle) but not the defect.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra

from .geometry import RADIUS, EXTENT, inside, direction_factor, lattice
from .forward import OFFSETS
from .inverse import inverse_grid, chord_operator, solve


def _cell_lookup(xy, edges, index):
    """Inverse-cell index for points xy (-1 outside the inverse domain)."""
    n = len(edges)-1
    cell = edges[1]-edges[0]
    ix = np.clip(np.floor((xy[..., 0]-edges[0])/cell).astype(int), 0, n-1)
    iy = np.clip(np.floor((xy[..., 1]-edges[0])/cell).astype(int), 0, n-1)
    return index[iy, ix]


def _path_graph(q, edges, index, domain, strength, n):
    """Graph whose link weights are times through the current model q (normalised slowness)."""
    axis, xy = lattice(n)
    mask = inside(xy, domain) & (_cell_lookup(xy, edges, index) >= 0)
    ids = np.full(mask.shape, -1, dtype=int)
    ids[mask] = np.arange(mask.sum())
    step = axis[1]-axis[0]
    rows, cols, weights = [], [], []
    u = np.linspace(0, 1, 9)
    for dy, dx in OFFSETS:
        yy, xx = np.where(mask)
        y2, x2 = yy+dy, xx+dx
        keep = (y2 >= 0) & (y2 < n) & (x2 >= 0) & (x2 < n)
        yy, xx, y2, x2 = yy[keep], xx[keep], y2[keep], x2[keep]
        keep = mask[y2, x2]
        yy, xx, y2, x2 = yy[keep], xx[keep], y2[keep], x2[keep]
        start, end = xy[yy, xx], xy[y2, x2]
        samples = start[:, None, :] + u[None, :, None]*(end-start)[:, None, :]
        cells = _cell_lookup(samples, edges, index)
        keep = np.all(inside(samples, domain), axis=1) & np.all(cells >= 0, axis=1)
        samples, cells = samples[keep], cells[keep]
        factor = direction_factor(samples, np.arctan2(dy, dx), strength)
        cost = np.hypot(dx, dy)*step*np.mean(factor*q[cells], axis=1)   # time x c0
        i, j = ids[yy[keep], xx[keep]], ids[y2[keep], x2[keep]]
        rows.extend(i.tolist()+j.tolist())
        cols.extend(j.tolist()+i.tolist())
        weights.extend(cost.tolist()+cost.tolist())
    graph = sparse.csr_matrix((weights, (rows, cols)), shape=(mask.sum(), mask.sum()))
    return graph, xy[mask]


def bent_operator(q, points, pairs, edges, index, domain, strength, n=61, samples=16):
    """Path-length matrix A for first-arrival paths traced through model q.

    Returns (A, list of path polylines).
    """
    graph, nodes = _path_graph(q, edges, index, domain, strength, n)
    sources = np.argmin(np.linalg.norm(nodes[:, None, :]-points[None], axis=-1), axis=0)
    _, previous = dijkstra(graph, directed=False, indices=np.unique(sources), return_predecessors=True)
    row_of = {s: k for k, s in enumerate(np.unique(sources))}
    rows, cols, values, paths = [], [], [], []
    u = (np.arange(samples)+0.5)/samples
    for row, (i, j) in enumerate(pairs):
        a, b = sources[i], sources[j]
        route = [b]
        while route[-1] != a:
            route.append(previous[row_of[a], route[-1]])
            if route[-1] < 0:
                raise RuntimeError("Disconnected path graph")
        polyline = np.vstack([points[i], nodes[route[::-1]], points[j]])
        paths.append(polyline)
        for p, r in zip(polyline[:-1], polyline[1:]):
            delta = r-p
            length = np.linalg.norm(delta)
            if length == 0:
                continue
            xy = p+u[:, None]*delta
            cells = _cell_lookup(xy, edges, index)
            keep = cells >= 0
            weight = length/samples*direction_factor(xy[keep], np.arctan2(delta[1], delta[0]), strength)
            rows.extend([row]*int(keep.sum()))
            cols.extend(cells[keep].tolist())
            values.extend(weight.tolist())
    a = sparse.csr_matrix((values, (rows, cols)), shape=(len(pairs), int((index >= 0).sum())))
    a.sum_duplicates()
    return a, paths


def reconstruct_bent(case, times, measured, pairs, geometry, directional, strength,
                     n=18, lam=0.02, beta=0.002, iterations=6, damping=0.5, graph_n=61):
    """Ray-bending counterpart of inverse.reconstruct (same arguments and outputs).

    Also returns a history list of (iteration, residual_us).
    """
    edges, xy, mask, index = inverse_grid(case, geometry, n)
    domain = case if geometry else dict(case, shape="circle", rotation=0.0)
    points = measured.copy()
    if not geometry:
        angle = np.arctan2(points[:, 1], points[:, 0])
        points = 0.95*RADIUS*np.column_stack([np.cos(angle), np.sin(angle)])
    s = strength if directional else 0
    a = chord_operator(points, pairs, edges, index, s)
    velocity, residual = solve(a, times, index, case["c0"], lam, beta)
    q = case["c0"]/velocity
    history = [(0, residual)]
    for k in range(1, iterations+1):
        a, _ = bent_operator(q, points, pairs, edges, index, domain, s, n=graph_n)
        velocity, _ = solve(a, times, index, case["c0"], lam, beta)
        q = (1-damping)*q + damping*case["c0"]/velocity
        a, _ = bent_operator(q, points, pairs, edges, index, domain, s, n=graph_n)
        residual = float(np.sqrt(np.mean((a@q/case["c0"]-times)**2))*1e6)
        history.append((k, residual))
    image = np.full(mask.shape, np.nan)
    image[mask] = case["c0"]/q
    return image, xy, mask, residual, history
