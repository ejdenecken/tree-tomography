# >---------------------------------------------------------------------< #
# treetomo.forward: simulated travel times
# Esteban Denecken C.
# >---------------------------------------------------------------------< #
"""Two forward models.

graph_arrivals     first arrivals (fastest paths) on a 16-neighbour grid graph;
                   paths may bend around slow regions and cannot cross a cavity.
straight_arrivals  slowness integrated along straight sensor-to-sensor lines;
                   matches the inverse's assumption and serves as a control.
"""
from itertools import combinations

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra

from .geometry import inside, defect_mask, speed, direction_factor, sensor_positions, lattice

# Neighbour offsets (dy, dx); with their reverses they give 16 neighbours per node.
OFFSETS = ((0, 1), (1, 0), (1, 1), (1, -1), (1, 2), (2, 1), (1, -2), (2, -1))


def build_graph(case, strength, n=81):
    """Weighted graph of wood nodes; edge weight = travel time along the link.

    Returns (graph, nodes) where nodes are the (x, y) coordinates of graph vertices.
    """
    axis, xy = lattice(n)
    mask = inside(xy, case)
    if case["kind"] == "cavity":
        mask &= ~defect_mask(xy, case)
    ids = np.full(mask.shape, -1, dtype=int)
    ids[mask] = np.arange(mask.sum())
    rows, cols, weights = [], [], []
    step = axis[1]-axis[0]
    for dy, dx in OFFSETS:
        # Pairs of wood nodes separated by (dy, dx).
        yy, xx = np.where(mask)
        y2, x2 = yy+dy, xx+dx
        keep = (y2 >= 0) & (y2 < n) & (x2 >= 0) & (x2 < n)
        yy, xx, y2, x2 = yy[keep], xx[keep], y2[keep], x2[keep]
        keep = mask[y2, x2]
        yy, xx, y2, x2 = yy[keep], xx[keep], y2[keep], x2[keep]
        # Reject links whose nine sample points leave the wood or enter a cavity.
        start, end = xy[yy, xx], xy[y2, x2]
        u = np.linspace(0, 1, 9)
        samples = start[:, None, :] + u[None, :, None]*(end-start)[:, None, :]
        keep = np.all(inside(samples, case), axis=1)
        if case["kind"] == "cavity":
            keep &= ~np.any(defect_mask(samples, case), axis=1)
        samples = samples[keep]
        i, j = ids[yy[keep], xx[keep]], ids[y2[keep], x2[keep]]
        # Link time = length x mean directional slowness along the link.
        factor = direction_factor(samples, np.arctan2(dy, dx), strength)
        cost = np.hypot(dx, dy)*step*np.mean(factor/speed(samples, case), axis=1)
        rows.extend(i.tolist()+j.tolist())
        cols.extend(j.tolist()+i.tolist())
        weights.extend(cost.tolist()+cost.tolist())
    graph = sparse.csr_matrix((weights, (rows, cols)), shape=(mask.sum(), mask.sum()))
    return graph, xy[mask]


def graph_arrivals(case, strength, count=12, n=81, points=None):
    """First-arrival times for every sensor pair.

    Sensors (default: sensor_positions) are snapped to the nearest graph node.
    Returns (times in s, snapped sensor positions, list of (i, j) pairs).
    """
    graph, nodes = build_graph(case, strength, n)
    nominal = sensor_positions(case, count) if points is None else np.asarray(points)
    nearest = np.argmin(np.linalg.norm(nodes[:, None, :]-nominal[None, :, :], axis=-1), axis=0)
    actual = nodes[nearest]
    pairs = list(combinations(range(len(actual)), 2))
    distances = dijkstra(graph, directed=False, indices=nearest)
    times = np.array([distances[i, nearest[j]] for i, j in pairs])
    if not np.all(np.isfinite(times)):
        raise RuntimeError("Disconnected forward graph or nonfinite arrival")
    return times, actual, pairs


def straight_arrivals(case, strength, points, pairs, samples=4096):
    """Travel times along straight lines (midpoint rule). Convex, cavity-free cases only."""
    if case["kind"] == "cavity" or case["shape"] == "lobed":
        raise ValueError("Straight controls require convex wood and non-cavity inclusions")
    u = (np.arange(samples)+0.5)/samples
    result = []
    for i, j in pairs:
        delta = points[j]-points[i]
        xy = points[i]+u[:, None]*delta
        factor = direction_factor(xy, np.arctan2(delta[1], delta[0]), strength)
        result.append(np.linalg.norm(delta)*np.mean(factor/speed(xy, case)))
    return np.array(result)
