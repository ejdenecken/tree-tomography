# >---------------------------------------------------------------------< #
# 04 Mechanism: first arrivals go around the defect
# Esteban Denecken C.
# >---------------------------------------------------------------------< #
"""
Shows why first-arrival maps miss strong defects: the fastest path goes around them, so an
inclusion and a cavity of the same size give identical data, and the delay is only a few percent.
Paper: Section 3.2 and Figure 3.
Run: python simulations/04-mechanism.py   (about 5 s)
"""
# >---------------------------------------------------------------------< #

# %% Paths
# Where this part writes: results/04-mechanism/ in the toolbox folder.
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
PART = "04-mechanism"
OUT = ROOT / "results" / PART
OUT.mkdir(parents=True, exist_ok=True)

# %% Numbers
# For four specimens: inclusion vs cavity times, delay vs healthy wood (first arrivals and straight
# rays), and the slowest cell each straight-ray map (G1A0) reaches.
# Out: numbers (table)
import numpy as np
import pandas as pd
from treetomo import specimen, graph_arrivals, straight_arrivals, reconstruct
RATIO = 0.4              # Inclusion speed / c0 (0.2 to 0.95)
rows = []
for shape in ("circle", "ellipse"):
    for location in ("central", "peripheral"):
        inclusion = specimen(shape, "decay", location, 101, ratio=RATIO)
        cavity, healthy = dict(inclusion, kind="cavity"), dict(inclusion, kind="healthy")
        t_inclusion, points, pairs = graph_arrivals(inclusion, 0.0)
        t_cavity, _, _ = graph_arrivals(cavity, 0.0)
        t_healthy, _, _ = graph_arrivals(healthy, 0.0)
        s_inclusion = straight_arrivals(inclusion, 0.0, points, pairs)
        s_healthy = straight_arrivals(healthy, 0.0, points, pairs)
        g_map = reconstruct(inclusion, t_inclusion, points, pairs, True, False, 0.0)[0]
        s_map = reconstruct(inclusion, s_inclusion, points, pairs, True, False, 0.0)[0]
        rows.append(dict(case=f"{shape} {location}",
                         inclusion_minus_cavity_us=float(np.abs(t_inclusion - t_cavity).max() * 1e6),
                         first_arrival_delay_pct=float(100 * (t_inclusion / t_healthy - 1).max()),
                         straight_ray_delay_pct=float(100 * (s_inclusion / s_healthy - 1).max()),
                         slowest_cell_first_arrival=float(np.nanmin(g_map) / inclusion["c0"]),
                         slowest_cell_straight_ray=float(np.nanmin(s_map) / inclusion["c0"])))
numbers = pd.DataFrame(rows).round(3)
numbers.to_csv(OUT / "mechanism.csv", index=False)

# %% Paths figure
# Straight rays the inverse assumes, and the fastest paths the data follow, for pairs whose
# straight line passes within 8 cm of the centre (Figure 3 of the paper).
# Out: mechanism.png
import matplotlib.pyplot as plt
from scipy.sparse.csgraph import dijkstra
from treetomo import RADIUS, sensor_positions
from treetomo.forward import build_graph
DISC_RADIUS = 0.06       # Illustrative disc radius (m) (0.02 to 0.12)
disc = specimen("circle", "decay", "central", 101, ratio=RATIO)
disc.update(defect_center=[0.0, 0.0], defect_radius=DISC_RADIUS)
graph, nodes = build_graph(disc, 0.0)
near = np.argmin(np.linalg.norm(nodes[:, None] - sensor_positions(disc, 12)[None], axis=-1), axis=0)
_, previous = dijkstra(graph, directed=False, indices=near, return_predecessors=True)
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
theta = np.linspace(0, 2 * np.pi, 400)
for ax, title in zip(axes, ("Straight rays (inverse assumption)", "First-arrival paths (data)")):
    ax.plot(RADIUS * np.cos(theta), RADIUS * np.sin(theta), color="0.6", lw=2)
    ax.fill(DISC_RADIUS * np.cos(theta), DISC_RADIUS * np.sin(theta), color="#f2b134", alpha=0.7)
    ax.scatter(*nodes[near].T, color="#1f77b4", zorder=3, s=25)
    ax.set(title=title, xlabel="x (m)", ylabel="y (m)", aspect="equal", xlim=(-0.25, 0.25), ylim=(-0.25, 0.25))
for a in range(12):
    for b in range(a + 1, 12):
        p, q = nodes[near[a]], nodes[near[b]]
        if abs((q - p)[0] * p[1] - (q - p)[1] * p[0]) / np.linalg.norm(q - p) > 0.08:
            continue
        axes[0].plot(*np.c_[p, q], color="#d62728", lw=1)
        node, route = near[b], [near[b]]
        while node != near[a]:
            node = previous[a, node]
            route.append(node)
        axes[1].plot(*nodes[route].T, color="#d62728", lw=1)
fig.tight_layout()
fig.savefig(OUT / "mechanism.png", dpi=150, facecolor="white")

# %% Show
# The numbers table.
print("\nInclusion vs cavity, delays and slowest cell")
print(numbers.to_string(index=False))
