# >---------------------------------------------------------------------< #
# 00 Quickstart: one trunk, end to end
# Esteban Denecken C.
# >---------------------------------------------------------------------< #
"""
Simulates one synthetic trunk, reconstructs it with the four straight-ray methods and
the ray-bending inverse, and scores each map. Change the controls and rerun.
Run: python simulations/00-quickstart.py   (about 5 s)
"""
# >---------------------------------------------------------------------< #

# %% Paths
# Where this part writes: results/00-quickstart/ in the toolbox folder.
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
PART = "00-quickstart"
OUT = ROOT / "results" / PART
OUT.mkdir(parents=True, exist_ok=True)

# %% Specimen
# A synthetic cross-section: shape, defect type and place, random seed, defect speed.
# Out: case (dict with c0, defect centre and radius)
import numpy as np
from treetomo import specimen
SHAPE = "ellipse"        # Trunk shape: circle | ellipse | lobed
KIND = "decay"           # Defect: healthy | cavity | decay
LOCATION = "peripheral"  # Defect position: central | peripheral
SEED = 101               # Seed (1 to 9999)
RATIO = 0.4              # Inclusion speed / c0 (0.2 to 0.95)
case = specimen(SHAPE, KIND, LOCATION, SEED, ratio=RATIO)
print(f"c0 = {case['c0']:.0f} m/s, defect radius = {1000*case['defect_radius']:.0f} mm")

# %% Measurements
# First arrivals (fastest paths, may bend around the defect) and, for convex trunks
# without a cavity, straight-ray times along the sensor-to-sensor lines.
# In: case   Out: first, straight (s), sensors (m), pairs
from treetomo import graph_arrivals, straight_arrivals
STRENGTH = 0.15          # Directional strength a (0 to 0.3)
first, sensors, pairs = graph_arrivals(case, STRENGTH)
straight = None
if KIND != "cavity" and SHAPE != "lobed":
    straight = straight_arrivals(case, STRENGTH, sensors, pairs)
print(f"{len(pairs)} sensor pairs; first arrivals {1e6*first.min():.0f}-{1e6*first.max():.0f} us")

# %% Reconstruction
# Four straight-ray methods (G = true geometry, A = directional law) and the ray-bending inverse.
# In: first, straight, sensors, pairs   Out: maps (dict name -> speed image), scores (table)
import pandas as pd
from treetomo import METHODS, reconstruct, reconstruct_bent, evaluate
THRESHOLD = 0.5          # Defect threshold (x c0) (0.3 to 0.95)
maps, rows = {}, []
data_sets = [("first arrivals", first)] + ([("straight rays", straight)] if straight is not None else [])
for data_name, times in data_sets:
    for method in METHODS:
        image, xy, _, residual, _ = reconstruct(case, times, sensors, pairs, method[1] == "1", method[3] == "1", STRENGTH)
        maps[f"{data_name} {method}"] = image
        rows.append(dict(data=data_name, inverse="straight", method=method, residual_us=residual, **evaluate(image, case, THRESHOLD)))
image, xy, _, residual, _ = reconstruct_bent(case, first, sensors, pairs, True, False, STRENGTH)
maps["first arrivals bent G1A0"] = image
rows.append(dict(data="first arrivals", inverse="bent", method="G1A0", residual_us=residual, **evaluate(image, case, THRESHOLD)))
scores = pd.DataFrame(rows)[["data", "inverse", "method", "iou", "absolute_area_error_pp", "residual_us"]]
scores.to_csv(OUT / "scores.csv", index=False)

# %% Show
# Truth and every map on the same speed scale, and the score table.
# In: case, maps, scores
import matplotlib.pyplot as plt
from treetomo import EXTENT, lattice, speed, inside
_, fine = lattice(161)
truth = speed(fine, case) / case["c0"]
truth[~inside(fine, case)] = np.nan
if KIND == "cavity":
    from treetomo import defect_mask
    truth[defect_mask(fine, case)] = 0.2
panels = [("Truth", truth)] + [(name, m / case["c0"]) for name, m in maps.items()]
columns = 5
rows_n = int(np.ceil(len(panels) / columns))
fig, axes = plt.subplots(rows_n, columns, figsize=(3.2 * columns, 3.2 * rows_n), squeeze=False)
for ax in axes.flat:
    ax.axis("off")
for ax, (name, picture) in zip(axes.flat, panels):
    im = ax.imshow(picture, origin="lower", extent=(-EXTENT, EXTENT) * 2, vmin=0.2, vmax=1.4, cmap="viridis")
    ax.set_title(name, fontsize=9)
fig.colorbar(im, ax=axes, shrink=0.7, label="speed / c0")
fig.savefig(OUT / "quickstart.png", dpi=120)
print("\nScores")
print(scores.round(3).to_string(index=False))
