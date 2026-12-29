# >---------------------------------------------------------------------< #
# 06 Bent rays (paper R3): does ray bending recover the defect?
# Esteban Denecken C.
# >---------------------------------------------------------------------< #
"""
The same first-arrival data inverted with straight rays and with the iterative ray-bending
inverse. Cavity, inclusions at 0.4, 0.8 and 0.9 x c0, and healthy controls; three shapes, both
positions, four seeds, a = 0.15, noiseless and noisy; methods G1A0 and G1A1 (864 fits).
Paper: Section 3.3, Section 3.4 and Figure 5.
Run: python simulations/06-bent-rays.py   (about 7 min; QUICK about 30 s)
"""
# >---------------------------------------------------------------------< #

# %% Paths
# Where this part writes: results/06-bent-rays/ in the toolbox folder.
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
PART = "06-bent-rays"
OUT = ROOT / "results" / PART
OUT.mkdir(parents=True, exist_ok=True)

# %% Design
# QUICK keeps seed 101 only (written to data/06-bent-rays/quick/). The bent inverse retraces paths on a
# coarser graph than the forward model, ITERATIONS times, damping each update.
import itertools
QUICK = False            # Quick run: True or False
ITERATIONS = 6           # Bending iterations (1 to 15)
DAMPING = 0.5            # Update damping (0.1 to 1)
GRAPH_N = 61             # Path graph (nodes per side) (31 to 101)
DEFECTS = [("cavity", 0.4), ("decay", 0.4), ("decay", 0.8), ("decay", 0.9), ("healthy", 0.4)]
SEEDS = [101] if QUICK else [101, 202, 303, 404]
bank = [b for b in itertools.product(("circle", "ellipse", "lobed"), DEFECTS, ("central", "peripheral"), SEEDS)
        if not (b[1][0] == "healthy" and b[2] == "peripheral")]
DEST = OUT / "quick" if QUICK else OUT
DEST.mkdir(parents=True, exist_ok=True)

# %% Simulate and reconstruct
# Straight and bent inversion of each data set; location error = distance from the centroid of
# the four slowest cells to the defect centre.
# Out: frame
import numpy as np
import pandas as pd
from treetomo import specimen, graph_arrivals, reconstruct, reconstruct_bent, evaluate
STRENGTH = 0.15


def location_error(image, xy, case, cells=4):
    order = np.argsort(np.nan_to_num(image, nan=np.inf).ravel())[:cells]
    return float(np.linalg.norm(xy.reshape(-1, 2)[order].mean(axis=0) - np.asarray(case["defect_center"])))


rows = []
for shape, (kind, ratio), location, seed in bank:
    case = specimen(shape, kind, location, seed, ratio=ratio)
    first, points, pairs = graph_arrivals(case, STRENGTH)
    label = kind if kind != "decay" else f"inclusion {ratio}"
    for error_index, (coordinate_sd, timing_sd) in enumerate([(0.0, 0.0), (0.003, 2e-6)]):
        rng = np.random.default_rng(seed + 10000 * error_index)
        measured = points + rng.normal(0, coordinate_sd, points.shape)
        observed = first + rng.normal(0, timing_sd, first.shape)
        for method, inverse in itertools.product(("G1A0", "G1A1"), ("straight", "bent")):
            directional = method[3] == "1"
            if inverse == "straight":
                image, xy, _, residual, _ = reconstruct(case, observed, measured, pairs, True, directional, STRENGTH)
            else:
                image, xy, _, residual, _ = reconstruct_bent(case, observed, measured, pairs, True, directional,
                                                             STRENGTH, iterations=ITERATIONS, damping=DAMPING,
                                                             graph_n=GRAPH_N)
            where = 1000 * location_error(image, xy, case) if kind != "healthy" else np.nan
            for threshold in (0.5, 0.8, 0.9):
                rows.append(dict(shape=shape, defect=label, location=location, seed=seed, error=error_index,
                                 method=method, inverse=inverse, threshold=threshold, residual_us=residual,
                                 location_error_mm=where, min_speed_ratio=float(np.nanmin(image) / case["c0"]),
                                 **evaluate(image, case, threshold)))
frame = pd.DataFrame(rows)

# %% Save and show
# bent.csv; IoU at 0.9, location error and residual per defect and inverse, and healthy false positives.
frame.to_csv(DEST / "bent.csv", index=False)
at = frame[frame.threshold == 0.9]
summary = at.pivot_table(index="defect", columns="inverse",
                         values=["iou", "location_error_mm", "residual_us", "false_positive_pct"],
                         aggfunc="mean").round(3)
summary.columns = [f"{a} ({b})" for a, b in summary.columns]
summary = summary.reset_index()
print("\nStraight vs bent rays, threshold 0.9")
print(summary.to_string(index=False))
