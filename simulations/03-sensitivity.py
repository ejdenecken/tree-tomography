# >---------------------------------------------------------------------< #
# 03 Sensitivity: inverse grid, smoothing and forward grid
# Esteban Denecken C.
# >---------------------------------------------------------------------< #
"""
Four central-defect specimens (circle, lobed x cavity, inclusion), three inverse grids, three
smoothing weights and four methods: 144 fits. Also compares forward grids of 61, 81 and 121 nodes.
Paper: Section 3.6 and Figure 8.
Run: python simulations/03-sensitivity.py   (about 10 s)
"""
# >---------------------------------------------------------------------< #

# %% Paths
# Where this part writes: results/03-sensitivity/ in the toolbox folder.
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
PART = "03-sensitivity"
OUT = ROOT / "results" / PART
OUT.mkdir(parents=True, exist_ok=True)

# %% Grid and smoothing sweep
# Same noisy first-arrival data, reconstructed on every grid x lambda x method.
# Out: frame, forward
import itertools
import numpy as np
import pandas as pd
from treetomo import METHODS, specimen, graph_arrivals, reconstruct, evaluate
INVERSE_N = [14, 18, 26]
LAMBDAS = [0.005, 0.02, 0.08]
FORWARD_N = [61, 81, 121]
rows, forward_rows = [], []
for shape, kind in itertools.product(("circle", "lobed"), ("cavity", "decay")):
    case = specimen(shape, kind, "central", 101)
    base, actual, pairs = graph_arrivals(case, 0.15, n=81)
    rng = np.random.default_rng(10101)
    measured = actual + rng.normal(0, 0.003, actual.shape)
    observed = base + rng.normal(0, 2e-6, base.shape)
    for n, lam, method in itertools.product(INVERSE_N, LAMBDAS, METHODS):
        image, _, _, residual, _ = reconstruct(case, observed, measured, pairs, method[1] == "1",
                                               method[3] == "1", 0.15, n=n, lam=lam, beta=0.002)
        for threshold in (0.5, 0.9):
            rows.append(dict(shape=shape, kind=kind, method=method, inverse_n=n, lam=lam, threshold=threshold,
                             residual_us=residual, **evaluate(image, case, threshold)))
    # The same requested sensor positions on coarser and finer forward grids.
    for n in FORWARD_N:
        times, snapped, _ = graph_arrivals(case, 0.15, n=n, points=actual)
        forward_rows.append(dict(shape=shape, kind=kind, forward_n=n,
                                 time_rmse_difference_us=float(np.sqrt(np.mean((times - base) ** 2)) * 1e6),
                                 maximum_snap_m=float(np.max(np.linalg.norm(snapped - actual, axis=1)))))
frame = pd.DataFrame(rows)
forward = pd.DataFrame(forward_rows)

# %% Save and show
# sensitivity.csv, forward-grid.csv, and the mean IoU and residual per grid and lambda.
frame.to_csv(OUT / "sensitivity.csv", index=False)
forward.to_csv(OUT / "forward-grid.csv", index=False)
table = frame.pivot_table(index=["inverse_n", "lam"], columns="threshold", values=["iou", "residual_us"],
                          aggfunc="mean").round(3)
table.columns = [f"{a} at {b}" for a, b in table.columns]
table = table.reset_index()
print("\nIoU and residual by grid and lambda")
print(table.to_string(index=False))
