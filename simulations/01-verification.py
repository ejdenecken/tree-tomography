# >---------------------------------------------------------------------< #
# 01 Verification: nine numerical checks
# Esteban Denecken C.
# >---------------------------------------------------------------------< #
"""
Checks the geometry, the forward model, the inverse and the scoring against exact answers.
Run it first, and again after any change to src/treetomo.
Run: python simulations/01-verification.py   (about 1 s)
"""
# >---------------------------------------------------------------------< #

# %% Paths
# Where this part writes: results/01-verification/ in the toolbox folder.
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
PART = "01-verification"
OUT = ROOT / "results" / PART
OUT.mkdir(parents=True, exist_ok=True)
checks = []

# %% Equal areas
# The three shapes must all have the area pi*R^2, so that shape changes and size does not.
import numpy as np
from treetomo import RADIUS, boundary
theta = np.linspace(0, 2 * np.pi, 20001)
for shape in ("circle", "ellipse", "lobed"):
    area = np.trapezoid(boundary(theta, shape) ** 2, theta) / 2
    error = abs(area / (np.pi * RADIUS ** 2) - 1)
    checks.append(dict(check=f"equal-area-{shape}", relative_error=float(error), passed=bool(error < 1e-5)))

# %% Healthy wood
# Without a defect, first-arrival times must equal straight distance / c0.
# The 16-neighbour stencil leaves a ~3 % bias that does not shrink with the grid.
from treetomo import specimen, graph_arrivals
case = specimen("circle", "healthy", "central", 101)
for n in (61, 101):
    times, points, pairs = graph_arrivals(case, 0, n=n)
    exact = np.array([np.linalg.norm(points[j] - points[i]) / case["c0"] for i, j in pairs])
    error = float(np.max(abs(times / exact - 1)))
    checks.append(dict(check=f"healthy-graph-{n}", relative_error=error,
                       passed=bool(error < 0.04 and np.all(times >= exact * (1 - 1e-10)))))

# %% Cavity detour
# Around a central circular cavity the fastest path is tangent-arc-tangent, known exactly.
from treetomo import detour_length
cavity = dict(case, kind="cavity", c0=1500., defect_center=[0., 0.], defect_radius=0.055)
d, r = 0.18, cavity["defect_radius"]
for n in (81, 121):
    times, actual, _ = graph_arrivals(cavity, 0, n=n, points=[[-d, 0], [d, 0]])
    da, db = np.linalg.norm(actual, axis=1)
    reference = (np.sqrt(da * da - r * r) + np.sqrt(db * db - r * r)
                 + r * (np.pi - np.arccos(r / da) - np.arccos(r / db))) / cavity["c0"]
    error = float(abs(times[0] / reference - 1))
    checks.append(dict(check=f"cavity-detour-{n}", relative_error=error, passed=bool(error < 0.06)))

# %% Inverse and scoring
# A constant field must be recovered exactly from its own straight-ray data, and the
# scoring must treat healthy and missed cases correctly.
from treetomo import inverse_grid, chord_operator, solve, evaluate
times, points, pairs = graph_arrivals(case, 0, n=81)
edges, xy, mask, index = inverse_grid(case, True, 18)
a = chord_operator(points, pairs, edges, index, 0)
velocity, residual = solve(a, a @ np.ones(a.shape[1]) / case["c0"], index, case["c0"])
error = float(np.max(abs(velocity / case["c0"] - 1)))
checks.append(dict(check="constant-inverse", relative_error=error, passed=bool(error < 1e-4 and residual < 1e-3)))
image = np.full(mask.shape, np.nan)
image[mask] = case["c0"]
healthy_score = evaluate(image, case)
missed_score = evaluate(image, dict(case, kind="decay", defect_center=[0., 0.], defect_radius=0.05))
ok = (healthy_score["iou"] is None and healthy_score["false_positive_pct"] == 0
      and missed_score["iou"] == 0 and missed_score["sensitivity"] == 0 and missed_score["area_bias_pp"] < 0)
checks.append(dict(check="healthy-and-missed-defect-scoring", relative_error=0.0, passed=bool(ok)))

# %% Report
# All checks in one table; the part fails loudly if any check fails.
import json
import pandas as pd
report = pd.DataFrame(checks)
(OUT / "verification.json").write_text(json.dumps(checks, indent=1))
print("\nVerification")
print(report.to_string(index=False))
assert report.passed.all(), report[~report.passed]
print(f"All {len(report)} checks passed.")
