# >---------------------------------------------------------------------< #
# 05 Contrast sweep (paper R2): when do first arrivals cross the defect?
# Esteban Denecken C.
# >---------------------------------------------------------------------< #
"""
Inclusions from 0.3 to 0.95 x c0 in circle and ellipse trunks, central and peripheral, four seeds,
noiseless and noisy, isotropic. Each data set is inverted with G1A0 from first-arrival and from
straight-ray data (576 fits), and compared with the analytic crossover contrast.
Paper: Section 2.3, Section 3.2 and Figure 4.
Run: python simulations/05-contrast-sweep.py   (about 30 s)
"""
# >---------------------------------------------------------------------< #

# %% Paths
# Where this part writes: results/05-contrast-sweep/ in the toolbox folder.
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
PART = "05-contrast-sweep"
OUT = ROOT / "results" / PART
OUT.mkdir(parents=True, exist_ok=True)

# %% Analytic crossover
# For a diametral path through a disc of radius r with sensors at distance d, the direct path
# arrives first only when the inclusion is faster than rho_star(r/d).
# Out: theory (table)
import numpy as np
import pandas as pd
from treetomo import crossover_contrast
R_OVER_D = 0.25          # Defect radius / sensor distance (0.05 to 0.9)
theory = pd.DataFrame(dict(r_over_d=np.round(np.arange(0.05, 0.95, 0.05), 2)))
theory["rho_star"] = crossover_contrast(theory.r_over_d, 1.0).round(3)
print(f"rho_star at r/d = {R_OVER_D}: {crossover_contrast(R_OVER_D, 1.0):.3f}")

# %% Sweep
# Same specimen at every contrast; counts the sensor pairs whose first arrival crosses the
# inclusion (times differ from the cavity's) and the largest delay vs healthy wood.
# Out: frame
import itertools
from treetomo import specimen, graph_arrivals, straight_arrivals, reconstruct, evaluate
RATIOS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]
ERRORS = [(0.0, 0.0), (0.003, 2e-6)]
rows = []
for shape, location, seed in itertools.product(("circle", "ellipse"), ("central", "peripheral"), (101, 202, 303, 404)):
    base = specimen(shape, "decay", location, seed)
    cavity_times, _, _ = graph_arrivals(dict(base, kind="cavity"), 0.0)
    healthy_times, _, _ = graph_arrivals(dict(base, kind="healthy"), 0.0)
    for ratio in RATIOS:
        case = dict(base, ratio=ratio)
        first, points, pairs = graph_arrivals(case, 0.0)
        straight = straight_arrivals(case, 0.0, points, pairs)
        crossing = float(np.mean(np.abs(first - cavity_times) > 1e-12) * 100)
        delay = float(np.max(first / healthy_times - 1) * 100)
        for error_index, (coordinate_sd, timing_sd) in enumerate(ERRORS):
            rng = np.random.default_rng(seed + 10000 * error_index)
            measured = points + rng.normal(0, coordinate_sd, points.shape)
            noise = rng.normal(0, timing_sd, first.shape)
            for propagation, times in (("first-arrival", first), ("straight-ray", straight)):
                image, _, _, residual, _ = reconstruct(case, times + noise, measured, pairs, True, False, 0.0)
                for rule, threshold in (("0.5", 0.5), ("midpoint", (1 + ratio) / 2)):
                    rows.append(dict(shape=shape, location=location, seed=seed, ratio=ratio, error=error_index,
                                     propagation=propagation, rule=rule, threshold=threshold,
                                     crossing_pairs_pct=crossing, max_delay_pct=delay, residual_us=residual,
                                     min_speed_ratio=float(np.nanmin(image) / case["c0"]),
                                     **evaluate(image, case, threshold)))
frame = pd.DataFrame(rows)

# %% Save and show
# contrast.csv; mean IoU per contrast for both data types, and crossing pairs and delay.
frame.to_csv(OUT / "contrast.csv", index=False)
theory.to_csv(OUT / "crossover.csv", index=False)
iou = frame.pivot_table(index="ratio", columns=["propagation", "rule"], values="iou", aggfunc="mean").round(3)
iou.columns = [f"IoU {a} ({b})" for a, b in iou.columns]
first_only = frame[(frame.propagation == "first-arrival") & (frame.rule == "0.5")]
crossing = first_only.groupby("ratio")[["crossing_pairs_pct", "max_delay_pct"]].mean().round(2)
summary = iou.join(crossing).reset_index()
print("\nRecovery and crossing by contrast")
print(summary.to_string(index=False))
