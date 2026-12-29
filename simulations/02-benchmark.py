# >---------------------------------------------------------------------< #
# 02 Benchmark (paper R1): geometry x directional correction
# Esteban Denecken C.
# >---------------------------------------------------------------------< #
"""
The main study. 60 specimens (3 shapes x healthy, 2 cavities, 2 inclusions at 0.4 c0 x 4 seeds),
2 directional strengths and 2 error levels give 240 first-arrival data sets, plus 96 straight-ray
control sets. Each is inverted by the four straight-ray methods: 1,344 fits.
Paper: Table 3, Table 4, Table 5, Figures 2, 6 and 7.
Run: python simulations/02-benchmark.py   (about 1 min; QUICK about 5 s)
"""
# >---------------------------------------------------------------------< #

# %% Paths
# Where this part writes: results/02-benchmark/ in the toolbox folder.
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
PART = "02-benchmark"
OUT = ROOT / "results" / PART
OUT.mkdir(parents=True, exist_ok=True)

# %% Design
# The fixed case bank. QUICK keeps one seed and two shapes for a smoke test (written to data/02-benchmark/quick/).
QUICK = False            # Quick run: True or False
SENSORS = 12             # Sensors (6 to 24)
INVERSE_N = 18           # Inverse grid (cells per side) (10 to 30)
LAMBDA = 0.02            # Smoothing weight lambda (m)
config = dict(seeds=[101, 202, 303, 404], shapes=["circle", "ellipse", "lobed"],
              defects=[["healthy", "central"], ["cavity", "central"], ["cavity", "peripheral"],
                       ["decay", "central"], ["decay", "peripheral"]],
              anisotropy=[0.0, 0.15], errors=[[0.0, 0.0], [0.003, 2e-6]],
              sensors=SENSORS, forward_n=81, inverse_n=INVERSE_N, lam=LAMBDA, beta=0.002,
              thresholds=[0.35, 0.5, 0.65, 0.8, 0.9])
if QUICK:
    config.update(seeds=[101], shapes=["circle", "lobed"])
DEST = OUT / "quick" if QUICK else OUT
DEST.mkdir(parents=True, exist_ok=True)

# %% Simulate and reconstruct
# For each specimen: first arrivals (and straight-ray controls), the same noise for every method,
# four straight-ray inversions, five thresholds scored per fit. Keeps the seed-101 maps for Figure 2.
# Out: frame (one row per fit and threshold), observations, snapshots
import itertools
import time
import numpy as np
import pandas as pd
from treetomo import METHODS, specimen, graph_arrivals, straight_arrivals, reconstruct, evaluate
rows, observation_rows, snapshots = [], [], {}
started = time.monotonic()
bank = list(itertools.product(config["shapes"], config["defects"], config["seeds"]))
for shape, (kind, location), seed in bank:
    case = specimen(shape, kind, location, seed)
    block_id = f"{shape}-{kind}-{location}-{seed}"
    for strength in config["anisotropy"]:
        times, actual, pairs = graph_arrivals(case, strength, count=config["sensors"], n=config["forward_n"])
        observations = [("graph", times)]
        if kind != "cavity" and shape != "lobed":
            observations.append(("chord", straight_arrivals(case, strength, actual, pairs)))
        for (propagation, noiseless), (error_index, (coordinate_sd, timing_sd)) in itertools.product(
                observations, enumerate(config["errors"])):
            rng = np.random.default_rng(seed + 10000 * error_index)
            measured = actual + rng.normal(0, coordinate_sd, actual.shape)
            observed = noiseless + rng.normal(0, timing_sd, noiseless.shape)
            case_id = f"{block_id}-a{strength}-e{error_index}-{propagation}"
            observation_rows += [dict(case_id=case_id, transmitter=i, receiver=j, time_s=float(t),
                                      true_time_s=float(t0)) for (i, j), t, t0 in zip(pairs, observed, noiseless)]
            for method in METHODS:
                image, _, _, residual, uncovered = reconstruct(
                    case, observed, measured, pairs, method[1] == "1", method[3] == "1", strength,
                    n=config["inverse_n"], lam=config["lam"], beta=config["beta"])
                for threshold in config["thresholds"]:
                    rows.append(dict(case_id=case_id, method=method, shape=shape, kind=kind, location=location,
                                     seed=seed, propagation=propagation, anisotropy=strength, error=error_index,
                                     c0=case["c0"], threshold=threshold, residual_us=residual,
                                     uncovered_pct=uncovered, **evaluate(image, case, threshold)))
                if seed == 101 and strength == 0.15 and error_index == 1:
                    snapshots[f"{shape}-{kind}-{location}-{propagation}-{method}"] = image
frame = pd.DataFrame(rows)
elapsed = time.monotonic() - started
print(f"{frame.case_id.nunique()} data sets, {frame[['case_id', 'method']].drop_duplicates().shape[0]} fits, {elapsed:.0f} s")

# %% Save
# metrics.csv (every score), observations.csv (every travel time), maps.npz (Figure 2), configuration.json.
import json
frame.to_csv(DEST / "metrics.csv", index=False)
pd.DataFrame(observation_rows).to_csv(DEST / "observations.csv", index=False)
np.savez_compressed(DEST / "maps.npz", **snapshots)
(DEST / "configuration.json").write_text(json.dumps(dict(config, elapsed_s=elapsed), indent=1))

# %% Summary
# Paper Table 3: defect recovery at threshold 0.5, healthy cases excluded.
defective = frame[(frame.threshold == 0.5) & (frame.kind != "healthy")]
summary = (defective.groupby(["propagation", "method"])
           .agg(maps=("iou", "size"), mean_iou=("iou", "mean"),
                area_error_pp=("absolute_area_error_pp", "mean"), residual_us=("residual_us", "mean"))
           .reindex(METHODS, level="method").round(3).reset_index())
print("\nTable 3: recovery at threshold 0.5")
print(summary.to_string(index=False))
