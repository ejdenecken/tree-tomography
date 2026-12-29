# >---------------------------------------------------------------------< #
# 07 Paper figures: Figures 1-8 from the saved results
# Esteban Denecken C.
# >---------------------------------------------------------------------< #
"""
Draws the eight paper figures from the data of parts 02-06 (run those first) into the topic's
Docs/figures/paper-01.png ... paper-08.png. White ground, dark text: ready for Word and LaTeX.
Run: python simulations/07-paper-figures.py   (about 10 s)
"""
# >---------------------------------------------------------------------< #

# %% Paths
# Reads the saved results of parts 02-06 and writes the figures to figures/ in the toolbox folder.
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
PART = "07-paper-figures"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# %% Style
# One look for every figure; DPI sets the saved resolution.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
DPI = 200                # Resolution (dpi) (100 to 600)
BLUE, ORANGE, GREY, GOLD = "#1f77b4", "#e8710a", "0.45", "#f2b134"
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
                     "font.size": 10, "axes.titlesize": 11})
saved = []


def save(fig, number):
    path = FIG / f"paper-{number:02d}.png"
    fig.savefig(path, dpi=DPI)
    saved.append(path.name)


# %% Figure 1: specimens
# The three equal-area cross-sections, an example peripheral defect and the twelve sensors.
from treetomo import EXTENT, boundary, specimen, sensor_positions
fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), layout="constrained")
theta = np.linspace(0, 2 * np.pi, 721)
for ax, shape in zip(axes, ("circle", "ellipse", "lobed")):
    case = specimen(shape, "cavity", "peripheral", 101)
    radius = boundary(theta, shape, case["rotation"])
    ax.plot(radius * np.cos(theta), radius * np.sin(theta), color=GREY, lw=2)
    centre = np.asarray(case["defect_center"])
    ax.fill(centre[0] + case["defect_radius"] * np.cos(theta), centre[1] + case["defect_radius"] * np.sin(theta),
            color=GOLD, alpha=0.7)
    ax.scatter(*sensor_positions(case, 12).T, color=BLUE, s=30, zorder=3)
    ax.set(xlim=(-EXTENT, EXTENT), ylim=(-EXTENT, EXTENT), aspect="equal", xlabel="x (m)", ylabel="y (m)",
           title=shape.capitalize())
save(fig, 1)

# %% Figure 2: example reconstructions
# Ellipse, peripheral inclusion, seed 101, a = 0.15, noisy: straight-ray vs first-arrival data.
from treetomo import lattice, speed, inside, evaluate
maps = np.load(ROOT / "results" / "02-benchmark" / "maps.npz")
case = specimen("ellipse", "decay", "peripheral", 101)
_, fine = lattice(161)
truth = speed(fine, case) / case["c0"]
truth[~inside(fine, case)] = np.nan
fig, axes = plt.subplots(2, 3, figsize=(12, 8), layout="constrained")
for row, (propagation, label) in enumerate((("chord", "straight-ray data"), ("graph", "first-arrival data"))):
    panels = [("True inclusion", truth)]
    for method, name in (("G1A0", "Contour / isotropic"), ("G1A1", "Contour / directional")):
        image = maps[f"ellipse-decay-peripheral-{propagation}-{method}"]
        panels.append((f"{name}\nIoU {evaluate(image, case, 0.5)['iou']:.2f}", image / case["c0"]))
    for ax, (title, picture) in zip(axes[row], panels):
        im = ax.imshow(picture, origin="lower", extent=(-EXTENT, EXTENT) * 2, vmin=0.2, vmax=1.4, cmap="viridis")
        ax.add_patch(plt.Circle(case["defect_center"], case["defect_radius"], fill=False, color="white", lw=1.2))
        ax.set(title=f"{label}: {title}" if title == "True inclusion" else title, xlabel="x (m)", ylabel="y (m)")
fig.colorbar(im, ax=axes, shrink=0.8, label="speed / healthy speed")
save(fig, 2)

# %% Figure 3: paths
# Copied from part 04 (straight rays vs first-arrival paths).
import shutil
shutil.copyfile(ROOT / "results" / "04-mechanism" / "mechanism.png", FIG / "paper-03.png")
saved.append("paper-03.png")

# %% Figure 4: contrast sweep
# (a) analytic crossover, (b) crossing pairs and delay, (c) IoU with the midpoint threshold.
from treetomo import crossover_contrast
sweep = pd.read_csv(ROOT / "results" / "05-contrast-sweep" / "contrast.csv")
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")
x = np.linspace(0.02, 0.95, 200)
axes[0].plot(x, crossover_contrast(x, 1.0), color=BLUE, lw=2)
axes[0].axvspan(0.20, 0.28, color=GREY, alpha=0.2, label="this study")
axes[0].set(xlabel="defect radius / sensor distance  r/d", ylabel=r"crossover contrast  $\rho^*$",
            title=r"(a) Direct path arrives first only above $\rho^*$", ylim=(0.6, 1.0))
axes[0].legend(frameon=False)
first = sweep[(sweep.propagation == "first-arrival") & (sweep.rule == "0.5")].groupby("ratio")
axes[1].plot(first.crossing_pairs_pct.mean(), "o-", color=BLUE, label="pairs whose first arrival crosses the defect (%)")
axes[1].plot(first.max_delay_pct.mean(), "s--", color=ORANGE, label="largest delay vs healthy (%)")
axes[1].set(xlabel=r"inclusion speed / healthy speed  $\rho$", ylabel="%", title="(b) First arrivals bypass the defect")
axes[1].legend(frameon=False, fontsize=8)
mid = sweep[sweep.rule == "midpoint"].groupby(["propagation", "ratio"]).iou.mean()
for propagation, color, style in (("straight-ray", ORANGE, "s--"), ("first-arrival", BLUE, "o-")):
    axes[2].plot(mid[propagation], style, color=color, label=f"{propagation} data")
axes[2].set(xlabel=r"inclusion speed / healthy speed  $\rho$", ylabel="mean IoU",
            title=r"(c) Recovery, threshold $(1+\rho)/2$", ylim=(0, 0.7))
axes[2].legend(frameon=False)
save(fig, 4)

# %% Figure 5: straight vs bent rays
# (a) IoU at 0.9 by defect, (b) location error, (c) residual and healthy false positives.
bent = pd.read_csv(ROOT / "results" / "06-bent-rays" / "bent.csv")
order = ["cavity", "inclusion 0.4", "inclusion 0.8", "inclusion 0.9"]
at = bent[bent.threshold == 0.9]
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")
width, position = 0.38, np.arange(len(order))
for shift, inverse, color in ((-width / 2, "straight", ORANGE), (width / 2, "bent", BLUE)):
    part = at[at.inverse == inverse].groupby("defect")
    axes[0].bar(position + shift, part.iou.mean().reindex(order), width, color=color, label=f"{inverse} rays")
    axes[1].bar(position + shift, part.location_error_mm.mean().reindex(order), width, color=color)
    defective = at[(at.inverse == inverse) & (at.defect != "healthy")].residual_us.mean()
    healthy_fp = at[(at.inverse == inverse) & (at.defect == "healthy")].false_positive_pct.mean()
    axes[2].bar(np.array([0, 1]) + shift, [defective, healthy_fp], width, color=color, label=f"{inverse} rays")
for ax in axes[:2]:
    ax.set_xticks(position, order, fontsize=9)
axes[0].set(ylabel="mean IoU", title="(a) Defect overlap, threshold 0.9")
axes[1].set(ylabel="mm", title="(b) Error of the slowest-cell location")
axes[2].set_xticks([0, 1], ["fit residual (µs)\ndefective cases", "false positives (%)\nhealthy, threshold 0.9"], fontsize=9)
axes[2].set(title="(c) Better fit, fewer false alarms")
axes[0].legend(frameon=False)
save(fig, 5)

# %% Figure 6: residual vs overlap
# Matched convex inclusion subset of part 02 at threshold 0.5; guides at 2 us and IoU 0.1.
metrics = pd.read_csv(ROOT / "results" / "02-benchmark" / "metrics.csv")
subset = metrics[(metrics.threshold == 0.5) & (metrics.kind == "decay") & (metrics.shape != "lobed")]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained", sharey=True)
for ax, (propagation, label, color) in zip(axes, (("chord", "straight-ray data", ORANGE), ("graph", "first-arrival data", BLUE))):
    part = subset[subset.propagation == propagation]
    ax.scatter(part.residual_us, part.iou, s=14, alpha=0.6, color=color)
    ax.axvline(2, color=GREY, ls=":")
    ax.axhline(0.1, color=GREY, ls=":")
    ax.set(xlabel="travel-time residual (µs)", title=label)
axes[0].set_ylabel("defect IoU")
save(fig, 6)

# %% Figure 7: threshold sensitivity
# Mean defect IoU (both data types) and false positives on healthy first-arrival cases.
defective = metrics[metrics.kind != "healthy"].groupby(["propagation", "threshold"]).iou.mean()
healthy = metrics[(metrics.kind == "healthy") & (metrics.propagation == "graph")].groupby("threshold").false_positive_pct.mean()
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
axes[0].plot(defective["graph"], "o-", color=BLUE, label="first-arrival data")
axes[0].plot(defective["chord"], "s--", color=ORANGE, label="straight-ray data")
axes[0].set(xlabel="threshold (x healthy speed)", ylabel="mean defect IoU", title="(a) Defect overlap")
axes[0].legend(frameon=False)
axes[1].plot(healthy, "o-", color=BLUE)
axes[1].set(xlabel="threshold (x healthy speed)", ylabel="false positives (%)", title="(b) Healthy trunks, first-arrival data")
save(fig, 7)

# %% Figure 8: grid and smoothing
# Mean IoU at two thresholds and the residual, against inverse grid, one line per lambda.
sensitivity = pd.read_csv(ROOT / "results" / "03-sensitivity" / "sensitivity.csv")
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")
for lam, color in zip(sorted(sensitivity.lam.unique()), (BLUE, ORANGE, GREY)):
    part = sensitivity[sensitivity.lam == lam]
    for ax, threshold in zip(axes[:2], (0.5, 0.9)):
        ax.plot(part[part.threshold == threshold].groupby("inverse_n").iou.mean(), "o-", color=color, label=f"λ = {lam} m")
    axes[2].plot(part[part.threshold == 0.5].groupby("inverse_n").residual_us.mean(), "o-", color=color)
axes[0].set(xlabel="inverse grid (cells per side)", ylabel="mean IoU", title="(a) Threshold 0.5")
axes[1].set(xlabel="inverse grid (cells per side)", ylabel="mean IoU", title="(b) Threshold 0.9")
axes[2].set(xlabel="inverse grid (cells per side)", ylabel="residual (µs)", title="(c) Travel-time residual")
axes[0].legend(frameon=False)
save(fig, 8)

# %% Done
# Lists the files written.
print(f"Saved in {FIG.relative_to(ROOT)}")
print("\n".join(saved))
