# treetomo

A small, reproducible numerical benchmark for acoustic tomography of tree cross-sections, and the eight simulations behind the paper

> Denecken C., E. *When do acoustic first arrivals see a tree defect? A numerical benchmark of geometry, anisotropy and ray bending.* Draft, 2026.

`treetomo` builds synthetic trunks (circle, ellipse, three-lobed; healthy, cavity or low-speed inclusion), simulates first-arrival and straight-ray travel times between sensors, reconstructs a speed map with a straight-ray or an iterative bent-ray inverse, and scores the map against the known defect.
Every random draw is seeded, so every number and figure in the paper is reproduced exactly.

## Install (5 minutes)

With conda:

```
conda env create -f environment.yml      # once: Python, NumPy, SciPy, pandas, Matplotlib, pytest and treetomo
conda env update -f environment.yml      # to update
conda activate treetomo
```

Or with pip in any Python 3.10+ environment, from this folder:

```
pip install -e ".[test]"
```

Check the install (about 10 s):

```
pytest
```

## Reproduce the paper

Run from this folder. Each script writes its tables to `results/<script name>/`; the last one draws the figures into `figures/`.

| # | Script | What it does | Paper | Time |
|---|---|---|---|---|
| 00 | `simulations/00-quickstart.py` | One trunk end to end: simulate, reconstruct with the four straight-ray methods and the bent-ray inverse, score. The place to try the settings. | demo | 5 s |
| 01 | `simulations/01-verification.py` | Nine numerical checks of geometry, forward models, inverse and scoring against exact answers. | Section 2.7 | 2 s |
| 02 | `simulations/02-benchmark.py` | R1: 3 shapes x (healthy, 2 cavities, 2 inclusions) x 4 seeds x 2 directional strengths x 2 error levels; 1,344 straight-ray fits. | Tables 3-5, Figs 2, 6, 7 | 1 min |
| 03 | `simulations/03-sensitivity.py` | Inverse grid, smoothing weight and forward grid (144 fits). | Section 3.6, Fig 8 | 10 s |
| 04 | `simulations/04-mechanism.py` | Why first arrivals miss strong defects: the fastest path goes around them, so cavity and inclusion data are identical. | Section 3.2, Fig 3 | 5 s |
| 05 | `simulations/05-contrast-sweep.py` | R2: inclusion speed 0.3-0.95 c0 against the analytic crossover contrast. | Sections 2.3, 3.2, Fig 4 | 30 s |
| 06 | `simulations/06-bent-rays.py` | R3: the same data inverted with straight and with bent rays (864 fits). | Sections 3.3, 3.4, Fig 5 | 7 min |
| 07 | `simulations/07-paper-figures.py` | Figures 1-8 from the results of 02-06. | all figures | 20 s |

```
python simulations/01-verification.py
python simulations/02-benchmark.py
python simulations/03-sensitivity.py
python simulations/04-mechanism.py
python simulations/05-contrast-sweep.py
python simulations/06-bent-rays.py
python simulations/07-paper-figures.py
```

Order: 01 first, then 02 to 06 in any order, then 07. `results/` already holds the published results, so 07 runs straight away.
The settings of each script are the capitalised names at the top of its sections (for example `QUICK = True` in 02 and 06 for a fast trial run, written to `results/<script>/quick/`).
The scripts are split into `# %%` cells, so they also run cell by cell in VS Code, Spyder or Jupyter.

Times are for one core of a recent laptop.

## Use the toolbox

```python
import treetomo as tt

case = tt.specimen("ellipse", "decay", "peripheral", seed=101, ratio=0.4)    # synthetic trunk
times, sensors, pairs = tt.graph_arrivals(case, strength=0.15)               # first-arrival data (s)
image, xy, _, residual, _ = tt.reconstruct(case, times, sensors, pairs,
                                           geometry=True, directional=False, strength=0.15)
print(tt.evaluate(image, case, threshold=0.5))                               # IoU 0: the inclusion is missed
print(tt.crossover_contrast(0.25, 1.0))                                      # about 0.89
```

| Module | Contents |
|---|---|
| `treetomo.geometry` | `specimen`, `boundary`, `inside`, `defect_mask`, `speed`, `direction_factor`, `sensor_positions`, `lattice` |
| `treetomo.forward` | `graph_arrivals` (fastest paths on a 16-neighbour graph), `straight_arrivals` (straight-ray control) |
| `treetomo.inverse` | `reconstruct` (bounded, regularised straight-ray least squares), `METHODS` = G0A0, G1A0, G0A1, G1A1 |
| `treetomo.bent` | `reconstruct_bent` (iterative ray bending on a 61 x 61 graph) |
| `treetomo.scoring` | `evaluate` (IoU, sensitivity, area bias and error, false positives) |
| `treetomo.theory` | `detour_length`, `crossover_contrast` (tangent-detour model) |

All quantities are SI units (m, s, m/s). Every function has a docstring with its inputs and outputs.

## Folder

```
README.md            this file
LICENSE              licence (see below)
CITATION.cff         how to cite
pyproject.toml       package definition (pip install -e .)
environment.yml      conda environment
src/treetomo/        the toolbox
simulations/         the eight paper simulations, 00 to 07
results/             their output tables (published versions included)
figures/             paper figures 1-8 (made by 07)
tests/               pytest checks
```

## Limits

Two-dimensional, scalar (no elastic waves, mode conversion or diffraction), synthetic specimens only. The directional law is a surrogate for wood anisotropy, and the healthy speed is given to the inverse exactly. See Section 4.4 of the paper.

## Licence and contact

[Licence to be chosen by the author; until then the code is shared for review only.]
Contact: Esteban Denecken C. [e-mail and affiliation to add].
