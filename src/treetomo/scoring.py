# >---------------------------------------------------------------------< #
# treetomo.scoring: compare a speed map with the known defect
# Esteban Denecken C.
# >---------------------------------------------------------------------< #
"""Spatial scores on a fine evaluation grid, independent of the inverse grid."""
import numpy as np

from .geometry import EXTENT, inside, defect_mask, lattice


def evaluate(image, case, threshold=0.5, n=161):
    """Classify pixels with speed < threshold*c0 as defect and score against the truth.

    Returns a dict: iou, sensitivity (None when undefined), area_bias_pp,
    absolute_area_error_pp, false_positive_pct, omitted_domain_pct,
    outside_predicted_pct. Percentages are of the true cross-section.
    """
    _, xy = lattice(n)
    truth_domain = inside(xy, case)
    truth = defect_mask(xy, case) & truth_domain
    cell_n = image.shape[0]
    step = 2*EXTENT/cell_n
    ix = np.clip(np.floor((xy[..., 0]+EXTENT)/step).astype(int), 0, cell_n-1)
    iy = np.clip(np.floor((xy[..., 1]+EXTENT)/step).astype(int), 0, cell_n-1)
    sampled = image[iy, ix]
    predicted = (sampled < threshold*case["c0"]) & truth_domain
    intersection = int(np.sum(predicted & truth))
    union = int(np.sum(predicted | truth))
    true_count = int(truth.sum())
    area_bias = float(100*(predicted.sum()-true_count)/truth_domain.sum())
    return dict(iou=float(intersection/union) if union else None,
                sensitivity=float(intersection/true_count) if true_count else None,
                area_bias_pp=area_bias, absolute_area_error_pp=abs(area_bias),
                false_positive_pct=float(100*np.sum(predicted & ~truth)/np.sum(truth_domain & ~truth)),
                omitted_domain_pct=float(100*np.sum(truth_domain & ~np.isfinite(sampled))/truth_domain.sum()),
                outside_predicted_pct=float(100*np.sum((sampled < threshold*case["c0"]) & ~truth_domain)/truth_domain.sum()))
