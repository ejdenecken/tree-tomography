# >---------------------------------------------------------------------< #
# treetomo.geometry: synthetic trunk cross-sections
# Esteban Denecken C.
# >---------------------------------------------------------------------< #
"""Synthetic specimens: trunk shape, healthy speed, defect and sensors.

A specimen is a plain dict with keys:
    shape            "circle" | "ellipse" | "lobed"
    kind             "healthy" | "cavity" | "decay" (low-speed inclusion)
    location         "central" | "peripheral"
    seed, rotation   random seed and contour rotation (rad)
    c0               healthy speed (m/s)
    defect_center    [x, y] (m)
    defect_radius    (m)
    ratio            inclusion speed / c0 for kind "decay" (default 0.4)
"""
import numpy as np

RADIUS = 0.22      # nominal trunk radius (m); all shapes share the area pi*R^2
EXTENT = 0.31      # half-width of the square computational domain (m)
DECAY_FACTOR = 0.4 # default speed of a low-speed inclusion, as a fraction of c0


def boundary(theta, shape, rotation=0.0):
    """Bark radius r(theta) for an equal-area circle, ellipse or three-lobed shape."""
    angle = theta - rotation
    if shape == "circle":
        return np.full_like(np.asarray(theta), RADIUS, dtype=float)
    if shape == "ellipse":
        return RADIUS / np.sqrt((np.cos(angle)/1.3)**2 + (1.3*np.sin(angle))**2)
    if shape == "lobed":
        return RADIUS*(1 + 0.27*np.cos(3*angle))/np.sqrt(1 + 0.27**2/2)
    raise ValueError(f"Unknown shape: {shape}")


def inside(xy, case):
    """True where points xy (..., 2) lie inside the trunk."""
    xy = np.asarray(xy)
    theta = np.arctan2(xy[..., 1], xy[..., 0])
    return np.linalg.norm(xy, axis=-1) <= boundary(theta, case["shape"], case["rotation"])


def defect_mask(xy, case):
    """True where points lie inside the circular defect (always False for healthy cases)."""
    return ((np.linalg.norm(np.asarray(xy)-np.asarray(case["defect_center"]), axis=-1)
             <= case["defect_radius"]) & (case["kind"] != "healthy"))


def speed(xy, case):
    """Isotropic speed (m/s): c0 everywhere, ratio*c0 inside a low-speed inclusion.

    Cavities are not given a speed; they are removed from the propagation domain instead.
    """
    result = np.full(np.asarray(xy).shape[:-1], case["c0"], dtype=float)
    if case["kind"] == "decay":
        result[defect_mask(xy, case)] *= case.get("ratio", DECAY_FACTOR)
    return result


def direction_factor(xy, angle, strength):
    """Directional slowness factor 1 + a*cos(2(theta - phi)).

    theta is the travel direction and phi the radial direction from the pith,
    so the factor rotates with position. A scalar surrogate for wood anisotropy,
    not an elastic model.
    """
    phi = np.arctan2(np.asarray(xy)[..., 1], np.asarray(xy)[..., 0])
    return 1 + strength*np.cos(2*(angle-phi))


def specimen(shape, kind, location, seed, ratio=DECAY_FACTOR):
    """Random but reproducible specimen; the same seed gives the same draws for every shape/kind/ratio."""
    rng = np.random.default_rng(seed)
    rotation = float(rng.uniform(0, 2*np.pi))
    theta = float(rng.uniform(0, 2*np.pi))
    offset = 0 if location == "central" else 0.55*float(boundary(theta, shape, rotation))
    return dict(shape=shape, kind=kind, location=location, seed=int(seed),
                rotation=rotation, c0=float(rng.uniform(1400, 1600)),
                defect_center=[offset*np.cos(theta), offset*np.sin(theta)],
                defect_radius=float(rng.uniform(0.043, 0.057)), ratio=float(ratio))


def sensor_positions(case, count):
    """Sensors at equal polar angles and 95 % of the local bark radius."""
    angles = np.arange(count)*2*np.pi/count + 0.07
    radii = 0.95*boundary(angles, case["shape"], case["rotation"])
    return np.column_stack([radii*np.cos(angles), radii*np.sin(angles)])


def lattice(n):
    """Square n x n grid of points covering [-EXTENT, EXTENT]^2; returns (axis, xy)."""
    axis = np.linspace(-EXTENT, EXTENT, n)
    x, y = np.meshgrid(axis, axis)
    return axis, np.stack([x, y], axis=-1)
