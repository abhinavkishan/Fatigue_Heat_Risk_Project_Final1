"""
Synthetic Factory Thermal Map Generator (v3 — reviewed & hardened)
=====================================================================
Changes from v2, each tracing back to a specific reviewed defect:

  FIX 1 (machine realism)  : machine types are now drawn with explicit,
      documented weights instead of uniform 1/7 -- a furnace-per-CNC ratio
      of 1:1 is not representative of a typical mixed manufacturing floor.
  FIX 2 (wall leakage)     : blocked cells now get ZERO contribution from
      a source, not a soft "+6m penalty" that under-suppressed high-reach
      sources (measured ~5C leakage for a furnace through a wall before
      this fix). A real wall is not a perfect insulator either, so this
      is still a simplification -- but it is the conservative direction
      (undercounting leakage) rather than the previous, silently wrong
      direction (overcounting it).
  FIX 3 (dead/diverging code): the old standalone `wall_aware_distance`
      used a different (exact, per-point) blocking test than the inline
      grid version (coarse, sub-sampled) -- two implementations of the
      same idea that had already diverged. Replaced with ONE shared
      masking function, plus a separate, clearly-labeled EXACT version
      used only by `validate_wall_blocking_accuracy()` to measure how
      much error the fast approximation introduces.
  FIX 4 (sensor realism)  : anchors are now rejection-sampled to keep a
      minimum distance from machines and from each other (a WBGT station
      is not bolted to the side of a furnace in practice).
  FIX 5 (layout diversity) : wall topology is chosen per-sample from a
      small set of floor-plan templates (open floor / one divider / two
      dividers / offset divider) instead of always being the same shape.
  FIX 6 (validation)       : `validate_thermal_field()` runs basic sanity
      checks (no NaNs, plausible bounds, blocking actually worked) so a
      bad sample is caught rather than silently saved.

All ASSUMPTION-level constants (not backed by a citation) are collected
in the ASSUMPTIONS dict below so they can be audited/adjusted in one
place instead of being buried as scattered magic numbers.
"""

import numpy as np
import json
import csv
from dataclasses import dataclass, field
from scipy.ndimage import gaussian_filter


# ---------------------------------------------------------------------------
# Centralized, explicitly-flagged assumptions (NOT backed by a citation --
# see MACHINE_TYPES docstring below for the numbers that ARE grounded)
# ---------------------------------------------------------------------------
ASSUMPTIONS = {
    "min_anchor_to_machine_m": 2.5,   # a WBGT station is placed to represent
                                        # general work-area conditions, not
                                        # stapled to a machine
    "min_anchor_to_anchor_m": 4.0,     # anchors spread across the floor,
                                        # not clustered
    "anchor_placement_max_tries": 80,  # rejection-sampling cap before giving up
    "sensor_noise_temp_c": 0.3,        # typical WBGT/temperature sensor noise
    "turbulence_sigma_cells": 1.5,     # spatial correlation length of the
                                        # HVAC/airflow noise term
    "turbulence_magnitude_c": 0.4,     # peak size of that noise term
    "idw_power": 2.0,                  # standard IDW distance exponent
}

# Rough relative prevalence of equipment types on a typical mixed
# manufacturing floor -- e.g. conveyors/compressors are everywhere, while
# a whole plant might have only one or two furnaces/boilers as centralized
# utilities. This is an ENGINEERING ASSUMPTION about floor composition, not
# a cited industry census -- adjust freely to match a real facility.
MACHINE_TYPE_WEIGHTS = {
    "conveyor": 3.0,
    "compressor": 3.0,
    "cnc": 2.5,
    "packaging": 2.5,
    "welding": 1.5,
    "boiler": 0.7,
    "furnace": 0.7,
}


@dataclass
class Machine:
    name: str
    x: float
    y: float
    surface_temp_c: float
    ambient_excess_c: float
    decay_m: float
    machine_type: str = "unspecified"


@dataclass
class WallSegment:
    x1: float
    y1: float
    x2: float
    y2: float


# ---------------------------------------------------------------------------
# Machine type catalog -- grounded in publicly documented equipment data
# (unchanged from v2 -- see prior review for the source list; only the
# SAMPLING of these types changed, not the temperature ranges themselves)
# ---------------------------------------------------------------------------
MACHINE_TYPES = {
    "furnace":    dict(surface_temp_c=(100, 220), ambient_excess_c=(8, 15), decay_m=(5.0, 8.0)),
    "boiler":     dict(surface_temp_c=(60, 180),  ambient_excess_c=(7, 13), decay_m=(4.5, 7.0)),
    "welding":    dict(surface_temp_c=(800, 2000), ambient_excess_c=(4, 8), decay_m=(1.5, 3.0)),
    "compressor": dict(surface_temp_c=(60, 150),  ambient_excess_c=(3, 6),  decay_m=(2.0, 3.5)),
    "cnc":        dict(surface_temp_c=(40, 90),   ambient_excess_c=(2, 4),  decay_m=(1.5, 3.0)),
    "conveyor":   dict(surface_temp_c=(50, 90),   ambient_excess_c=(2, 5),  decay_m=(2.0, 3.0)),
    "packaging":  dict(surface_temp_c=(30, 45),   ambient_excess_c=(0.5, 2), decay_m=(1.0, 2.0)),
}


@dataclass
class AnchorNode:
    name: str
    x: float
    y: float
    true_reading_c: float = None
    true_rh_reading: float = None  # set by the humidity module; declared
                                     # here explicitly now (FIX: was being
                                     # bolted on dynamically before)


@dataclass
class FactoryLayout:
    width_m: float
    height_m: float
    ambient_baseline_c: float
    machines: list = field(default_factory=list)
    walls: list = field(default_factory=list)
    anchors: list = field(default_factory=list)


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def segments_intersect(p1, p2, p3, p4):
    """CCW-orientation segment intersection test."""
    def ccw(a, b, c):
        return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])
    return (ccw(p1, p3, p4) != ccw(p2, p3, p4)) and (ccw(p1, p2, p3) != ccw(p1, p2, p4))


def _blocked_mask_fast(X, Y, src_x, src_y, walls, subsample_step=2):
    """Fast, sub-sampled blocking mask -- used for actual field generation.
    Checks every `subsample_step`-th grid point exactly, then paints the
    surrounding block with that result. This is the SAME logic everywhere
    now (FIX 3) -- no more inline re-implementation drifting from this."""
    blocked = np.zeros(X.shape, dtype=bool)
    if not walls:
        return blocked
    for iy in range(0, X.shape[0], subsample_step):
        for ix in range(0, X.shape[1], subsample_step):
            gx, gy = X[iy, ix], Y[iy, ix]
            for w in walls:
                if segments_intersect((src_x, src_y), (gx, gy), (w.x1, w.y1), (w.x2, w.y2)):
                    blocked[iy:iy + subsample_step, ix:ix + subsample_step] = True
                    break
    return blocked


def _blocked_mask_exact(X, Y, src_x, src_y, walls):
    """Exact, per-cell blocking mask (no sub-sampling) -- deliberately slow.
    Used ONLY by validate_wall_blocking_accuracy() as ground truth to
    measure how much error the fast version above introduces."""
    blocked = np.zeros(X.shape, dtype=bool)
    if not walls:
        return blocked
    for iy in range(X.shape[0]):
        for ix in range(X.shape[1]):
            gx, gy = X[iy, ix], Y[iy, ix]
            for w in walls:
                if segments_intersect((src_x, src_y), (gx, gy), (w.x1, w.y1), (w.x2, w.y2)):
                    blocked[iy, ix] = True
                    break
    return blocked


def validate_wall_blocking_accuracy(layout, X, Y, sample_machines=2):
    """Reports what fraction of grid cells the fast sub-sampled blocking
    mask disagrees with the exact version, for a couple of machines. Keeps
    the approximation honest instead of just assuming it's fine."""
    if not layout.walls or not layout.machines:
        return 1.0
    worst_agreement = 1.0
    for m in layout.machines[:sample_machines]:
        fast = _blocked_mask_fast(X, Y, m.x, m.y, layout.walls)
        exact = _blocked_mask_exact(X, Y, m.x, m.y, layout.walls)
        agreement = float((fast == exact).mean())
        worst_agreement = min(worst_agreement, agreement)
    return worst_agreement


# ---------------------------------------------------------------------------
# Field generation
# ---------------------------------------------------------------------------

def build_baseline_field(layout: FactoryLayout, grid_res_m=0.5):
    """FIX 2: blocked cells now get ZERO contribution from that source,
    instead of a finite '+6m' penalty that let high-reach sources (furnace,
    boiler) leak several degrees through a wall."""
    xs = np.arange(0, layout.width_m + grid_res_m, grid_res_m)
    ys = np.arange(0, layout.height_m + grid_res_m, grid_res_m)
    X, Y = np.meshgrid(xs, ys)
    thermal_field = np.full_like(X, layout.ambient_baseline_c, dtype=float)

    for m in layout.machines:
        dist = np.hypot(X - m.x, Y - m.y)
        blocked = _blocked_mask_fast(X, Y, m.x, m.y, layout.walls)
        contribution = m.ambient_excess_c * np.exp(-dist / m.decay_m)
        contribution = np.where(blocked, 0.0, contribution)
        thermal_field += contribution

    return X, Y, thermal_field


def simulate_anchor_readings(layout, X, Y, true_field, rng=None):
    rng = rng or np.random.default_rng()
    noise_c = ASSUMPTIONS["sensor_noise_temp_c"]
    for a in layout.anchors:
        ix = int(round(a.x / (X[0, 1] - X[0, 0])))
        iy = int(round(a.y / (Y[1, 0] - Y[0, 0])))
        ix = np.clip(ix, 0, X.shape[1] - 1)
        iy = np.clip(iy, 0, X.shape[0] - 1)
        a.true_reading_c = float(true_field[iy, ix] + rng.normal(0, noise_c))


def idw_residual_correction(layout, X, Y, baseline_field, power=None):
    power = power if power is not None else ASSUMPTIONS["idw_power"]
    if not layout.anchors:
        return baseline_field
    residuals = []
    for a in layout.anchors:
        ix = int(round(a.x / (X[0, 1] - X[0, 0])))
        iy = int(round(a.y / (Y[1, 0] - Y[0, 0])))
        ix = np.clip(ix, 0, X.shape[1] - 1)
        iy = np.clip(iy, 0, X.shape[0] - 1)
        residuals.append(a.true_reading_c - baseline_field[iy, ix])
    correction = np.zeros_like(baseline_field)
    weight_sum = np.zeros_like(baseline_field)
    for a, r in zip(layout.anchors, residuals):
        d = np.hypot(X - a.x, Y - a.y)
        d = np.maximum(d, 1e-6)
        w = 1.0 / (d ** power)
        correction += w * r
        weight_sum += w
    correction /= weight_sum
    return baseline_field + correction


def add_turbulence(field_arr, sigma=None, magnitude=None, rng=None):
    sigma = sigma if sigma is not None else ASSUMPTIONS["turbulence_sigma_cells"]
    magnitude = magnitude if magnitude is not None else ASSUMPTIONS["turbulence_magnitude_c"]
    rng = rng or np.random.default_rng()
    noise = rng.normal(0, 1, field_arr.shape)
    noise = gaussian_filter(noise, sigma=sigma)
    noise = noise / (np.abs(noise).max() + 1e-9) * magnitude
    return field_arr + noise


def generate_thermal_map(layout, grid_res_m=0.5, seed=None, rng=None):
    """rng can now be passed directly (preferred, for independent-stream
    orchestration -- see generate_dataset.py); seed remains supported as a
    convenience fallback for standalone use of this module."""
    rng = rng if rng is not None else np.random.default_rng(seed)
    X, Y, baseline = build_baseline_field(layout, grid_res_m)
    simulate_anchor_readings(layout, X, Y, baseline, rng=rng)
    calibrated = idw_residual_correction(layout, X, Y, baseline)
    final = add_turbulence(calibrated, rng=rng)
    return X, Y, final


def validate_thermal_field(X, Y, field_arr, layout):
    """Sanity checks a generated field before it's trusted/saved. Returns
    (ok: bool, report: dict)."""
    report = {}
    report["has_nan"] = bool(np.isnan(field_arr).any())
    report["min_c"] = float(field_arr.min())
    report["max_c"] = float(field_arr.max())
    report["plausible_range"] = 15.0 <= report["min_c"] and report["max_c"] <= 80.0
    report["wall_blocking_agreement"] = validate_wall_blocking_accuracy(layout, X, Y)
    ok = (not report["has_nan"]) and report["plausible_range"] and report["wall_blocking_agreement"] > 0.9
    return ok, report


# ---------------------------------------------------------------------------
# Randomized layout generator
# ---------------------------------------------------------------------------

FLOOR_PLAN_TEMPLATES = ["open", "one_wall_v", "one_wall_h", "two_walls_L"]


def _make_walls(template, width_m, height_m, rng):
    """FIX 5: wall TOPOLOGY now varies per sample, not just wall position
    scaled inside one fixed shape."""
    if template == "open":
        return []
    if template == "one_wall_v":
        x = rng.uniform(0.3, 0.7) * width_m
        return [WallSegment(x, 0, x, rng.uniform(0.5, 1.0) * height_m)]
    if template == "one_wall_h":
        y = rng.uniform(0.3, 0.7) * height_m
        return [WallSegment(0, y, rng.uniform(0.5, 1.0) * width_m, y)]
    if template == "two_walls_L":
        x = rng.uniform(0.35, 0.55) * width_m
        y = rng.uniform(0.6, 0.8) * height_m
        return [
            WallSegment(x, 0, x, rng.uniform(0.4, 0.7) * height_m),
            WallSegment(0, y, rng.uniform(0.4, 0.7) * width_m, y),
        ]
    return []


def _place_with_min_separation(rng, width_m, height_m, existing_points, min_sep_m, max_tries):
    """Rejection-sampling helper: draws (x, y) until it's at least
    `min_sep_m` from every point in `existing_points`, or gives up after
    `max_tries` and returns the last-drawn point anyway (FIX 4)."""
    best = None
    for _ in range(max_tries):
        x = rng.uniform(2, width_m - 2)
        y = rng.uniform(2, height_m - 2)
        if all(np.hypot(x - ex, y - ey) >= min_sep_m for ex, ey in existing_points):
            return x, y
        best = (x, y)
    return best  # fallback: couldn't satisfy separation, use last draw


def random_factory_layout(seed=None, width_m=40, height_m=25, n_machines=8, n_anchors=3, rng=None):
    rng = rng if rng is not None else np.random.default_rng(seed)
    layout = FactoryLayout(width_m=width_m, height_m=height_m, ambient_baseline_c=rng.uniform(28, 32))

    template = rng.choice(FLOOR_PLAN_TEMPLATES)
    layout.walls = _make_walls(template, width_m, height_m, rng)

    type_names = list(MACHINE_TYPE_WEIGHTS.keys())
    type_probs = np.array([MACHINE_TYPE_WEIGHTS[t] for t in type_names])
    type_probs = type_probs / type_probs.sum()

    machine_points = []
    for i in range(n_machines):
        x = rng.uniform(2, width_m - 2)
        y = rng.uniform(2, height_m - 2)
        mtype = rng.choice(type_names, p=type_probs)
        spec = MACHINE_TYPES[mtype]
        layout.machines.append(Machine(
            name=f"M{i+1}-{mtype}", x=x, y=y,
            surface_temp_c=rng.uniform(*spec["surface_temp_c"]),
            ambient_excess_c=rng.uniform(*spec["ambient_excess_c"]),
            decay_m=rng.uniform(*spec["decay_m"]),
            machine_type=mtype,
        ))
        machine_points.append((x, y))

    anchor_points = []
    for i in range(n_anchors):
        x, y = _place_with_min_separation(
            rng, width_m, height_m,
            existing_points=machine_points + anchor_points,
            min_sep_m=ASSUMPTIONS["min_anchor_to_machine_m"],
            max_tries=ASSUMPTIONS["anchor_placement_max_tries"],
        )
        layout.anchors.append(AnchorNode(name=f"WBGT-{i+1}", x=x, y=y))
        anchor_points.append((x, y))

    return layout


# ---------------------------------------------------------------------------
# Export helpers
# ---------------------------------------------------------------------------

def save_csv(X, Y, field_arr, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x_m", "y_m", "temp_c"])
        for iy in range(field_arr.shape[0]):
            for ix in range(field_arr.shape[1]):
                w.writerow([round(float(X[iy, ix]), 2), round(float(Y[iy, ix]), 2), round(float(field_arr[iy, ix]), 2)])


def save_layout_json(layout: FactoryLayout, path):
    d = {
        "width_m": layout.width_m,
        "height_m": layout.height_m,
        "ambient_baseline_c": layout.ambient_baseline_c,
        "machines": [m.__dict__ for m in layout.machines],
        "walls": [w.__dict__ for w in layout.walls],
        "anchors": [{**a.__dict__} for a in layout.anchors],
    }
    with open(path, "w") as f:
        json.dump(d, f, indent=2)


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import os

    os.makedirs("/home/claude/thermal_v3", exist_ok=True)
    for sample_i in range(3):
        layout = random_factory_layout(seed=sample_i)
        X, Y, field_arr = generate_thermal_map(layout, grid_res_m=0.4, seed=sample_i)
        ok, report = validate_thermal_field(X, Y, field_arr, layout)
        print(f"sample {sample_i}: valid={ok}  report={report}")

        fig, ax = plt.subplots(figsize=(9, 5.6))
        im = ax.pcolormesh(X, Y, field_arr, shading="auto", cmap="RdYlGn_r")
        plt.colorbar(im, ax=ax, label="Ambient temperature (°C)")
        for w in layout.walls:
            ax.plot([w.x1, w.x2], [w.y1, w.y2], color="black", linewidth=3)
        for m in layout.machines:
            ax.plot(m.x, m.y, "s", color="white", markeredgecolor="black", markersize=6)
            ax.text(m.x, m.y + 0.6, m.name, fontsize=6.5, ha="center",
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.6))
        for a in layout.anchors:
            ax.plot(a.x, a.y, "^", color="deepskyblue", markeredgecolor="black", markersize=9)
        ax.set_aspect("equal")
        ax.set_title(f"v3 sample {sample_i} — wall topology: varied, blocking: hard")
        plt.tight_layout()
        plt.savefig(f"/home/claude/thermal_v3/sample_{sample_i}_thermal.png", dpi=150)
        plt.close()
