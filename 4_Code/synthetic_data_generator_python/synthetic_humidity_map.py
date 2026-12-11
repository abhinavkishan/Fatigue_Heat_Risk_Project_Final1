"""
Synthetic Factory Humidity Map Generator (v3 — reviewed & hardened)
=======================================================================
Same psychrometrics as v2 (Magnus/Tetens, verified correct in review).
Fixes from review:
  FIX 1: removed the `grid_res_m` parameter from build_baseline_dewpoint_field
         -- it was accepted but never used (X, Y are always passed in
         pre-built), which silently misled anyone who thought changing it
         would change resolution.
  FIX 2: added validate_humidity_field() sanity checks.
  FIX 3: centralized assumption constants (sensor noise, turbulence) so
         they're not scattered magic numbers.
"""

import numpy as np
import csv

from synthetic_thermal_map import (
    FactoryLayout, segments_intersect, add_turbulence, _blocked_mask_fast,
    ASSUMPTIONS,
)


def saturation_vapor_pressure(temp_c):
    """Magnus/Tetens saturation vapor pressure, hPa. Standard meteorological
    approximation, valid for factory-floor ambient ranges."""
    return 6.112 * np.exp((17.62 * temp_c) / (243.12 + temp_c))


def dew_point_from_rh(temp_c, rh_percent):
    es = saturation_vapor_pressure(temp_c)
    e = es * (rh_percent / 100.0)
    ln_ratio = np.log(e / 6.112)
    return 243.12 * ln_ratio / (17.62 - ln_ratio)


def relative_humidity_from_dewpoint(temp_c, dew_point_c):
    e = saturation_vapor_pressure(dew_point_c)
    es = saturation_vapor_pressure(temp_c)
    rh = 100.0 * e / es
    return np.clip(rh, 0.0, 100.0)


# Only machine types with a plausible real moisture-adding mechanism get an
# entry (industrial boilers vent/blowdown periodically; sealed motor/CNC/
# compressor loops do not add ambient moisture). Magnitudes are an explicit
# engineering assumption -- no public figure exists for plume size at a
# given distance -- centralized here rather than left as a bare literal.
MOISTURE_SOURCE_TYPES = {
    "boiler": dict(dew_point_excess_c=(2.0, 6.0), decay_m=(3.0, 5.0)),
}
AMBIENT_RH_BASELINE_RANGE = (45.0, 55.0)  # typical industrial/warehouse target band
RH_SENSOR_NOISE_PCT = 1.5


def build_baseline_dewpoint_field(layout: FactoryLayout, X, Y, ambient_temp_c,
                                   ambient_rh_percent, rng=None):
    """FIX 1: dropped the unused grid_res_m parameter -- X, Y are always
    supplied already-built by the caller (paired with the thermal field),
    so a resolution parameter here did nothing but mislead."""
    rng = rng or np.random.default_rng()
    baseline_td = dew_point_from_rh(ambient_temp_c, ambient_rh_percent)
    td_field = np.full_like(X, baseline_td, dtype=float)

    for m in layout.machines:
        if m.machine_type not in MOISTURE_SOURCE_TYPES:
            continue
        spec = MOISTURE_SOURCE_TYPES[m.machine_type]
        dp_excess = rng.uniform(*spec["dew_point_excess_c"])
        decay_m = rng.uniform(*spec["decay_m"])

        dist = np.hypot(X - m.x, Y - m.y)
        blocked = _blocked_mask_fast(X, Y, m.x, m.y, layout.walls)
        contribution = dp_excess * np.exp(-dist / decay_m)
        contribution = np.where(blocked, 0.0, contribution)  # same hard-block fix as thermal
        td_field += contribution

    return td_field


def simulate_anchor_rh_readings(layout: FactoryLayout, X, Y, true_rh_field, rng=None):
    rng = rng or np.random.default_rng()
    for a in layout.anchors:
        ix = int(round(a.x / (X[0, 1] - X[0, 0])))
        iy = int(round(a.y / (Y[1, 0] - Y[0, 0])))
        ix = np.clip(ix, 0, X.shape[1] - 1)
        iy = np.clip(iy, 0, X.shape[0] - 1)
        a.true_rh_reading = float(np.clip(true_rh_field[iy, ix] + rng.normal(0, RH_SENSOR_NOISE_PCT), 0, 100))


def idw_residual_correction_rh(layout: FactoryLayout, X, Y, baseline_rh_field, power=None):
    power = power if power is not None else ASSUMPTIONS["idw_power"]
    if not layout.anchors:
        return baseline_rh_field
    residuals = []
    for a in layout.anchors:
        ix = int(round(a.x / (X[0, 1] - X[0, 0])))
        iy = int(round(a.y / (Y[1, 0] - Y[0, 0])))
        ix = np.clip(ix, 0, X.shape[1] - 1)
        iy = np.clip(iy, 0, X.shape[0] - 1)
        residuals.append(a.true_rh_reading - baseline_rh_field[iy, ix])
    correction = np.zeros_like(baseline_rh_field)
    weight_sum = np.zeros_like(baseline_rh_field)
    for a, r in zip(layout.anchors, residuals):
        d = np.hypot(X - a.x, Y - a.y)
        d = np.maximum(d, 1e-6)
        w = 1.0 / (d ** power)
        correction += w * r
        weight_sum += w
    correction /= weight_sum
    return np.clip(baseline_rh_field + correction, 0.0, 100.0)


def generate_humidity_map(layout: FactoryLayout, X, Y, temp_field, seed=None, rng=None):
    rng = rng if rng is not None else np.random.default_rng(seed)
    ambient_rh = rng.uniform(*AMBIENT_RH_BASELINE_RANGE)

    td_field = build_baseline_dewpoint_field(
        layout, X, Y, ambient_temp_c=layout.ambient_baseline_c,
        ambient_rh_percent=ambient_rh, rng=rng,
    )
    rh_field = relative_humidity_from_dewpoint(temp_field, td_field)
    simulate_anchor_rh_readings(layout, X, Y, rh_field, rng=rng)
    calibrated = idw_residual_correction_rh(layout, X, Y, rh_field)
    final = add_turbulence(calibrated, sigma=ASSUMPTIONS["turbulence_sigma_cells"],
                            magnitude=1.5, rng=rng)
    return np.clip(final, 0.0, 100.0)


def validate_humidity_field(rh_field):
    """FIX 2: basic sanity checks -- catches degenerate/saturated fields
    or NaNs before they get saved as if they were good data."""
    report = {
        "has_nan": bool(np.isnan(rh_field).any()),
        "min_pct": float(rh_field.min()),
        "max_pct": float(rh_field.max()),
    }
    report["plausible_range"] = 5.0 <= report["min_pct"] and report["max_pct"] <= 100.0
    report["not_degenerate"] = (report["max_pct"] - report["min_pct"]) > 1.0
    ok = (not report["has_nan"]) and report["plausible_range"] and report["not_degenerate"]
    return ok, report


def save_csv(X, Y, field_arr, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x_m", "y_m", "rh_percent"])
        for iy in range(field_arr.shape[0]):
            for ix in range(field_arr.shape[1]):
                w.writerow([round(float(X[iy, ix]), 2), round(float(Y[iy, ix]), 2), round(float(field_arr[iy, ix]), 2)])
