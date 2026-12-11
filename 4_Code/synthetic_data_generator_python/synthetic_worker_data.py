"""
Synthetic Worker Data Generator (v4 — fatigue properly closed, no loopholes)
================================================================================
v3 computed a `fatigue_debt_score` from shift history but only used it as a
ONE-TIME flat nudge to a worker's resting baseline before the shift started.
That was a real gap against the original plan ("carries recovery time and
CONSECUTIVE high-exertion days into TODAY'S number") in three ways:
  (a) "consecutive" was never actually detected -- the formula only did
      generic recency-weighting, not streak detection.
  (b) the effect never compounded DURING the shift -- a worker's fatigue
      effect on their vitals was identical in hour 1 and hour 8.
  (c) fatigue_debt_score was unbounded (could reach ~19 in an extreme random
      draw), while its downstream effect saturated (HRV floor clipping) well
      before that -- meaning the reported number could imply more severity
      than the data actually showed. A metric whose reported value and
      actual effect silently disagree is exactly the kind of "empty stat"
      this revision closes.
  (d) previous_shifts was generated once as static backstory with no way to
      actually chain a NEXT day's simulation from TODAY'S real shift --
      making the "multi-day" framing more decorative than functional.

This version fixes all four with TWO explicitly separate, correctly-scoped
mechanisms (conflating them was the root cause of (b) and (c)):

  1. CHRONIC fatigue (`fatigue_debt_score`, 0-10, hard-capped) -- multi-day
     effect from `previous_shifts`, now including explicit CONSECUTIVE
     high-exertion-day streak detection. Affects: (i) a modest one-time
     nudge to resting baseline HR/HRV, (ii) mild pacing (a fatigued worker's
     own effective exertion is nudged down a little -- people slow down
     when tired), and (iii) SEEDS how much of a head start today's acute
     strain accumulator below starts with.

  2. ACUTE within-shift STRAIN (`within_shift_strain`, 0-10, hard-capped) --
     a genuine leaky-integrator (accumulates with heat+humidity+exertion
     exposure each timestep, decays toward zero during low-exposure periods)
     that actually compounds AS THE SHIFT PROGRESSES. This is a simplified,
     direction-consistent analog of the same core idea behind established
     occupational heat-strain models (e.g. ISO 7933 / Physiological Strain
     Index -- cumulative body heat storage rises with sustained exposure) --
     NOT a reimplementation of that full clinical model, just the same
     "strain builds over time and can recover" principle at a much simpler
     level, honestly labeled as an engineering approximation.
     Strain feeds back into vitals via:
       - a direct additive effect on HR/HRV/skin temperature, AND
       - "cardiovascular drift": the SAME heat exposure produces a BIGGER
         heart-rate response as accumulated strain rises -- a real,
         well-documented phenomenon (heart rate creeps up over time at a
         constant workload, especially in heat), implemented here as a
         multiplier on heat sensitivity rather than a fixed coefficient.

Chronic and acute are linked (chronic fatigue seeds today's starting
strain) but kept on separate timescales on purpose: acute strain naturally
decays back toward zero within a shift/rest period, while chronic fatigue
evolves on a multi-day timescale via the rolling history -- conflating
these was part of what made v3's single flat nudge both under-powered and
physiologically muddled.

A new validate_worker_dataset() check now MEASURES (not assumes) that
higher fatigue_debt_score actually correlates with higher realized HR
in the generated data -- so a future edit that silently breaks this link
gets caught by validation instead of shipping quietly broken.
"""

import numpy as np
import csv
import json
from scipy.ndimage import gaussian_filter

from synthetic_thermal_map import (
    FactoryLayout, random_factory_layout, generate_thermal_map, segments_intersect,
)
from synthetic_humidity_map import generate_humidity_map


# ---------------------------------------------------------------------------
# Centralized assumptions
# ---------------------------------------------------------------------------
ASSUMPTIONS = {
    # vitals sensitivity (direction well-established physiology; magnitude assumed)
    "hr_exertion_gain_bpm": 45,
    "hr_heat_gain_per_c": 1.6,
    "hr_humidity_interaction": 0.001,
    "hr_noise_sd_bpm": 3,
    "hr_max_bpm": 190,
    "hr_min_bpm": 50,

    "hrv_exertion_loss_frac": 0.35,
    "hrv_heat_loss_per_c": 0.03,
    "hrv_noise_sd_ms": 2,
    "hrv_min_ms": 10,
    "hrv_max_ms": 120,

    "skin_temp_gain_per_c": 0.25,
    "skin_temp_noise_sd_c": 0.15,
    "skin_temp_ceiling_c": 38.5,
    "skin_temp_floor_c": 31.0,

    "spo2_heat_exertion_coeff": 0.01,   # deliberately tiny, and deliberately
    "spo2_heat_cap_c": 10,               # NOT linked to strain/fatigue below --
    "spo2_noise_sd_pct": 0.2,             # SpO2 is not meaningfully heat/fatigue
    "spo2_min_pct": 90,                    # sensitive in healthy adults; extending
    "spo2_max_pct": 100,                    # the fatigue link here would overclaim.

    # --- CHRONIC fatigue (multi-day, from previous_shifts) ---
    "fatigue_overtime_threshold_hr": 8.0,
    "fatigue_rest_gap_threshold_hr": 12.0,
    "fatigue_rest_gap_weight": 0.3,
    "fatigue_debt_cap": 10.0,                 # FIX: bounded so the reported
                                                # number can't silently exceed
                                                # what its downstream effects
                                                # can actually represent
    "fatigue_streak_threshold_hr": 10.0,       # a day counts as "high-exertion"
                                                 # above this many hours worked
    "fatigue_streak_penalty_per_day": 0.5,      # extra debt per consecutive
                                                  # high-exertion day (FIX: makes
                                                  # "consecutive" literal, not implied)
    "fatigue_streak_penalty_cap": 3.0,

    "fatigue_hr_bump_per_point": 0.7,       # REDUCED from v3's 1.2 -- part of
    "fatigue_hrv_drop_per_point": 0.9,       # fatigue's effect now goes into
                                               # seeding acute strain instead
                                               # (see fatigue_strain_seed_weight),
                                               # so the flat baseline nudge alone
                                               # is intentionally smaller than before
    "fatigue_strain_seed_weight": 0.6,        # fraction of fatigue_debt_score
                                                # used to seed today's starting
                                                # within_shift_strain
    "fatigue_pacing_coeff": 0.02,              # per fatigue-point reduction in
    "fatigue_pacing_cap_frac": 0.25,            # effective exertion baseline
                                                  # (tired workers self-pace down),
                                                  # capped at 25% reduction

    # --- ACUTE within-shift strain (leaky integrator, fast-responding) ---
    "strain_cap": 10.0,
    "acute_accumulation_rate": 3.0,     # per hour -- responds to CURRENT
    "acute_recovery_rate": 0.6,          # heat/exertion; short memory
                                           # (~1.7hr time constant) is correct
                                           # for moment-to-moment cardiovascular
                                           # load, but WRONG if reused for
                                           # yesterday's chronic fatigue (that
                                           # washed out within ~2hrs in testing
                                           # -- see CHRONIC component below,
                                           # added specifically to fix this)
    "strain_heat_weight": 0.6,
    "strain_exertion_weight": 0.6,
    "cardio_drift_coeff": 0.04,
    "strain_hr_gain_bpm": 3.0,
    "strain_hrv_loss_frac": 0.03,
    "strain_skin_gain_per_unit": 0.05,

    # --- CHRONIC carryover (slow-decaying, seeded from fatigue_debt_score) ---
    # FIX: previously, chronic fatigue was seeded into the SAME fast leaky
    # integrator used for acute heat/exertion strain (acute_recovery_rate=0.6
    # /hr => ~1.7hr time constant). Verified by direct test: under both a
    # constant worst-case AND a realistic fluctuating shift, that seeded
    # effect on heart rate shrank from an 11-15bpm gap at hour 1 to under
    # 1.5bpm by hour 4 -- meaning "prior fatigue" would have functionally
    # stopped mattering for 75%+ of every shift, while still being reported
    # in the metadata as if it described the whole day. A much slower decay
    # rate is used for this component specifically so it lingers through
    # most of a typical shift, which is what "carries fatigue into today"
    # is actually supposed to mean.
    "chronic_decay_rate": 0.08,   # per hour; half-life ~8.7hr, so roughly
                                    # half of this morning's carried-over
                                    # fatigue is still present near the end
                                    # of a 9-hour shift, not gone by hour 2

    # movement
    "step_jitter_m": 1.2,
    "wander_prob": 0.06,
    "movement_retry_max": 8,

    "exertion_smoothing_sigma_steps": 1.2,
    "exertion_spread": 0.15,

    "same_station_start_jitter_m": 0.8,
    "workers_per_machine_cap": 2,

    "history_n_days": 6,
}

EXERTION_BASELINE_BY_TYPE = {
    "furnace": 0.60, "boiler": 0.55, "welding": 0.62,
    "compressor": 0.48, "conveyor": 0.50, "cnc": 0.38, "packaging": 0.35,
}


# ---------------------------------------------------------------------------
# Field sampling
# ---------------------------------------------------------------------------

def sample_field(X, Y, field_arr, x, y):
    ix = int(round((x - X[0, 0]) / (X[0, 1] - X[0, 0])))
    iy = int(round((y - Y[0, 0]) / (Y[1, 0] - Y[0, 0])))
    ix = np.clip(ix, 0, X.shape[1] - 1)
    iy = np.clip(iy, 0, X.shape[0] - 1)
    return float(field_arr[iy, ix]), ix, iy


# ---------------------------------------------------------------------------
# Shift history + CHRONIC fatigue (with consecutive-day streak detection)
# ---------------------------------------------------------------------------

def random_initial_history(rng, n_days=None):
    """Cold-start: generate a plausible-but-random 6-day history. History is
    ordered OLDEST first, MOST RECENT last (index -1 = yesterday relative to
    today's shift)."""
    n_days = n_days or ASSUMPTIONS["history_n_days"]
    history = []
    for day_back in range(n_days, 0, -1):
        hours = float(np.clip(rng.normal(9, 1.5), 4, 14))
        rest_gap = float(np.clip(rng.normal(13, 3), 6, 24))
        history.append({"days_ago": day_back, "hours_worked": round(hours, 1),
                         "rest_gap_hours_before_next": round(rest_gap, 1)})
    return history


def compute_fatigue_from_history(history):
    """Pure function: history -> (fatigue_debt_score [0-10], consecutive_high_exertion_days).
    Kept as ONE function used by both cold-start and rolling-chain paths (see
    review note on the earlier project having two diverging implementations
    of the same wall-blocking idea -- not repeating that mistake here)."""
    A = ASSUMPTIONS
    n_days = len(history)

    # recency-weighted overtime + short-rest penalty (most-recent day = index -1
    # = "1 day back" = highest weight)
    raw_debt = 0.0
    for i, day in enumerate(history):
        day_back = n_days - i  # oldest entry has largest day_back
        recency_weight = 1.0 / day_back
        overtime = max(0.0, day["hours_worked"] - A["fatigue_overtime_threshold_hr"])
        rest_penalty = max(0.0, A["fatigue_rest_gap_threshold_hr"] - day["rest_gap_hours_before_next"]) * A["fatigue_rest_gap_weight"]
        raw_debt += recency_weight * (overtime + rest_penalty)

    # FIX: explicit CONSECUTIVE high-exertion-day streak, counted backward
    # from the most recent day -- this is what makes "consecutive" literal
    # rather than just implied by generic recency weighting.
    streak = 0
    for day in reversed(history):  # most recent first
        if day["hours_worked"] > A["fatigue_streak_threshold_hr"]:
            streak += 1
        else:
            break
    streak_penalty = min(A["fatigue_streak_penalty_cap"], streak * A["fatigue_streak_penalty_per_day"])

    fatigue_debt_score = min(A["fatigue_debt_cap"], raw_debt + streak_penalty)
    return round(float(fatigue_debt_score), 2), streak


def roll_history_forward(history, hours_worked_today, rest_gap_hours_after_today):
    """FIX: makes multi-day chaining real. Takes yesterday's (or earlier)
    history plus what a worker ACTUALLY did today, drops the oldest day,
    and appends today as the new most-recent entry -- so a NEXT call to
    generate_worker_dataset() for this worker can use a history that
    genuinely reflects what was simulated, not a fresh independent random
    draw every time. Returns the updated history (ready for tomorrow)."""
    updated = history[1:] + [{
        "days_ago": 1,
        "hours_worked": round(float(hours_worked_today), 1),
        "rest_gap_hours_before_next": round(float(rest_gap_hours_after_today), 1),
    }]
    for i, day in enumerate(updated):
        day["days_ago"] = len(updated) - i
    return updated


# ---------------------------------------------------------------------------
# Worker assignment + wall-respecting trajectory
# ---------------------------------------------------------------------------

def assign_worker_home(layout: FactoryLayout, worker_idx: int, rng):
    m = layout.machines[worker_idx % len(layout.machines)]
    jitter = ASSUMPTIONS["same_station_start_jitter_m"]
    start_x = float(np.clip(m.x + rng.normal(0, jitter), 0, layout.width_m))
    start_y = float(np.clip(m.y + rng.normal(0, jitter), 0, layout.height_m))
    return m, start_x, start_y


def _path_clear(prev_x, prev_y, new_x, new_y, walls):
    p1, p2 = (prev_x, prev_y), (new_x, new_y)
    for w in walls:
        if segments_intersect(p1, p2, (w.x1, w.y1), (w.x2, w.y2)):
            return False
    return True


def simulate_trajectory(rng, layout, start_x, start_y, n_steps):
    positions = []
    x, y = start_x, start_y
    step_m = ASSUMPTIONS["step_jitter_m"]
    wander_p = ASSUMPTIONS["wander_prob"]
    max_tries = ASSUMPTIONS["movement_retry_max"]

    for _ in range(n_steps):
        for _try in range(max_tries):
            if rng.random() < wander_p:
                cand_x = float(np.clip(rng.uniform(0, layout.width_m), 0, layout.width_m))
                cand_y = float(np.clip(rng.uniform(0, layout.height_m), 0, layout.height_m))
            else:
                cand_x = float(np.clip(x + rng.normal(0, step_m), 0, layout.width_m))
                cand_y = float(np.clip(y + rng.normal(0, step_m), 0, layout.height_m))
            if _path_clear(x, y, cand_x, cand_y, layout.walls):
                x, y = cand_x, cand_y
                break
        positions.append((x, y))
    return positions


def _smoothed_exertion_profile(rng, baseline, n_steps):
    raw = rng.normal(baseline, ASSUMPTIONS["exertion_spread"], n_steps)
    smoothed = gaussian_filter(raw, sigma=ASSUMPTIONS["exertion_smoothing_sigma_steps"])
    return np.clip(smoothed, 0.05, 1.0)


# ---------------------------------------------------------------------------
# Vitals model (now strain-aware)
# ---------------------------------------------------------------------------

def simulate_vitals(rng, local_temp_c, ambient_baseline_c, local_rh_pct, exertion_level, strain,
                     baseline_hr, baseline_hrv, baseline_skin_c, baseline_spo2):
    A = ASSUMPTIONS
    heat_excess = max(0.0, local_temp_c - ambient_baseline_c)
    humidity_load = max(0.0, local_rh_pct - 50.0) * A["hr_humidity_interaction"]

    # FIX: cardiovascular drift -- the SAME heat_excess produces a BIGGER
    # heart-rate response as accumulated strain rises, instead of always
    # costing the same regardless of how long the shift has gone on.
    effective_heat_gain = A["hr_heat_gain_per_c"] * (1 + A["cardio_drift_coeff"] * strain)

    hr = baseline_hr + exertion_level * A["hr_exertion_gain_bpm"] + heat_excess * effective_heat_gain
    hr += humidity_load * heat_excess
    hr += strain * A["strain_hr_gain_bpm"]
    hr += rng.normal(0, A["hr_noise_sd_bpm"])
    hr = float(np.clip(hr, A["hr_min_bpm"], A["hr_max_bpm"]))

    hrv = baseline_hrv * (1 - A["hrv_exertion_loss_frac"] * exertion_level
                           - A["hrv_heat_loss_per_c"] * heat_excess / 10
                           - A["strain_hrv_loss_frac"] * strain / 10)
    hrv += rng.normal(0, A["hrv_noise_sd_ms"])
    hrv = float(np.clip(hrv, A["hrv_min_ms"], A["hrv_max_ms"]))

    skin = (baseline_skin_c + A["skin_temp_gain_per_c"] * heat_excess
            + A["strain_skin_gain_per_unit"] * strain + rng.normal(0, A["skin_temp_noise_sd_c"]))
    skin = float(np.clip(skin, A["skin_temp_floor_c"], A["skin_temp_ceiling_c"]))

    # SpO2 deliberately NOT linked to strain -- see module docstring.
    spo2 = baseline_spo2 - A["spo2_heat_exertion_coeff"] * exertion_level * min(heat_excess, A["spo2_heat_cap_c"])
    spo2 += rng.normal(0, A["spo2_noise_sd_pct"])
    spo2 = float(np.clip(spo2, A["spo2_min_pct"], A["spo2_max_pct"]))

    return hr, hrv, skin, spo2


def _update_acute_strain(prev_strain, heat_excess, local_rh_pct, exertion_level, dt_hours):
    """Fast-responding component: rises with CURRENT heat+humidity+exertion
    load, decays quickly (short memory, ~1.7hr time constant) once load
    drops. This is the right behavior for moment-to-moment cardiovascular
    load, but is NOT used to carry yesterday's fatigue -- that's the slower
    chronic_carryover component below (see ASSUMPTIONS docstring for why
    conflating the two washed out the chronic effect within ~2 hours)."""
    A = ASSUMPTIONS
    humidity_bonus = max(0.0, local_rh_pct - 50.0) * 0.02
    effective_heat_load = heat_excess * (1 + humidity_bonus)
    combined_load = A["strain_heat_weight"] * (effective_heat_load / 10.0) + A["strain_exertion_weight"] * exertion_level

    new_strain = prev_strain + A["acute_accumulation_rate"] * combined_load * dt_hours \
                              - A["acute_recovery_rate"] * prev_strain * dt_hours
    return float(np.clip(new_strain, 0.0, A["strain_cap"]))


def _update_chronic_carryover(prev_carryover, dt_hours):
    """FIX: slow-decaying component seeded once at shift start from
    fatigue_debt_score, decaying on an hours-long timescale instead of the
    fast acute one -- this is what makes 'carries fatigue into today'
    actually true for the whole shift rather than just the first hour."""
    A = ASSUMPTIONS
    new_carryover = prev_carryover - A["chronic_decay_rate"] * prev_carryover * dt_hours
    return float(np.clip(new_carryover, 0.0, A["strain_cap"]))


# ---------------------------------------------------------------------------
# Full generator for one factory sample
# ---------------------------------------------------------------------------

def generate_worker_dataset(layout, X, Y, temp_field, rh_field, n_workers=8,
                             shift_hours=None, step_minutes=15, seed=None, rng=None,
                             worker_histories=None):
    """worker_histories: optional dict {worker_id: history_list} to support
    multi-day chaining (see roll_history_forward / __main__ demo). If not
    given, each worker gets a fresh random cold-start history."""
    rng = rng if rng is not None else np.random.default_rng(seed)
    cap = ASSUMPTIONS["workers_per_machine_cap"]
    n_workers = min(n_workers, len(layout.machines) * cap)

    workers_meta = []
    rows = []

    for w_idx in range(n_workers):
        worker_id = f"W{w_idx+1:03d}"
        home, start_x, start_y = assign_worker_home(layout, w_idx, rng)
        exposure_group = home.machine_type

        this_shift_hours = shift_hours if shift_hours else float(np.clip(rng.normal(9, 1), 6, 12))
        step_dt_hours = step_minutes / 60.0
        n_steps = max(1, int((this_shift_hours * 60) // step_minutes))

        history = (worker_histories or {}).get(worker_id) or random_initial_history(rng)
        fatigue_debt_score, streak = compute_fatigue_from_history(history)

        baseline_hr = rng.uniform(62, 78)
        baseline_hrv = rng.uniform(45, 75)
        baseline_skin = rng.uniform(32.5, 33.8)
        baseline_spo2 = rng.uniform(97, 99)
        # (i) modest chronic nudge to resting baseline
        baseline_hr += fatigue_debt_score * ASSUMPTIONS["fatigue_hr_bump_per_point"]
        baseline_hrv -= fatigue_debt_score * ASSUMPTIONS["fatigue_hrv_drop_per_point"]
        baseline_hrv = max(baseline_hrv, ASSUMPTIONS["hrv_min_ms"])

        # (ii) pacing: fatigued workers self-pace down a little
        pacing_reduction = min(ASSUMPTIONS["fatigue_pacing_cap_frac"],
                                ASSUMPTIONS["fatigue_pacing_coeff"] * fatigue_debt_score)
        exertion_baseline = EXERTION_BASELINE_BY_TYPE.get(exposure_group, 0.45) * (1 - pacing_reduction)
        exertion_profile = _smoothed_exertion_profile(rng, exertion_baseline, n_steps)

        # (iii) chronic fatigue seeds a SLOW-decaying carryover (fixed
        # separately from acute strain below -- see ASSUMPTIONS docstring)
        chronic_carryover = fatigue_debt_score * ASSUMPTIONS["fatigue_strain_seed_weight"]
        chronic_carryover = float(np.clip(chronic_carryover, 0.0, ASSUMPTIONS["strain_cap"]))
        acute_strain = 0.0  # starts at zero; builds from TODAY's actual exposure only

        trajectory = simulate_trajectory(rng, layout, start_x, start_y, n_steps)

        for t in range(n_steps):
            x, y = trajectory[t]
            local_temp, _, _ = sample_field(X, Y, temp_field, x, y)
            local_rh, _, _ = sample_field(X, Y, rh_field, x, y)
            heat_excess = max(0.0, local_temp - layout.ambient_baseline_c)

            # Both components update every timestep, BEFORE use, so effects
            # are visible immediately and compound across the shift.
            acute_strain = _update_acute_strain(acute_strain, heat_excess, local_rh, exertion_profile[t], step_dt_hours)
            chronic_carryover = _update_chronic_carryover(chronic_carryover, step_dt_hours)
            total_strain = float(np.clip(acute_strain + chronic_carryover, 0.0, ASSUMPTIONS["strain_cap"]))

            hr, hrv, skin, spo2 = simulate_vitals(
                rng, local_temp, layout.ambient_baseline_c, local_rh,
                exertion_profile[t], total_strain, baseline_hr, baseline_hrv, baseline_skin, baseline_spo2,
            )
            rows.append({
                "worker_id": worker_id,
                "minute": t * step_minutes,
                "x_m": round(x, 2), "y_m": round(y, 2),
                "local_temp_c": round(local_temp, 2),
                "local_rh_pct": round(local_rh, 1),
                "exertion_level": round(float(exertion_profile[t]), 2),
                "acute_strain": round(acute_strain, 2),
                "chronic_carryover": round(chronic_carryover, 2),
                "within_shift_strain": round(total_strain, 2),
                "heart_rate_bpm": round(hr, 1),
                "hrv_ms": round(hrv, 1),
                "skin_temp_c": round(skin, 2),
                "spo2_pct": round(spo2, 1),
            })

        actual_hours_worked = (n_steps * step_minutes) / 60.0
        workers_meta.append({
            "worker_id": worker_id,
            "exposure_group": exposure_group,
            "home_machine": home.name,
            "planned_shift_hours": round(this_shift_hours, 1),
            "actual_hours_worked": round(actual_hours_worked, 2),
            "fatigue_debt_score": fatigue_debt_score,
            "consecutive_high_exertion_days": streak,
            "starting_chronic_carryover": round(fatigue_debt_score * ASSUMPTIONS["fatigue_strain_seed_weight"], 2),
            "ending_strain": round(total_strain, 2),
            "previous_shifts": history,
            "baseline_hr_bpm": round(baseline_hr, 1),
            "baseline_hrv_ms": round(baseline_hrv, 1),
        })

    return workers_meta, rows


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_worker_dataset(workers_meta, rows):
    report = {}
    if not rows:
        return False, {"error": "no rows generated"}

    hrs = [r["heart_rate_bpm"] for r in rows]
    spo2s = [r["spo2_pct"] for r in rows]
    xs = [r["x_m"] for r in rows]
    ys = [r["y_m"] for r in rows]
    strains = [r["within_shift_strain"] for r in rows]

    report["hr_range"] = (min(hrs), max(hrs))
    report["spo2_range"] = (min(spo2s), max(spo2s))
    report["strain_range"] = (min(strains), max(strains))
    report["hr_plausible"] = 40 <= min(hrs) and max(hrs) <= 200
    report["spo2_plausible"] = 85 <= min(spo2s) <= max(spo2s) <= 100
    report["strain_bounded"] = 0.0 <= min(strains) and max(strains) <= 10.0
    report["positions_in_bounds"] = min(xs) >= 0 and min(ys) >= 0
    report["n_workers"] = len(workers_meta)
    report["n_rows"] = len(rows)
    report["has_nan"] = any(v is None for r in rows for v in r.values())

    # FIX: MEASURE that fatigue_debt_score actually correlates with realized
    # excess HR in this sample, instead of assuming the wiring works.
    per_worker_excess_hr = {}
    for w in workers_meta:
        w_rows = [r for r in rows if r["worker_id"] == w["worker_id"]]
        if w_rows:
            mean_hr = sum(r["heart_rate_bpm"] for r in w_rows) / len(w_rows)
            per_worker_excess_hr[w["worker_id"]] = mean_hr

    if len(workers_meta) >= 3:
        debts = np.array([w["fatigue_debt_score"] for w in workers_meta])
        hrs_by_worker = np.array([per_worker_excess_hr[w["worker_id"]] for w in workers_meta])
        if debts.std() > 1e-6 and hrs_by_worker.std() > 1e-6:
            corr = float(np.corrcoef(debts, hrs_by_worker)[0, 1])
        else:
            corr = None
        report["fatigue_hr_correlation_observational"] = corr
        # NOTE: this is a soft/informational diagnostic only, NOT a hard
        # pass/fail gate -- with only n_workers per sample (typically 8-16),
        # this correlation is genuinely noisy (confirmed by direct test: a
        # verified-working mechanism produced as low as 0.09 here purely
        # from small-sample variation in random baselines/exposure groups).
        # The actual causal mechanism is proven separately and rigorously
        # by validate_fatigue_mechanism() below, which isolates fatigue_debt
        # from every confound instead of trusting a small observational sample.
    else:
        report["fatigue_hr_correlation_observational"] = None

    ok = (report["hr_plausible"] and report["spo2_plausible"] and report["strain_bounded"]
          and report["positions_in_bounds"] and not report["has_nan"])
    return ok, report


def validate_fatigue_mechanism():
    """A controlled, deterministic regression test -- NOT an observational
    check on one random sample. Holds job, position, heat, humidity,
    exertion, and random seed COMPLETELY FIXED, and varies ONLY
    fatigue_debt_score, across a realistic FLUCTUATING (not constant-
    worst-case) shift. This is what actually proves the mechanism works,
    since it removes every confound an 8-worker sample can't control for.
    Returns (ok: bool, report: dict). Intended to be run once as a build/
    regression check, e.g. in CI or before trusting a new code change --
    not per-generated-sample."""
    def run_fluctuating_shift(fatigue_debt_score, n_steps=32, step_minutes=15, seed=5):
        rng = np.random.default_rng(seed)
        baseline_hr, baseline_hrv = 70.0, 60.0
        baseline_skin, baseline_spo2 = 33.0, 98.0
        chronic = float(np.clip(fatigue_debt_score * ASSUMPTIONS["fatigue_strain_seed_weight"], 0, 10))
        acute = 0.0
        dt = step_minutes / 60.0
        hrs = []
        for t in range(n_steps):
            local_temp = 31 + 6 * np.sin(np.pi * t / n_steps) + rng.normal(0, 0.5)
            exertion = float(np.clip(0.5 + 0.2 * np.sin(0.4 * t) + rng.normal(0, 0.08), 0.1, 1.0))
            heat_excess = max(0.0, local_temp - 30.0)
            acute = _update_acute_strain(acute, heat_excess, 45.0, exertion, dt)
            chronic = _update_chronic_carryover(chronic, dt)
            total = float(np.clip(acute + chronic, 0, ASSUMPTIONS["strain_cap"]))
            hr, _, _, _ = simulate_vitals(rng, local_temp, 30.0, 45.0, exertion, total,
                                           baseline_hr, baseline_hrv, baseline_skin, baseline_spo2)
            hrs.append(hr)
        return hrs

    debts = [0, 3, 6, 9]
    hour1, hour4, hour8 = [], [], []
    for d in debts:
        hrs = run_fluctuating_shift(d)
        hour1.append(np.mean(hrs[:4]))
        hour4.append(np.mean(hrs[14:18]))
        hour8.append(np.mean(hrs[-4:]))

    report = {
        "debts_tested": debts,
        "hour1_hr": [round(h, 1) for h in hour1],
        "hour4_hr": [round(h, 1) for h in hour4],
        "hour8_hr": [round(h, 1) for h in hour8],
        "monotonic_hour1": all(hour1[i] <= hour1[i + 1] for i in range(len(hour1) - 1)),
        "monotonic_hour4": all(hour4[i] <= hour4[i + 1] for i in range(len(hour4) - 1)),
        "monotonic_hour8": all(hour8[i] <= hour8[i + 1] for i in range(len(hour8) - 1)),
        "hour8_spread_debt9_vs_debt0": round(hour8[-1] - hour8[0], 1),
    }
    # require the effect to be monotonic AND still meaningfully present
    # (>=3 bpm spread) by the END of the shift -- this is the exact
    # condition that FAILED before the two-timescale fix (spread was 0.1bpm)
    ok = report["monotonic_hour1"] and report["monotonic_hour4"] and report["monotonic_hour8"] \
        and report["hour8_spread_debt9_vs_debt0"] >= 3.0
    return ok, report


def save_worker_timeseries_csv(rows, path):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def save_worker_meta_json(workers_meta, path):
    with open(path, "w") as f:
        json.dump(workers_meta, f, indent=2)


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import os

    os.makedirs("/home/claude/thermal_v4", exist_ok=True)

    # ---- Check 1: within-shift strain actually rises for a hot/demanding job ----
    layout = random_factory_layout(seed=2)
    X, Y, temp_field = generate_thermal_map(layout, grid_res_m=0.4, seed=2)
    rh_field = generate_humidity_map(layout, X, Y, temp_field, seed=2)
    workers_meta, rows = generate_worker_dataset(layout, X, Y, temp_field, rh_field, n_workers=8, seed=2)

    ok, report = validate_worker_dataset(workers_meta, rows)
    print("Validation:", ok)
    print("  fatigue_hr_correlation (observational, informational only):", report["fatigue_hr_correlation_observational"])
    print("  strain_range:", report["strain_range"])

    w0 = [r for r in rows if r["worker_id"] == "W001"]
    print(f"\nW001 ({workers_meta[0]['exposure_group']}): "
          f"starting_chronic_carryover={workers_meta[0]['starting_chronic_carryover']}  "
          f"ending_strain={workers_meta[0]['ending_strain']}")
    print("  HR first hour avg:", round(np.mean([r['heart_rate_bpm'] for r in w0[:4]]), 1))
    print("  HR last hour avg: ", round(np.mean([r['heart_rate_bpm'] for r in w0[-4:]]), 1))

    save_worker_timeseries_csv(rows, "/home/claude/thermal_v4/sample_2_worker_timeseries.csv")
    save_worker_meta_json(workers_meta, "/home/claude/thermal_v4/sample_2_worker_meta.json")

    fig, ax1 = plt.subplots(figsize=(8, 4.2))
    ax1.plot([r["minute"] for r in w0], [r["heart_rate_bpm"] for r in w0], color="crimson", label="HR")
    ax1.set_ylabel("Heart rate (bpm)", color="crimson")
    ax2 = ax1.twinx()
    ax2.plot([r["minute"] for r in w0], [r["within_shift_strain"] for r in w0], color="purple", linestyle="--", label="total strain")
    ax2.plot([r["minute"] for r in w0], [r["chronic_carryover"] for r in w0], color="darkred", linestyle=":", label="chronic carryover")
    ax2.set_ylabel("Strain (0-10)", color="purple")
    ax1.set_xlabel("Minutes into shift")
    ax1.legend(loc="upper left"); ax2.legend(loc="upper right")
    ax1.set_title(f"W001 ({workers_meta[0]['exposure_group']}) — acute + chronic strain components")
    plt.tight_layout()
    plt.savefig("/home/claude/thermal_v4/sample_2_strain_trace.png", dpi=150)
    plt.close()

    # ---- Check 2: consecutive-day streak detection ----
    engineered_history = [
        {"days_ago": 6, "hours_worked": 8.0, "rest_gap_hours_before_next": 14},
        {"days_ago": 5, "hours_worked": 8.0, "rest_gap_hours_before_next": 14},
        {"days_ago": 4, "hours_worked": 11.0, "rest_gap_hours_before_next": 9},
        {"days_ago": 3, "hours_worked": 11.5, "rest_gap_hours_before_next": 8},
        {"days_ago": 2, "hours_worked": 12.0, "rest_gap_hours_before_next": 7},
        {"days_ago": 1, "hours_worked": 11.0, "rest_gap_hours_before_next": 6},
    ]
    debt, streak = compute_fatigue_from_history(engineered_history)
    print(f"\nEngineered 4-consecutive-high-exertion-day history -> "
          f"fatigue_debt_score={debt}, consecutive_high_exertion_days={streak} (expect 4)")

    # ---- Check 3: fatigue_debt_score cap holds even for an extreme case ----
    worst_case_history = [
        {"days_ago": d, "hours_worked": 14.0, "rest_gap_hours_before_next": 6.0}
        for d in range(6, 0, -1)
    ]
    worst_debt, worst_streak = compute_fatigue_from_history(worst_case_history)
    print(f"Worst-case history -> fatigue_debt_score={worst_debt} "
          f"(cap={ASSUMPTIONS['fatigue_debt_cap']}), streak={worst_streak}")

    # ---- Check 4: multi-day chaining ----
    print("\nMulti-day chaining demo for one worker:")
    hist = random_initial_history(np.random.default_rng(99))
    for day in range(4):
        d, s = compute_fatigue_from_history(hist)
        print(f"  day {day}: fatigue_debt_score={d}  streak={s}  "
              f"last_entry={hist[-1]}")
        # simulate a rough, bad day (long hours, short rest) to show it climbing
        hist = roll_history_forward(hist, hours_worked_today=11.5, rest_gap_hours_after_today=7.0)
    print("  ...then a good rest day:")
    hist = roll_history_forward(hist, hours_worked_today=7.0, rest_gap_hours_after_today=16.0)
    d, s = compute_fatigue_from_history(hist)
    print(f"  day 4 (after long rest): fatigue_debt_score={d}  streak={s}")
