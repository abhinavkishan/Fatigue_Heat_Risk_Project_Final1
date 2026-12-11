# Data Dictionary — Synthetic Factory Dataset (v3)

Every field below is tagged **[GROUNDED]** (backed by a cited public source
— see the source code docstrings for the specific reference) or
**[ASSUMPTION]** (an explicit engineering estimate, not measured or cited —
direction is usually physically/physiologically sound, magnitude is not).
This file exists so nobody has to read the source to know which numbers to
trust as-is and which to recalibrate first once real plant/wearable data is
available.

---

## `layout.json`

| Field | Description | Status |
|---|---|---|
| `width_m`, `height_m` | Floor dimensions (default 40m × 25m) | [ASSUMPTION] — plausible small/mid factory floor, adjust to your real facility |
| `ambient_baseline_c` | Room ambient temp with no machines running (28–32°C) | [ASSUMPTION] |
| `machines[].machine_type` | One of 7 categories, sampled by weighted prevalence | [ASSUMPTION] weights, [GROUNDED] temperature ranges per type — see `MACHINE_TYPES` docstring in `synthetic_thermal_map.py` for the specific source per type (insulation standards, NEMA motor specs, welding-arc literature) |
| `machines[].surface_temp_c` | FLIR-style casing/process reading | [GROUNDED] (label/reference only — not used in the field math) |
| `machines[].ambient_excess_c` | Air-temp rise near the machine | [ASSUMPTION] magnitude, [GROUNDED] direction/relative ordering across types |
| `machines[].decay_m` | Distance over which that excess fades | **[ASSUMPTION]** — no public dataset documents plume reach distance for factory equipment; flagged as the least-grounded number in the whole pipeline |
| `walls[]` | Line-segment partitions; topology randomly chosen per sample from 4 templates | [ASSUMPTION] |
| `anchors[].true_reading_c` / `true_rh_reading` | Simulated WBGT sensor readings (temp + RH) | derived from the field + sensor noise |

## `thermal_grid.csv` — columns: `x_m, y_m, temp_c`
Ambient air temperature at every grid cell (0.4m resolution by default).
Hard-blocked by walls (a wall-blocked cell gets **zero** contribution from
a machine, not a reduced one — see review note on the wall-leak fix).

## `humidity_grid.csv` — columns: `x_m, y_m, rh_percent`
Relative humidity, derived FROM the thermal grid via the Magnus/Tetens
psychrometric formula — **[GROUNDED]**, standard meteorological physics,
not something that changes over time. Only boilers add local moisture
(sealed equipment does not); that bump's magnitude is **[ASSUMPTION]**.

## `worker_timeseries.csv`

| Column | Description | Status |
|---|---|---|
| `x_m`, `y_m` | Position at this timestep; movement is wall-respecting (a step is rejected and retried if it would cross a wall) | [ASSUMPTION] movement model |
| `local_temp_c`, `local_rh_pct` | Sampled from the thermal/humidity grids at the worker's actual position — this is the entire point of building spatial fields instead of a flat zone average | grid-derived |
| `exertion_level` (0–1) | Temporally smoothed, with a baseline that depends on `exposure_group`, mildly reduced ("pacing") for fatigued workers | [ASSUMPTION] |
| `acute_strain` (0–10) | Fast-responding physiological load — rises with *current* heat+humidity+exertion, decays quickly (~1.7hr memory) once conditions ease | [ASSUMPTION] magnitude; grounded in the well-established *direction* of heat-strain physiology |
| `chronic_carryover` (0–10) | Slow-decaying carryover from `fatigue_debt_score`, seeded once at shift start, with an ~8.7hr half-life so it persists through most of a typical shift instead of vanishing in the first hour (see review note below — this was a real bug in the first version of this mechanic, caught and fixed) | [ASSUMPTION] |
| `within_shift_strain` | = `acute_strain + chronic_carryover`, clipped 0–10 — the combined value actually fed into the vitals formulas | derived |
| `heart_rate_bpm` | Baseline + exertion + heat (scaled by cardiovascular drift from strain) + direct strain term + noise | [ASSUMPTION] magnitudes; direction (heat/exertion/strain all raise HR, and heat "hits harder" at high accumulated strain — cardiovascular drift) is standard physiology |
| `hrv_ms` | Falls with exertion, heat, and strain | same as above |
| `skin_temp_c` | Drifts toward local ambient, nudged further by strain, capped at a thermoregulatory ceiling | [ASSUMPTION] magnitude |
| `spo2_pct` | Kept nearly flat, deliberately **not** linked to strain — SpO2 is not meaningfully heat/fatigue-sensitive in healthy adults, so leaving this link out is the physiologically correct choice, not a gap | [GROUNDED] direction |

## `worker_meta.json`

| Field | Description | Status |
|---|---|---|
| `exposure_group` | = the worker's assigned machine's type | derived |
| `previous_shifts[]` | 6-day synthetic work history (hours worked, rest gap before next shift) | [ASSUMPTION]; can now be advanced day-to-day via `roll_history_forward()` using a worker's *actual* simulated shift, instead of only ever being freshly randomized |
| `consecutive_high_exertion_days` | Explicit streak count of back-to-back >10hr days, counted from the most recent day backward | [ASSUMPTION] threshold; this is what makes "consecutive," from the original project plan, literal rather than implied |
| `fatigue_debt_score` | 0–10 (hard-capped), combining recency-weighted overtime/rest-gap penalties *and* the consecutive-day streak penalty | [ASSUMPTION] formula/weights — see `ASSUMPTIONS` in `synthetic_worker_data.py`. Capped specifically so the reported number can't exceed what its downstream effects can actually represent (a mismatch found and fixed during review) |
| `starting_chronic_carryover` | = `fatigue_debt_score × 0.6`, the seed value `chronic_carryover` starts at | derived |
| `ending_strain` | The worker's final `within_shift_strain` value at shift end | derived |
| `baseline_hr_bpm`, `baseline_hrv_ms` | Per-worker resting values, nudged by `fatigue_debt_score` | [ASSUMPTION] magnitude of the nudge |

### The fatigue/strain mechanism: what was found and fixed
An earlier version seeded `fatigue_debt_score` into the *same* fast-responding leaky integrator used for immediate heat/exertion strain. Directly tested (not assumed): under both a constant worst-case shift and a realistic fluctuating one, that seeded effect on heart rate shrank from an 11–16bpm gap in hour 1 to under 1.5bpm by hour 4 — meaning "prior fatigue" would have functionally stopped mattering for most of any shift, while still being reported in the metadata as if it described the whole day. Fixed by splitting strain into two components with different decay rates (fast *acute*, slow *chronic*). Re-tested after the fix: the fatigue-driven HR gap persists at 15.9 → 13.3 → 9.1bpm across hour 1 → 4 → 8 of a realistic fluctuating shift, and `validate_fatigue_mechanism()` — a controlled test that holds job, position, heat, and random seed fixed and varies *only* `fatigue_debt_score` — now runs as a permanent regression check confirming this monotonic relationship holds, rather than trusting a single sample's small, noisy correlation (which was directly observed to swing from −0.14 to +0.27 to +0.09 across different generated samples purely from small-sample confounds, even with a verified-working mechanism underneath).

## `validation_report.json`
Every sample is checked before being trusted:
- Thermal: no NaNs, temps within 15–80°C, wall-blocking approximation agrees with an exact per-cell check >90% of the time
- Humidity: no NaNs, RH within 5–100%, field is not degenerate (has real variation, not flat)
- Worker: HR within 40–200bpm, SpO2 within 85–100%, strain bounded 0–10, all positions inside floor bounds, no missing values
- **Fatigue mechanism** (`validate_fatigue_mechanism()`, run once as a build-level check, not per-sample): the fatigue-debt-to-heart-rate relationship is monotonic at hour 1, hour 4, *and* hour 8 of a controlled shift, with the hour-8 gap between zero and maximum fatigue debt still ≥3bpm — catches exactly the kind of "effect washes out" regression found during this review

A sample that fails any check is still saved (for debugging) but is marked
`"overall_valid": false` — check this field before using a sample for
training rather than assuming every generated sample is automatically good.

---

## Known remaining limitations (stated, not hidden)
- `decay_m` (heat/moisture plume reach) is the one number with no public
  source at all — recalibrate this first if real sensor data becomes available.
- Wall blocking is now "hard" (zero leakage) rather than partial — real
  walls do conduct/re-radiate some heat, so this slightly *undercounts*
  heat transfer across partitions. This is a deliberate, conservative
  simplification, not an oversight.
- Worker movement is a random walk near a home station, not a realistic
  path along real factory aisles — it respects walls but doesn't route
  around them intelligently.
- Vitals formulas are direction-correct, magnitude-assumed physiology, not
  a clinically validated model — appropriate for a synthetic proof-of-concept
  dataset, not for any real health-monitoring claim.
