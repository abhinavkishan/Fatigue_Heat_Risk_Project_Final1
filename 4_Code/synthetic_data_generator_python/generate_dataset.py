"""
Full Synthetic Factory Dataset Generator — orchestrator (v3)
================================================================
FIX (review item #8): every pipeline stage previously reseeded from the
SAME integer (np.random.default_rng(seed) called fresh in layout, thermal,
humidity, and worker generation). That happened to produce different
numbers because each stage's call sequence differs -- but relying on
"different call order will decorrelate them" is fragile, not a guarantee
of statistical independence. This orchestrator instead uses numpy's
documented SeedSequence.spawn() method to derive four PROVABLY independent
child random streams from one top-level seed, and passes an explicit `rng`
into each stage (all four generator functions now accept `rng=` directly
for exactly this purpose).

This is also the single entry point review item #12 asked for: one
function call produces a fully validated, fully paired thermal + humidity
+ worker dataset, with a pass/fail report for every validation check
before anything is saved.
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt

from synthetic_thermal_map import (
    random_factory_layout, generate_thermal_map, validate_thermal_field,
    save_csv as save_thermal_csv, save_layout_json,
)
from synthetic_humidity_map import (
    generate_humidity_map, validate_humidity_field, save_csv as save_humidity_csv,
)
from synthetic_worker_data import (
    generate_worker_dataset, validate_worker_dataset,
    save_worker_timeseries_csv, save_worker_meta_json,
)


def generate_full_sample(seed: int, out_dir: str, width_m=40, height_m=25,
                          n_machines=8, n_anchors=3, n_workers=8, grid_res_m=0.4,
                          make_plots=True):
    """Generates one complete, paired, validated synthetic factory sample:
    layout -> thermal field -> humidity field -> worker vitals/positions.
    Returns a dict summarizing every validation check that ran."""

    os.makedirs(out_dir, exist_ok=True)

    # Independent child streams -- this is the fix for shared-seed fragility.
    seed_seq = np.random.SeedSequence(seed)
    rng_layout, rng_thermal, rng_humidity, rng_worker = [
        np.random.default_rng(s) for s in seed_seq.spawn(4)
    ]

    layout = random_factory_layout(
        width_m=width_m, height_m=height_m, n_machines=n_machines,
        n_anchors=n_anchors, rng=rng_layout,
    )

    X, Y, temp_field = generate_thermal_map(layout, grid_res_m=grid_res_m, rng=rng_thermal)
    thermal_ok, thermal_report = validate_thermal_field(X, Y, temp_field, layout)

    rh_field = generate_humidity_map(layout, X, Y, temp_field, rng=rng_humidity)
    humidity_ok, humidity_report = validate_humidity_field(rh_field)

    workers_meta, worker_rows = generate_worker_dataset(
        layout, X, Y, temp_field, rh_field, n_workers=n_workers, rng=rng_worker,
    )
    worker_ok, worker_report = validate_worker_dataset(workers_meta, worker_rows)

    all_ok = thermal_ok and humidity_ok and worker_ok

    # Save everything -- but flag clearly if something failed validation,
    # rather than silently writing bad data.
    save_layout_json(layout, os.path.join(out_dir, "layout.json"))
    save_thermal_csv(X, Y, temp_field, os.path.join(out_dir, "thermal_grid.csv"))
    save_humidity_csv(X, Y, rh_field, os.path.join(out_dir, "humidity_grid.csv"))
    save_worker_timeseries_csv(worker_rows, os.path.join(out_dir, "worker_timeseries.csv"))
    save_worker_meta_json(workers_meta, os.path.join(out_dir, "worker_meta.json"))

    validation_summary = {
        "seed": seed,
        "overall_valid": all_ok,
        "thermal": {"valid": thermal_ok, **thermal_report},
        "humidity": {"valid": humidity_ok, **humidity_report},
        "worker": {"valid": worker_ok, **{k: v for k, v in worker_report.items()}},
    }
    with open(os.path.join(out_dir, "validation_report.json"), "w") as f:
        json.dump(validation_summary, f, indent=2, default=str)

    if make_plots:
        _plot_sample(out_dir, layout, X, Y, temp_field, rh_field, workers_meta, worker_rows, seed)

    return validation_summary


def _plot_sample(out_dir, layout, X, Y, temp_field, rh_field, workers_meta, worker_rows, seed):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))

    im0 = axes[0].pcolormesh(X, Y, temp_field, shading="auto", cmap="RdYlGn_r")
    plt.colorbar(im0, ax=axes[0], label="°C")
    im1 = axes[1].pcolormesh(X, Y, rh_field, shading="auto", cmap="Blues", vmin=20, vmax=70)
    plt.colorbar(im1, ax=axes[1], label="RH %")

    for ax, title in zip(axes, ["Thermal field", "Humidity field"]):
        for w in layout.walls:
            ax.plot([w.x1, w.x2], [w.y1, w.y2], color="black", linewidth=3)
        for m in layout.machines:
            ax.plot(m.x, m.y, "s", color="white", markeredgecolor="black", markersize=6)
        for a in layout.anchors:
            ax.plot(a.x, a.y, "^", color="deepskyblue", markeredgecolor="black", markersize=8)
        ax.set_aspect("equal")
        ax.set_title(f"{title} — seed {seed}")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fields_snapshot.png"), dpi=150)
    plt.close()

    w0 = [r for r in worker_rows if r["worker_id"] == "W001"]
    if w0:
        fig, ax1 = plt.subplots(figsize=(8, 4.2))
        ax1.plot([r["minute"] for r in w0], [r["heart_rate_bpm"] for r in w0], color="crimson")
        ax1.set_ylabel("Heart rate (bpm)", color="crimson")
        ax1.set_xlabel("Minutes into shift")
        ax2 = ax1.twinx()
        ax2.plot([r["minute"] for r in w0], [r["local_temp_c"] for r in w0], color="darkorange", linestyle="--")
        ax2.set_ylabel("Local temp (°C)", color="darkorange")
        ax1.set_title(f"W001 ({workers_meta[0]['exposure_group']}) — seed {seed}")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "worker_w001_trace.png"), dpi=150)
        plt.close()


if __name__ == "__main__":
    N_SAMPLES = 5
    base_out = "/home/claude/full_dataset"
    all_reports = []

    for seed in range(N_SAMPLES):
        report = generate_full_sample(seed, out_dir=os.path.join(base_out, f"sample_{seed}"))
        all_reports.append(report)
        status = "PASS" if report["overall_valid"] else "FAIL"
        print(f"[{status}] seed={seed}  "
              f"thermal_ok={report['thermal']['valid']}  "
              f"humidity_ok={report['humidity']['valid']}  "
              f"worker_ok={report['worker']['valid']}")

    n_pass = sum(r["overall_valid"] for r in all_reports)
    print(f"\n{n_pass}/{N_SAMPLES} samples passed all validation checks.")

    with open(os.path.join(base_out, "all_validation_reports.json"), "w") as f:
        json.dump(all_reports, f, indent=2, default=str)
