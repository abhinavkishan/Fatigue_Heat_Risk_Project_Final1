# Fatigue & Heat Risk System — Demo Package

## To just run the demo (this is all you need)

Open **`fatigue_risk_demo.html`** in any browser (Chrome, Firefox, Edge, Safari) —
double-click it, or drag it into a browser window. That's it.

- No internet connection required
- No server, no Python, no install of any kind
- All the data (factory layout, thermal/humidity grids, one worker's full
  shift) is embedded directly inside the HTML file

## What's in this package

| File | What it is | Do you need it to run the demo? |
|---|---|---|
| `fatigue_risk_demo.html` | **The demo itself.** Self-contained, double-click to open. | **Yes — this is the only file you need.** |
| `demo_data.json` | The raw data embedded inside the demo (factory layout, grids, one worker's shift) — included so you can inspect exactly what's driving the visuals. | No — reference only |
| `synthetic_thermal_map.py` | Generates the factory layout and thermal (temperature) field. | No — only needed if you want to regenerate/change the data |
| `synthetic_humidity_map.py` | Derives the humidity field from the thermal field. | Same as above |
| `synthetic_worker_data.py` | Generates worker vitals, movement, and the fatigue/strain model. | Same as above |
| `generate_dataset.py` | Ties the three scripts above into one validated, reproducible pipeline run. | Same as above |
| `DATA_DICTIONARY.md` | Explains every field in the generated data and whether it's grounded in a cited source or an engineering assumption. | No — reference only |

## If you want to regenerate the demo with different data

You'll need Python 3 with `numpy`, `scipy`, and `matplotlib` installed:

```bash
pip install numpy scipy matplotlib
```

Then, from a Python shell in this folder:

```python
from synthetic_thermal_map import random_factory_layout, generate_thermal_map
from synthetic_humidity_map import generate_humidity_map
from synthetic_worker_data import generate_worker_dataset

seed = 8  # change this for a different factory/worker
layout = random_factory_layout(seed=seed)
X, Y, temp_field = generate_thermal_map(layout, grid_res_m=0.5, seed=seed)
rh_field = generate_humidity_map(layout, X, Y, temp_field, seed=seed)
meta, rows = generate_worker_dataset(layout, X, Y, temp_field, rh_field, n_workers=8, seed=seed)
```

This reproduces the exact same worker (`W001`, seed 8, fatigue debt 6.79)
used in the current demo. Change `seed` to get a different factory layout
and worker. To rebuild the actual demo HTML with new data, the embedding
step (exporting to JSON and substituting it into the HTML template) isn't
included as a ready-to-run script in this package — ask for it if you need
to automate that step.

## What the demo shows vs. the full system

See `Fatigue_Heat_Risk_Demo_Summary.docx` (if you have it) for the full
breakdown — in short, the demo's risk/recommendation logic is a simplified
rule-based stand-in for the real system's LLM-based recommendation layer,
and there's no live forecasting model — it's a walkthrough of one real,
pre-generated synthetic sample, not the trained model running live.
