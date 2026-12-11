# Code

| Folder | What it is |
|---|---|
| `final_dashboard/` | **fatigue_risk_demo_v5.html**: the final dashboard. Double-click to open; runs offline, no install. |
| `ml_pipeline/` | Generator, TCN and GBM/SHAP training, evaluation and the build script for v5 (see its README). |
| `synthetic_data_generator_python/` | The original Python generator (thermal map, humidity map, worker data, dataset runner) and the data dictionary. Cases 1–3 came from it. Needs `numpy`, `scipy`, `matplotlib`. |
| `previous_dashboard_versions/` | v1 (one shift, simple score), v3 (three real cases, cited ACGIH ceiling), v4 (27 features, forecast and cause stand-ins). |

Quick check of the Python generator (reproduces Case 1, seed 8):

```python
from synthetic_thermal_map import random_factory_layout, generate_thermal_map
from synthetic_humidity_map import generate_humidity_map
from synthetic_worker_data import generate_worker_dataset
layout = random_factory_layout(seed=8)
X, Y, T = generate_thermal_map(layout, grid_res_m=0.5, seed=8)
RH = generate_humidity_map(layout, X, Y, T, seed=8)
meta, rows = generate_worker_dataset(layout, X, Y, T, RH, n_workers=8, seed=8)
```
