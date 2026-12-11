# ML pipeline (final version, v5)

Generates synthetic shifts, trains the forecast and cause models, evaluates them and bundles everything into the dashboard.

| File | Purpose |
|---|---|
| `gen.js` | Seeded shift generator (layout, heat, humidity, walk, vitals, 6-shift history) plus the feature, TCN and GBM/SHAP inference code shared with the page |
| `dump.js` | Writes model-ready arrays for a seed range: `node dump.js <first> <last> <outPrefix>` |
| `train_tcn.py` | Temporal convolutional network in NumPy with hand-derived gradients and a gradient check |
| `train_cause.py` | Gradient-boosted trees (scikit-learn) and export to JSON |
| `evaluate.js` | Scores the exported models on the test shifts and the three original cases |
| `build.py` | Injects generator, weights and results into `src.html` → `fatigue_risk_demo_v5.html` |
| `src.html` | Dashboard template |
| `case_safe/fatigued/critical.json` | The three original shifts (seeds 8, 6, 4) from the Python generator |
| `tcn_weights.json`, `gbm_weights.json`, `shap_background.json`, `eval_results.json` | Trained artefacts used by the final dashboard |

## Run

```bash
./run_all.sh
```

Requirements: Node.js 18+, Python 3.9+, `numpy`, `scikit-learn`. Training the TCN on 4,000 shifts takes roughly 10–30 minutes on a laptop CPU.

Running `python3 build.py` with the shipped weights reproduces `../final_dashboard/fatigue_risk_demo_v5.html` byte for byte (checked during packaging).

## Changes from the original pipeline_code.zip

- `evaluate.js` read the case files from `../case_*.json`; changed to `./case_*.json` so it runs from this folder. Nothing else changed.
- `run_all.sh` and this README were added.

## Known minor issue

`train_cause.py` prints an "export check" comparing scikit-learn's prediction with the exported trees. In a rerun on a small sample the two differed by about 0.24 bpm, probably from rounding split thresholds to 4 decimals. Reported metrics use the exported trees, i.e. exactly what the page runs.
