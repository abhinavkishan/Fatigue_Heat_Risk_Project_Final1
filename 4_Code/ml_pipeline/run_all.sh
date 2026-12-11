#!/usr/bin/env bash
# Regenerate data, retrain both models, evaluate and rebuild the dashboard.
# Needs Node.js 18+ and Python 3 with numpy and scikit-learn.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data
node dump.js 1 4000 data/train
node dump.js 4001 4600 data/val
node dump.js 5001 5600 data/test
python3 train_tcn.py        # NumPy TCN (gradient-checked); writes tcn_weights.json
python3 train_cause.py      # scikit-learn GBM; writes gbm_weights.json
node evaluate.js            # same inference code as the page; writes eval_results.json
python3 build.py            # writes fatigue_risk_demo_v5.html
