#!/usr/bin/env bash
# Runs every experiment in order (one heavy job at a time). From code/.
set -euo pipefail
cd "$(dirname "$0")"
python3 -m wildfire.history
python3 -m wildfire.blocks
for e in e0_reproduction e1_lightgbm e2_deep e3_significance e4_rolling_origin e5_spatial \
         e6_learning_curves e7_importance e8_ablations e9_size_cause e10_calibration e11_errors e12_repeat_locations; do
  echo "== $e"; python3 experiments/$e.py
done
