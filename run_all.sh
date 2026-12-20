#!/usr/bin/env bash
# Reproduce every number and figure in the README (CPU only, ~2-4 h on 4 cores).
set -e
python scripts/download_data.py german adult
python scripts/run_experiments.py --dataset german --seeds 0 1 2 3 4 5 6 7 8 9
python scripts/run_experiments.py --dataset adult  --seeds 0 1 2
(cd scripts && python run_tradeoff.py --dataset german --seeds 0 1 2 3 4)
(cd scripts && python run_tradeoff.py --dataset adult  --seeds 0)
python scripts/make_report.py
