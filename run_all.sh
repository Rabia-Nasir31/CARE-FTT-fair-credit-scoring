#!/usr/bin/env bash
# Reproduce every number and figure in the README (CPU only).
# Tip: one process per core with --threads 1 is much faster than one multi-threaded process.
set -e
python scripts/download_data.py german adult
python scripts/run_experiments.py --dataset german --seeds 0 1 2 3 4 5 6 7 8 9 --threads 1 --robustness
python scripts/run_experiments.py --dataset adult  --seeds 0 1 2 --threads 1
python scripts/run_basepaper_protocol.py --seeds 0 1 2 3 4 5 6 7 8 9
(cd scripts && python run_tradeoff.py --dataset german --seeds 0 1 2 3 4 --threads 1)
for s in 0 1 2; do python scripts/tune_lambdas.py --dataset german --seed $s --rec 0 0.03 0.1 0.3 --att 0 1; done
python scripts/make_report.py
