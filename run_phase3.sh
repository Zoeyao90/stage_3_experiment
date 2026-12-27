#!/usr/bin/env bash
set -e

PYTHONPATH=src python src/carbon_loader.py
PYTHONPATH=src python src/train_rl.py
PYTHONPATH=src python src/eval_rl.py
PYTHONPATH=src python src/plot_phase3.py

echo "Phase 3 complete! Check results/phase3_final_comparison.csv and results/phase3_pareto_carbon_slo.png"
