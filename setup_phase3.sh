#!/usr/bin/env bash
set -e

mkdir -p data checkpoints/ppo_casper results src
pip install --upgrade pip
pip install -r requirements.txt

echo "Standalone Phase 3 environment ready!"
echo "Make sure data/azure_24h_with_labels.csv is placed in data/ before running."
