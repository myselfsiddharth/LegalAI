#!/bin/bash
# Paper revision VERSION 2: InLegalBERT on the v2 setback windows (exact-boundary deletion).
# Builds the v2 token cache (arms sb_off*_v2), trains three seeds per window, then compares against
# the facts-only seeds, whose input (masked_text) is identical in v1 and v2.
#   sbatch sol/v2_ft.slurm        (after RUN=mask has written Data/interim/masked_text_v2.jsonl)
#SBATCH --job-name=lexgraph-v2-ft
#SBATCH --partition=public
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=0-08:00:00
#SBATCH --output=sol/logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p sol/logs ft/experiments ft/cache
PY="$HOME/.conda/envs/lexgraph-ce/bin/python"
export HF_HOME="/scratch/$USER/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false TRANSFORMERS_VERBOSITY=error
export LEXGRAPH_VERSION=v2
nvidia-smi -L
"$PY" -m ft.setback --build
for SEED in 573 574 575; do
  "$PY" -m ft.setback --train --seed "$SEED"
done
"$PY" -m ft.setback --compare
echo "done $(date)"
