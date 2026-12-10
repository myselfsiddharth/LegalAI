#!/bin/bash
# Paper revision VERSION 3: InLegalBERT on the v3 setback windows AND a new facts-only arm trained on
# the v3 cleaned baseline (masked_v3). Builds the v3 token caches, trains three seeds of each, then
# compares every window with masked_v3. v1/v2 seeds and caches are untouched.
#   sbatch sol/v3_ft.slurm        (after Data/interim/masked_text_v3.jsonl exists)
#SBATCH --job-name=lexgraph-v3-ft
#SBATCH --partition=public
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=0-16:00:00
#SBATCH --output=sol/logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p sol/logs ft/experiments ft/cache
PY="$HOME/.conda/envs/lexgraph-ce/bin/python"
export HF_HOME="/scratch/$USER/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false TRANSFORMERS_VERBOSITY=error
export LEXGRAPH_VERSION=v3
nvidia-smi -L
"$PY" -m ft.setback --build
for SEED in 573 574 575; do
  "$PY" -m ft.setback --masked-seed "$SEED"
  "$PY" -m ft.setback --train --seed "$SEED"
done
"$PY" -m ft.setback --compare
echo "done $(date)"
