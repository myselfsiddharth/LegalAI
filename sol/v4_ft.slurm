#!/bin/bash
# Paper revision VERSION 4 (2026-12-29): InLegalBERT on the v4 setback windows AND a facts-only arm trained on
# the v4 cleaned baseline (masked_v4). The token caches are built on the Mac and copied; this trains
# three seeds of each; the comparison (ft.setback --compare) runs on the Mac. v1-v3 files untouched.
#   sbatch sol/v4_ft.slurm        (after ft/cache/*_v4_* and masked_v4_* are copied)
#SBATCH --job-name=lexgraph-v4-ft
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
export LEXGRAPH_VERSION=v4
nvidia-smi -L
for SEED in 573 574 575; do
  "$PY" -m ft.setback --masked-seed "$SEED"
  "$PY" -m ft.setback --train --seed "$SEED"
done
echo "done $(date)"
