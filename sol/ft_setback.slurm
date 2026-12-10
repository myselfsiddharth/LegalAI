#!/bin/bash
# InLegalBERT on the setback windows (paper §4.5): does the cliff survive a fine-tuned model?
# Three seeds per window arm, then the facts-only arm's seed 573 re-run with probabilities saved.
#   rsync (see sol/README.md), then:  sbatch sol/ft_setback.slurm
#SBATCH --job-name=lexgraph-ft-setback
#SBATCH --partition=public
# Account and QoS are not stored in the repo: set SBATCH_ACCOUNT and SBATCH_QOS on Sol
# (e.g. in ~/.bashrc), or pass  sbatch -A <account> -q <qos> ...
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=0-05:00:00
#SBATCH --output=sol/logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p sol/logs ft/experiments
# `source activate` does not take effect inside batch jobs here (python fell back to the system
# interpreter, without numpy), so call the environment's interpreter by path.
PY="$HOME/.conda/envs/lexgraph-ce/bin/python"
"$PY" -c "import numpy, sklearn, torch" 2>/dev/null || "$PY" -c "import numpy, sklearn"
export HF_HOME="/scratch/$USER/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false TRANSFORMERS_VERBOSITY=error
nvidia-smi -L
for SEED in 573 574 575; do
  "$PY" -m ft.setback --train --seed "$SEED"
done
"$PY" -m ft.setback --masked-seed 573
echo "done $(date)"
