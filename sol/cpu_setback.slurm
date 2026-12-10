#!/bin/bash
# CPU-only TF-IDF setback runs for the paper (§4.3-4.5). One job per run:
#   sbatch --export=ALL,RUN=ildc   sol/cpu_setback.slurm   # ILDC, all 31,912 training documents
#   sbatch --export=ALL,RUN=random sol/cpu_setback.slurm   # corpus-wide random split, deeper cuts
# Results land in experiments/paper1/ under new names; nothing the paper already cites is overwritten.
#SBATCH --job-name=lexgraph-cpu
#SBATCH --partition=public
# Account and QoS are not stored in the repo: set SBATCH_ACCOUNT and SBATCH_QOS on Sol
# (e.g. in ~/.bashrc), or pass  sbatch -A <account> -q <qos> ...
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=0-08:00:00
#SBATCH --output=sol/logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p sol/logs experiments/paper1
# `source activate` does not take effect inside batch jobs here (python fell back to the system
# interpreter, without numpy), so call the environment's interpreter by path.
PY="$HOME/.conda/envs/lexgraph-ce/bin/python"
"$PY" -c "import numpy, sklearn, torch" 2>/dev/null || "$PY" -c "import numpy, sklearn"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
case "${RUN:?set RUN=ildc or RUN=random}" in
  ildc)   "$PY" -m src.eval.ildc_ablation --max-train 0 --out-tag fulltrain ;;
  random) "$PY" -m src.eval.corpus_scale_setback --split random --out-tag deepcuts ;;
  *)      echo "unknown RUN=$RUN"; exit 2 ;;
esac
echo "done $(date)"
