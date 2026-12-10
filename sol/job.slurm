#!/bin/bash
# Citation-trained cross-encoder reranker on one Sol GPU.
#   sbatch sol/job.slurm                          # honest arm: trained on citing cases before 2010
#   sbatch --export=ALL,TRAIN=all sol/job.slurm   # upper bound
#SBATCH --job-name=lexgraph-ce
#SBATCH --partition=public
# Account and QoS are not stored in the repo: set SBATCH_ACCOUNT and SBATCH_QOS on Sol
# (e.g. in ~/.bashrc), or pass  sbatch -A <account> -q <qos> ...
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=0-06:00:00
#SBATCH --output=sol/logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p sol/logs sol/results
module load mamba/latest
source activate lexgraph-ce
export HF_HOME="/scratch/$USER/hf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
nvidia-smi -L
TRAIN="${TRAIN:-pre2010}"
for SEED in 573 574 575; do
  python sol/train_ce.py --train "$TRAIN" --seed "$SEED" --epochs 2 --bs 8 --lr 2e-5
done
