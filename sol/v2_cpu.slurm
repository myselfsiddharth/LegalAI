#!/bin/bash
# Paper revision VERSION 2 (exact-boundary deletion; see experiments/paper1/PREREG_revision.md).
# CPU stages, one per job. Every output is *_v2* or *_v2concl*: nothing v1 is overwritten.
#   sbatch --export=ALL,RUN=mask         sol/v2_cpu.slurm   # masked_text_v2.jsonl from case_text.jsonl
#   sbatch --export=ALL,RUN=land         sol/v2_cpu.slurm   # land splits: setback, Table 1, features
#   sbatch --export=ALL,RUN=corpus_build sol/v2_cpu.slurm   # corpus_wide_v2.jsonl from the 26,688 PDFs
#   sbatch --export=ALL,RUN=corpus       sol/v2_cpu.slurm   # corpus-wide setback, v2 and v2concl
#   sbatch --export=ALL,RUN=ildc         sol/v2_cpu.slurm   # ILDC (its own deletion; equivalence added)
#   sbatch --export=ALL,RUN=scrub        sol/v2_cpu.slurm   # score the sentence-role scrub (tags from Voyager)
#SBATCH --job-name=lexgraph-v2
#SBATCH --partition=public
# Account and QoS are not stored in the repo: set SBATCH_ACCOUNT and SBATCH_QOS on Sol.
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=0-10:00:00
#SBATCH --output=sol/logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p sol/logs experiments/paper1 v2/experiments
# pinned to the local .venv's versions (sol/requirements_cpu.txt), called by path because
# `source activate` does not take effect inside batch jobs here
PY="$HOME/.conda/envs/lexgraph-cpu/bin/python"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK PYTHONHASHSEED=0
"$PY" -c "import sklearn, numpy; print('sklearn', sklearn.__version__, 'numpy', numpy.__version__)"

case "${RUN:?set RUN}" in
  mask)
    LEXGRAPH_VERSION=v2 "$PY" -m src.data.mask ;;
  land)
    for V in v2 v2concl; do
      for S in forum_heldout temporal_2004_2013; do
        LEXGRAPH_VERSION=$V "$PY" -m src.eval.leakage_setback --split $S
      done
    done
    LEXGRAPH_VERSION=v2 "$PY" -m src.eval.reasoning_ablation --split forum_heldout
    LEXGRAPH_VERSION=v2 "$PY" -m src.eval.masked_integrity --split forum_heldout
    LEXGRAPH_VERSION=v2 "$PY" -m src.eval.tail_reading --split forum_heldout --features-only ;;
    # vocab_ab and cluster_kind_ablation (equivalence only) run locally: they read fact embeddings
    # from the 24 GB Voyager cache in Data/cache, which is not copied to Sol.
  corpus_build)
    LEXGRAPH_VERSION=v2 "$PY" -m src.data.corpus_wide --workers $SLURM_CPUS_PER_TASK ;;
  corpus)
    for V in v2 v2concl; do
      for S in temporal random; do
        LEXGRAPH_VERSION=$V "$PY" -m src.eval.corpus_scale_setback --split $S --out-tag deepcuts
      done
    done ;;
  ildc)
    LEXGRAPH_VERSION=v2 "$PY" -m src.eval.ildc_ablation --max-train 0 --out-tag fulltrain ;;
  scrub)
    for S in forum_heldout temporal_2004_2013; do
      LEXGRAPH_VERSION=v2 "$PY" -m src.eval.reasoning_scrub score --split $S
    done ;;
  *) echo "unknown RUN=$RUN"; exit 2 ;;
esac
echo "done $(date)"
