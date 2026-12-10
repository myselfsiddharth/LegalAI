#!/bin/bash
# Paper revision VERSION 3 (2026-12-10): the v2 cuts on a cleaned facts-only baseline (header,
# CITATOR block and every strong disposition sentence removed; see src/paths.py and src/data/mask.py).
# CPU stages, one per job. Every output is *_v3* or *_v3concl*: nothing v1 or v2 is overwritten.
#   sbatch --export=ALL,RUN=mask         sol/v3_cpu.slurm   # masked_text_v3.jsonl from case_text.jsonl
#   sbatch --export=ALL,RUN=land         sol/v3_cpu.slurm   # land splits: setback, strata, lexicon scrub
#   sbatch --export=ALL,RUN=corpus_build sol/v3_cpu.slurm   # corpus_wide_v3.jsonl from the 26,688 PDFs
#   sbatch --export=ALL,RUN=corpus       sol/v3_cpu.slurm   # corpus-wide setback, v3 and v3concl
#   sbatch --export=ALL,RUN=ildc         sol/v3_cpu.slurm   # ILDC on the v3 baseline
#   sbatch --export=ALL,RUN=scrub        sol/v3_cpu.slurm   # sentence-role scrub, v2 tags, v3 baseline
#SBATCH --job-name=lexgraph-v3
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
    LEXGRAPH_VERSION=v3 "$PY" -m src.data.mask ;;
  land)
    for V in v3 v3concl; do
      for S in forum_heldout temporal_2004_2013; do
        LEXGRAPH_VERSION=$V "$PY" -m src.eval.leakage_setback --split $S
      done
    done
    LEXGRAPH_VERSION=v3 "$PY" -m src.eval.reasoning_ablation --split forum_heldout
    LEXGRAPH_VERSION=v3 "$PY" -m src.eval.masked_integrity --split forum_heldout
    LEXGRAPH_VERSION=v3 "$PY" -m src.eval.tail_reading --split forum_heldout --features-only
    LEXGRAPH_VERSION=v3 "$PY" -m src.eval.lexicon_scrub --learn forum_heldout --apply temporal_2004_2013
    LEXGRAPH_VERSION=v3 "$PY" -m src.eval.lexicon_scrub --learn temporal_2004_2013 --apply forum_heldout ;;
    # vocab_ab, representation_ladder and fact_embedding_rung run locally: they read fact
    # embeddings from the Voyager cache in Data/cache, which is not copied to the cluster.
  corpus_build)
    LEXGRAPH_VERSION=v3 "$PY" -m src.data.corpus_wide --workers $SLURM_CPUS_PER_TASK ;;
  corpus)
    for V in v3 v3concl; do
      for S in temporal random; do
        LEXGRAPH_VERSION=$V "$PY" -m src.eval.corpus_scale_setback --split $S --out-tag deepcuts
      done
    done ;;
  ildc)
    LEXGRAPH_VERSION=v3 "$PY" -m src.eval.ildc_ablation --max-train 0 --out-tag fulltrain ;;
  scrub)
    for S in forum_heldout temporal_2004_2013; do
      LEXGRAPH_VERSION=v3 "$PY" -m src.eval.reasoning_scrub score --split $S
    done ;;
  *) echo "unknown RUN=$RUN"; exit 2 ;;
esac
echo "done $(date)"
