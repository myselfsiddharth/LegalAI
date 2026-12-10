# sol/ — citation-trained reranker on the ASU Sol supercomputer

Fine-tunes `law-ai/InLegalBERT` as a cross-encoder on the Supreme Court's own citations and
compares it with the product's LLM reranker on the 93 held-out client narratives.

## What runs where

| step | where | command |
|---|---|---|
| build pairs (no GPU) | this Mac | `.venv/bin/python -m sol.build_pairs` -> `sol/data/` |
| smoke test (CPU) | this Mac | `.venv/bin/python sol/train_ce.py --smoke --epochs 1 --bs 4` |
| train + evaluate | Sol, 1 A100 | `sbatch sol/job.slurm` (honest) / `sbatch --export=ALL,TRAIN=all sol/job.slurm` |

Arms: `pre2010` trains only on citing judgments decided before 2010 and is read on the 61 test
cases from 2010 on: **that is the headline**. `all` uses every non-test citing case. It is an upper
bound and is reported only as one. Three seeds each.

## One-time access (you do the logins, nothing here stores a credential)

1. Connect to the **ASU VPN** (Cisco Secure Client, `sslvpn.asu.edu`). Sol's login nodes are not
   reachable without it.
2. In your own Terminal: `ssh <ASURITE>@login.sol.rc.asu.edu`, then approve the **Duo** push.
   The `~/.ssh/config` entry below keeps one authenticated connection open for 8 hours, so later
   commands from this Mac (`ssh sol ...`, `rsync ... sol:`) reuse it without asking again.

```
Host sol
    HostName login.sol.rc.asu.edu
    User <ASURITE>
    ControlMaster auto
    ControlPath ~/.ssh/cm/%r@%h:%p
    ControlPersist 8h
```

3. Once only, on Sol: `module load mamba/latest && mamba env create -f sol/environment.yml`.

## Running

```
rsync -av --exclude data/cards.jsonl.bak sol/ sol:~/lexgraph/sol/
ssh sol 'cd ~/lexgraph && sbatch sol/job.slurm'
ssh sol 'squeue -u $USER'                      # watch
rsync -av sol:~/lexgraph/sol/results/ sol/results/
```

## Reading the result

The product's LLM reranker is the bar (R@10 on reachable court-cited precedents, same top-50
lists). `train_ce.py` reports `ce` alone, `fused` (LLM score, CE as tie-break) and `rrf`, each with
a paired bootstrap CI against the LLM reranker. A gain counts only if the CI on the `from2010` slice
of the `pre2010` model excludes zero.

## Paper runs (2026-11-20)

| job | command | writes |
|---|---|---|
| InLegalBERT on the setback windows, 3 seeds, + facts-only seed 573 | `sbatch sol/ft_setback.slurm` | `ft/experiments/ft_sb_off*`, `probs_sb_off*`, `*_masked_*_seed573*` |
| ILDC on all 31,912 training documents, cuts of 128/256/512 | `sbatch --export=ALL,RUN=ildc sol/cpu_setback.slurm` | `experiments/paper1/ildc_ablation_fulltrain.json` |
| corpus-wide random split with deeper cuts | `sbatch --export=ALL,RUN=random sol/cpu_setback.slurm` | `experiments/paper1/corpus_scale_setback_random_deepcuts.json` |

Inputs to copy first: `ft/` code and `ft/cache/{sb_off*,masked_*}`, every `src/**/*.py`, `Data/ildc/` (licensed;
your own account only, never shared or committed) and `Data/interim/corpus_wide.jsonl`.

**`source activate` does not take effect inside a batch job** (the job's `python` was the system one,
without numpy). Job scripts call `$HOME/.conda/envs/lexgraph-ce/bin/python` by path.
