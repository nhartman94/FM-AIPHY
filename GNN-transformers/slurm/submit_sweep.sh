#!/bin/bash
# Submit a small GNN-vs-transformer comparison sweep on the real JetSet
# dataset to raven's gpu partition. Each line is one 1-GPU job; logs land in
# slurm/logs/job_<id>.{out,err}. Check status with `squeue -u $USER`.
set -e
cd /raven/u/nhartman/GNN-transformers

DATA_PATH="${1:-/raven/ptmp/nhartman/jetset/mc-flavtag-ttbar-small.h5}"
COMMON="--data real --data-path $DATA_PATH --n-jets 200000 --epochs 15 --batch-size 512"
mkdir -p results

sbatch --job-name=gnn         slurm/train_job.sbatch --model gnn         $COMMON --metrics-out results/gnn.csv
sbatch --job-name=transformer slurm/train_job.sbatch --model transformer $COMMON --metrics-out results/transformer.csv
sbatch --job-name=gnn-no-res  slurm/train_job.sbatch --model gnn         $COMMON --no-residual   --metrics-out results/gnn-no-res.csv
sbatch --job-name=gnn-no-ln   slurm/train_job.sbatch --model gnn         $COMMON --no-layer-norm --metrics-out results/gnn-no-ln.csv
