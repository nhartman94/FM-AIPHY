#!/bin/bash -l
# Standard output and error:
#SBATCH -o /raven/u/nhartman/GNN-transformers/slurm/logs/job_%j.out
#SBATCH -e /raven/u/nhartman/GNN-transformers/slurm/logs/job_%j.err
# Initial working directory:
#SBATCH -D /raven/u/nhartman/GNN-transformers
#
#SBATCH --ntasks=1
#SBATCH --constraint="gpu"
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=18
#SBATCH --mem=125000
#SBATCH --time=01:00:00
#
#SBATCH --mail-type=none

# Same modules/env as tutorial_mpcdf/slurm/single_job.sbatch -- gpu_env
# already has h5py added on top of its original torch/cuda packages.
module purge
module load anaconda/3/2021.11
module load cuda/11.6
module load cudnn/8.8

eval "$(conda shell.bash hook)"
conda activate gpu_env

# All arguments passed to this sbatch script are forwarded to train.py, e.g.
#   sbatch slurm/train_job.sbatch --model gnn --data real --data-path ...
python train.py "$@"
