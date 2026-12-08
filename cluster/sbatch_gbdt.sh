#!/bin/bash
#SBATCH --job-name=gbdt_pair
#SBATCH --partition=gpuq-a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/%x_%j.out
# Clean GBDT attacker and victim (a gray-box pair: they differ in depth, learning rate and seed).
# Before submitting, create logs/ in the repo root and run from there:  sbatch cluster/sbatch_gbdt.sh
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate poisoning

srun --unbuffered python src/train_gbdt.py \
    --out_dir data/processed --device cuda \
    --seed 0 --max_depth 6 --lr 0.05 \
    --prefix models/gbdt_attacker

srun --unbuffered python src/train_gbdt.py \
    --out_dir data/processed --device cuda \
    --seed 1 --max_depth 8 --lr 0.03 \
    --prefix models/gbdt_victim
