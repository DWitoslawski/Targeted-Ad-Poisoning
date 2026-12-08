#!/bin/bash
#SBATCH --job-name=mf_pair
#SBATCH --partition=gpuq-a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/%x_%j.out
# Clean MF attacker and victim (a gray-box pair: they differ in dimension, seed and learning rate).
# Before submitting, create logs/ in the repo root and run from there:  sbatch cluster/sbatch_mf.sh
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate poisoning

srun --unbuffered python src/train_mf.py \
    --out_dir data/processed --device cuda \
    --dim 64 --seed 0 --epochs 50 --batch_size 1024 \
    --checkpoint models/mf_attacker.pt

srun --unbuffered python src/train_mf.py \
    --out_dir data/processed --device cuda \
    --dim 128 --seed 1 --lr 5e-4 --epochs 50 --batch_size 1024 \
    --checkpoint models/mf_victim.pt
