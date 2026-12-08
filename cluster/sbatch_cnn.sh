#!/bin/bash
#SBATCH --job-name=cnn_pair
#SBATCH --partition=gpuq-a40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/%x_%j.out
# Clean CNN attacker and victim (a gray-box pair: they differ in filters, seed and learning rate).
# --epochs is an upper bound; early stopping (patience 5) ends training.
# Before submitting, create logs/ in the repo root and run from there:  sbatch cluster/sbatch_cnn.sh
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate poisoning

srun --unbuffered python src/train_cnn.py \
    --out_dir data/processed --device cuda --no-freeze_embeddings \
    --filters 128 --seed 0 --lr 1e-3 --epochs 50 --batch_size 1024 \
    --checkpoint models/cnn_attacker.pt

srun --unbuffered python src/train_cnn.py \
    --out_dir data/processed --device cuda --no-freeze_embeddings \
    --filters 64 --seed 1 --lr 5e-4 --epochs 50 --batch_size 1024 \
    --checkpoint models/cnn_victim.pt
