#!/bin/bash
#SBATCH --job-name=mind_cnn_surrogate
#SBATCH --partition=gpuq-a40        # CHECK: confirm the A40 partition's exact name on your cluster
#SBATCH --nodelist=gpu[003]
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out

mkdir -p logs

source /home/$USER/miniconda3/bin/activate
conda activate poisoning          # CHECK: use your actual environment name

srun --unbuffered python train.py \
    --out_dir data/processed \
    --epochs 15 \
    --batch_size 1024 \
    --device cuda \
    --no-freeze_embeddings \
    --checkpoint surrogate_cnn.pt
