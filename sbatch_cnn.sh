#!/bin/bash
#SBATCH --job-name=mind_cnn_pair
#SBATCH --partition=gpuq-a40        # CHECK: confirm the A40 partition's exact name on your cluster
#SBATCH --nodelist=gpu[004]
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/%x_%j.out

mkdir -p logs

source /home/$USER/miniconda3/bin/activate
conda activate poisoning          # CHECK: use your actual environment name

# gpu004's GPU 0 is shared with another user's process; use an idle card (GPU 5)
export CUDA_VISIBLE_DEVICES=5

# gray-box CNN pair: attacker and victim differ in filters, seed and lr.
# --epochs is only an upper bound; early stopping (patience 5) ends training.
srun --unbuffered python train_cnn.py \
    --out_dir data/processed --device cuda --no-freeze_embeddings \
    --filters 128 --seed 0 --lr 1e-3 --epochs 50 --batch_size 1024 \
    --checkpoint models/cnn_attacker.pt

srun --unbuffered python train_cnn.py \
    --out_dir data/processed --device cuda --no-freeze_embeddings \
    --filters 64 --seed 1 --lr 5e-4 --epochs 50 --batch_size 1024 \
    --checkpoint models/cnn_victim.pt
