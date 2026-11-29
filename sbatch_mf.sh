#!/bin/bash
#SBATCH --job-name=mind_mf_pair
#SBATCH --partition=gpuq-a40        # CHECK: confirm the A40 partition's exact name on your clusteri
#SBATCH --nodelist=gpu[004]
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/%x_%j.out

mkdir -p logs

source /home/$USER/miniconda3/bin/activate
conda activate poisoning          # CHECK: use your actual environment name

# gpu004's GPU 0 is shared with another user's process; use an idle card (GPU 3)
export CUDA_VISIBLE_DEVICES=3

# gray-box MF pair: attacker and victim differ in dim, seed and lr
srun --unbuffered python train_mf.py \
    --out_dir data/processed --device cuda \
    --dim 64 --seed 0 --epochs 50 --batch_size 1024 \
    --checkpoint models/mf_attacker.pt

srun --unbuffered python train_mf.py \
    --out_dir data/processed --device cuda \
    --dim 128 --seed 1 --lr 5e-4 --epochs 50 --batch_size 1024 \
    --checkpoint models/mf_victim.pt
