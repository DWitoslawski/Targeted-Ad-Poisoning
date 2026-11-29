#!/bin/bash
#SBATCH --job-name=mind_gbdt_pair
#SBATCH --partition=gpuq-a40        # CHECK: confirm the A40 partition's exact name on your cluster
#SBATCH --nodelist=gpu[004]
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/%x_%j.out

mkdir -p logs

source /home/$USER/miniconda3/bin/activate
conda activate poisoning          # CHECK: use your actual environment name

# gpu004's GPU 0 is shared with another user's process; use an idle card (GPU 4)
export CUDA_VISIBLE_DEVICES=4

# gray-box GBDT pair: attacker and victim differ in depth, rounds, lr and seed
srun --unbuffered python train_gbdt.py \
    --out_dir data/processed --device cuda \
    --seed 0 --max_depth 6 --lr 0.05 \
    --prefix models/gbdt_attacker

srun --unbuffered python train_gbdt.py \
    --out_dir data/processed --device cuda \
    --seed 1 --max_depth 8 --lr 0.03 \
    --prefix models/gbdt_victim
