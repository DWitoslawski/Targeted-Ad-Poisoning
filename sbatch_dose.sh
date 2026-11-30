#!/bin/bash
#SBATCH --partition=gpuq-a40
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --array=0-1
# Dose test: CNN victim trained on proxy poison with 10 or 20 positives per fake
# (4:1 negatives, same histories, 2% budget). Victim config matches the sweep.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source /home/$USER/miniconda3/bin/activate
conda activate poisoning
export OMP_NUM_THREADS=1
P=(10 20)
k=${P[$SLURM_ARRAY_TASK_ID]}
TAG=dose_cnn_sports_0.02_p5_pos$k
mkdir -p results_ablation models/attacks/cnn
python train_cnn.py --out_dir data/processed --device cuda --no-freeze_embeddings \
    --filters 64 --seed 1 --lr 5e-4 --epochs 50 --batch_size 1024 \
    --poison data/processed/poison/$TAG.npz --checkpoint models/attacks/cnn/$TAG.pt
python eval_transfer.py --family cnn --checkpoint models/attacks/cnn/$TAG.pt --out_dir data/processed \
    --dev_split MINDsmall_dev --target sports --poison_tag $TAG --out results_ablation/${TAG}__sports.json
