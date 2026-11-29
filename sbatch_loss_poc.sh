#!/bin/bash
#SBATCH --partition=gpuq-a40
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
# Proof of concept: MF victim retrained on the loss-aligned poison (sports, 2%, p5),
# same victim config as the sweep; compared against the proxy and random results at 2%.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source /home/$USER/miniconda3/bin/activate
conda activate poisoning
export OMP_NUM_THREADS=1
TAG=losspool_mf_sports_0.02_p5
mkdir -p results_ablation
python train_mf.py --out_dir data/processed --device cuda --dim 128 --seed 1 --lr 5e-4 \
    --epochs 50 --batch_size 1024 --poison data/processed/poison/$TAG.npz \
    --checkpoint models/attacks/mf/$TAG.pt
python eval_transfer.py --family mf --checkpoint models/attacks/mf/$TAG.pt --out_dir data/processed \
    --dev_split MINDsmall_dev --target sports --poison_tag $TAG --out results_ablation/${TAG}__sports.json
