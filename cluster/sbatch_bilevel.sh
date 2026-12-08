#!/bin/bash
#SBATCH --partition=gpuq-a40
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
# Bilevel (unrolled) CNN poison, sports, 2%, p5: optimize target-slot history articles,
# then retrain the CNN victim (sweep config) and evaluate. Results -> results_ablation/.
# Create logs/ before submitting.
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate poisoning
set -u
export OMP_NUM_THREADS=2
TAG=bilevel_cnn_sports_0.02_p5
mkdir -p results_ablation models/attacks/cnn
python experiments/bilevel_cnn.py --steps 30 --K 5 --lr_inner 0.05 --device cuda \
    --out data/processed/poison/$TAG.npz
python src/train_cnn.py --out_dir data/processed --device cuda --no-freeze_embeddings \
    --filters 64 --seed 1 --lr 5e-4 --epochs 50 --batch_size 1024 \
    --poison data/processed/poison/$TAG.npz --checkpoint models/attacks/cnn/$TAG.pt
python src/eval_transfer.py --family cnn --checkpoint models/attacks/cnn/$TAG.pt --out_dir data/processed \
    --dev_split MINDsmall_dev --target sports --poison_tag $TAG --out results_ablation/${TAG}__sports.json
