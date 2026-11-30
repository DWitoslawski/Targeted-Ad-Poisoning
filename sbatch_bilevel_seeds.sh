#!/bin/bash
#SBATCH --partition=gpuq-a40
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --array=0-1
# Extra victim seeds for the bilevel poison (same poison file, victim seeds 2 and 3).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source /home/$USER/miniconda3/bin/activate
conda activate poisoning
export OMP_NUM_THREADS=1
S=(2 3)
seed=${S[$SLURM_ARRAY_TASK_ID]}
TAG=bilevel_cnn_sports_0.02_p5_vs$seed
mkdir -p results_ablation models/attacks/cnn
python train_cnn.py --out_dir data/processed --device cuda --no-freeze_embeddings \
    --filters 64 --seed $seed --lr 5e-4 --epochs 50 --batch_size 1024 \
    --poison data/processed/poison/bilevel_cnn_sports_0.02_p5.npz --checkpoint models/attacks/cnn/$TAG.pt
python eval_transfer.py --family cnn --checkpoint models/attacks/cnn/$TAG.pt --out_dir data/processed \
    --dev_split MINDsmall_dev --target sports --poison_tag $TAG --out results_ablation/${TAG}__sports.json
