#!/bin/bash
#SBATCH --partition=gpuq-a40
#SBATCH --nodelist=gpu[003,004]
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --array=0-7%8
# Overnight CNN victims (sports, 2%, p5), victim configs as in the sweep.
#   0-1: loss-aligned poison, victim seeds 2 and 3 (matched to existing clean_r1/clean_r2)
#   2-7: controlled dose test (identical histories; 5/10/20 positives per fake), seeds 2 and 3
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source /home/$USER/miniconda3/bin/activate
conda activate poisoning
export OMP_NUM_THREADS=1
CONF=(
  "losspool_cnn_sports_0.02_p5 2"
  "losspool_cnn_sports_0.02_p5 3"
  "ctrl_cnn_sports_0.02_p5_pos5 2"
  "ctrl_cnn_sports_0.02_p5_pos5 3"
  "ctrl_cnn_sports_0.02_p5_pos10 2"
  "ctrl_cnn_sports_0.02_p5_pos10 3"
  "ctrl_cnn_sports_0.02_p5_pos20 2"
  "ctrl_cnn_sports_0.02_p5_pos20 3"
)
read -r POISON SEED <<< "${CONF[$SLURM_ARRAY_TASK_ID]}"
TAG=${POISON}_vs${SEED}
mkdir -p results_ablation models/attacks/cnn
python -u train_cnn.py --out_dir data/processed --device cuda --no-freeze_embeddings \
    --filters 64 --seed $SEED --lr 5e-4 --epochs 50 --batch_size 1024 \
    --poison data/processed/poison/$POISON.npz --checkpoint models/attacks/cnn/$TAG.pt
python -u eval_transfer.py --family cnn --checkpoint models/attacks/cnn/$TAG.pt --out_dir data/processed \
    --dev_split MINDsmall_dev --target sports --poison_tag $TAG --out results_ablation/${TAG}__sports.json
