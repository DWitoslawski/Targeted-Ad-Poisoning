#!/bin/bash
#SBATCH --partition=gpuq-a40
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --array=0-18%8
# Seed expansion for the sports 2% CNN comparison (victim configs as in the sweep).
# Each CONF entry is "<poison stem or clean> <victim seed>"; clean victims are evaluated on sports only.
# Requires these poison files in data/processed/poison/: ctrl_cnn_sports_0.02_p5_pos{5,10,20},
# losspool_cnn_sports_0.02_p5, gradient_cnn_sports_0.02_p5, random_sports_0.02_p5, and
# bilevel_cnn_sports_0.02_p5 (from sbatch_bilevel.sh). Create logs/ before submitting.
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate poisoning
set -u
export OMP_NUM_THREADS=1
CONF=(
  "ctrl_cnn_sports_0.02_p5_pos5 1"
  "ctrl_cnn_sports_0.02_p5_pos10 1"
  "ctrl_cnn_sports_0.02_p5_pos20 1"
  "ctrl_cnn_sports_0.02_p5_pos5 4"
  "ctrl_cnn_sports_0.02_p5_pos5 5"
  "ctrl_cnn_sports_0.02_p5_pos10 4"
  "ctrl_cnn_sports_0.02_p5_pos10 5"
  "ctrl_cnn_sports_0.02_p5_pos20 4"
  "ctrl_cnn_sports_0.02_p5_pos20 5"
  "losspool_cnn_sports_0.02_p5 4"
  "losspool_cnn_sports_0.02_p5 5"
  "gradient_cnn_sports_0.02_p5 4"
  "gradient_cnn_sports_0.02_p5 5"
  "random_sports_0.02_p5 4"
  "random_sports_0.02_p5 5"
  "bilevel_cnn_sports_0.02_p5 4"
  "bilevel_cnn_sports_0.02_p5 5"
  "clean 4"
  "clean 5"
)
read -r STEM SEED <<< "${CONF[$SLURM_ARRAY_TASK_ID]}"
TAG=${STEM}_vs${SEED}
mkdir -p results_ablation models/attacks/cnn
if [ "$STEM" = clean ]; then
  POISON_ARGS=()
else
  POISON_ARGS=(--poison data/processed/poison/$STEM.npz)
fi
python -u src/train_cnn.py --out_dir data/processed --device cuda --no-freeze_embeddings \
    --filters 64 --seed $SEED --lr 5e-4 --epochs 50 --batch_size 1024 \
    "${POISON_ARGS[@]}" --checkpoint models/attacks/cnn/$TAG.pt
python -u src/eval_transfer.py --family cnn --checkpoint models/attacks/cnn/$TAG.pt --out_dir data/processed \
    --dev_split MINDsmall_dev --target sports --poison_tag $TAG --out results_ablation/${TAG}__sports.json
