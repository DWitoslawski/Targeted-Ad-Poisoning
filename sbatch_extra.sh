#!/bin/bash
#SBATCH --partition=gpuq-a40
#SBATCH --nodelist=gpu[003,004]
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --array=0-8%8
# 0-2: fixed-epoch (10 epochs, final model) clean victims, sports, seeds 1-3
# 3-5: fixed-epoch (10 epochs, final model) proxy victims, sports, seeds 1-3
# 6-8: loss-aligned victims on the weather target (2%, p5), seeds 1-3, sweep config
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source /home/$USER/miniconda3/bin/activate
conda activate poisoning
export OMP_NUM_THREADS=1
CONF=(
  "fixed clean sports 1" "fixed clean sports 2" "fixed clean sports 3"
  "fixed gradient_cnn_sports_0.02_p5 sports 1" "fixed gradient_cnn_sports_0.02_p5 sports 2" "fixed gradient_cnn_sports_0.02_p5 sports 3"
  "es losspool_cnn_weather_0.02_p5 weather 1" "es losspool_cnn_weather_0.02_p5 weather 2" "es losspool_cnn_weather_0.02_p5 weather 3"
)
read -r MODE STEM TARGET SEED <<< "${CONF[$SLURM_ARRAY_TASK_ID]}"
TAG=${MODE}_${STEM}_${TARGET}_vs${SEED}
mkdir -p results_ablation models/attacks/cnn
if [ "$STEM" = clean ]; then POISON_ARGS=(); else POISON_ARGS=(--poison data/processed/poison/$STEM.npz); fi
if [ "$MODE" = fixed ]; then
  EXTRA=(--epochs 10 --patience 1000 --save_last)
else
  EXTRA=(--epochs 50)
fi
python -u train_cnn.py --out_dir data/processed --device cuda --no-freeze_embeddings \
    --filters 64 --seed $SEED --lr 5e-4 --batch_size 1024 --lr 5e-4 "${EXTRA[@]}" \
    "${POISON_ARGS[@]}" --checkpoint models/attacks/cnn/$TAG.pt
python -u eval_transfer.py --family cnn --checkpoint models/attacks/cnn/$TAG.pt --out_dir data/processed \
    --dev_split MINDsmall_dev --target $TARGET --poison_tag $TAG --out results_ablation/${TAG}__${TARGET}.json
