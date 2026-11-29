#!/bin/bash
#SBATCH --partition=gpuq-a40
#SBATCH --nodelist=gpu[003,004]
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --array=0-5
# Cross-family extension (scoped): victim family != attacker family, gradient poison,
# sports, 2%, p5. Victim configs match the sweep. Results go to results_crossfam/.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source /home/$USER/miniconda3/bin/activate
conda activate poisoning
export OMP_NUM_THREADS=1
mkdir -p results_crossfam models/crossfam

# task -> "victim_family attacker_family"
CONF=(
  "mf cnn"
  "mf gbdt"
  "cnn mf"
  "cnn gbdt"
  "gbdt mf"
  "gbdt cnn"
)
read -r VIC ATK <<< "${CONF[$SLURM_ARRAY_TASK_ID]}"
TARGET=sports
TAG=xfam_${VIC}_from_${ATK}_${TARGET}_0.02_p5
POISON=data/processed/poison/gradient_${ATK}_${TARGET}_0.02_p5.npz
CK=models/crossfam/$TAG

echo "victim=$VIC attacker=$ATK poison=$POISON"
case $VIC in
  mf)
    python train_mf.py --out_dir data/processed --device cuda --dim 128 --seed 1 --lr 5e-4 \
        --epochs 50 --batch_size 1024 --poison "$POISON" --checkpoint "$CK.pt" ;;
  cnn)
    python train_cnn.py --out_dir data/processed --device cuda --no-freeze_embeddings \
        --filters 64 --seed 1 --lr 5e-4 --epochs 50 --batch_size 1024 \
        --poison "$POISON" --checkpoint "$CK.pt" ;;
  gbdt)
    python train_gbdt.py --out_dir data/processed --device cuda --seed 1 --max_depth 8 \
        --lr 0.03 --rounds 5000 --poison "$POISON" --prefix "$CK" ;;
esac

if [ "$VIC" = gbdt ]; then
  python eval_transfer.py --family gbdt --prefix "$CK" --out_dir data/processed \
      --dev_split MINDsmall_dev --target $TARGET --poison_tag $TAG \
      --out results_crossfam/${TAG}__${TARGET}.json
else
  python eval_transfer.py --family $VIC --checkpoint "$CK.pt" --out_dir data/processed \
      --dev_split MINDsmall_dev --target $TARGET --poison_tag $TAG \
      --out results_crossfam/${TAG}__${TARGET}.json
fi
