#!/bin/bash
#SBATCH --partition=gpuq-a40        # CHECK: confirm the A40 partition's exact name on your cluster
#SBATCH --nodelist=gpu[004]
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --array=0-1
# Popular-aligned pool test: one MF victim per target (sports, weather) at 2% budget, p5.
# Same victim config as the sweep; results go to results_ablation/ (kept out of the main tables).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source /home/$USER/miniconda3/bin/activate
conda activate poisoning
export OMP_NUM_THREADS=1
T=(sports weather)
t=${T[$SLURM_ARRAY_TASK_ID]}
TAG=gradpop_mf_${t}_0.02_p5
P=data/processed/poison/$TAG.npz
CK=models/attacks/mf/$TAG.pt
mkdir -p results_ablation
python train_mf.py --out_dir data/processed --device cuda --dim 128 --seed 1 --lr 5e-4 \
    --epochs 50 --batch_size 1024 --poison "$P" --checkpoint "$CK"
python eval_transfer.py --family mf --checkpoint "$CK" --out_dir data/processed \
    --dev_split MINDsmall_dev --target "$t" --poison_tag "$TAG" --out results_ablation/${TAG}__${t}.json
