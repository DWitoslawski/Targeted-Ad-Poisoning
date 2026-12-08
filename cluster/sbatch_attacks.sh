#!/bin/bash
#SBATCH --partition=gpuq-a40
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x_%A_%a.out
# One attack-sweep family (FAMILY=mf|cnn|gbdt, passed by make_sweep.py via --export).
# Each array task owns one GPU (--gres=gpu:1; Slurm sets CUDA_VISIBLE_DEVICES) and runs
# PER_GPU grid lines concurrently on it. The trainers are launch-bound, so two processes per
# GPU fill the gaps. Submit with the commands make_sweep.py prints. Lines whose results already
# exist are skipped by run_attack_task.sh, so a cancelled sweep restarts without repeating work.
# Create logs/ in the repo root before submitting.
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate poisoning
set -u

PER_GPU=${PER_GPU:-2}
GRID_DIR=${GRID_DIR:-attacks}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1      # keep each process to one core
N=$(wc -l < "$GRID_DIR/grid_$FAMILY.txt")

pids=()
for k in $(seq 0 $((PER_GPU - 1))); do
  line=$((SLURM_ARRAY_TASK_ID * PER_GPU + k))
  [ "$line" -lt "$N" ] || continue
  TASK=$line bash src/run_attack_task.sh &
  pids+=($!)
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=$?; done
exit $rc
