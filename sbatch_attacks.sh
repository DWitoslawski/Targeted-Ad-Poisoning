#!/bin/bash
#SBATCH --partition=gpuq-a40        # CHECK: confirm the A40 partition's exact name on your cluster
#SBATCH --nodelist=gpu[004]
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x_%A_%a.out

# Each array task owns one GPU (--gres=gpu:1) and runs PER_GPU grid lines concurrently on it.
# The trainers are launch-bound (tiny models, Python-driven steps), so one process leaves the
# GPU mostly idle; two processes per GPU fill those gaps. Both processes inherit the job's
# CUDA_VISIBLE_DEVICES, so they share the same GPU.
#
# Submit with make_sweep.py's printed commands (array size = ceil(lines / PER_GPU) - 1).
# Lines whose results already exist are skipped by run_attack_task.sh, so a cancelled sweep
# restarts without repeating finished work.

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

source /home/$USER/miniconda3/bin/activate
conda activate poisoning          # CHECK: use your actual environment name

PER_GPU=${PER_GPU:-2}
GRID_DIR=${GRID_DIR:-attacks}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1      # keep each process to one core
N=$(wc -l < "$GRID_DIR/grid_$FAMILY.txt")

pids=()
for k in $(seq 0 $((PER_GPU - 1))); do
  line=$((SLURM_ARRAY_TASK_ID * PER_GPU + k))
  [ "$line" -lt "$N" ] || continue
  TASK=$line bash run_attack_task.sh &
  pids+=($!)
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=$?; done
exit $rc
