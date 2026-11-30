#!/bin/bash
# run_attack_task.sh - one line of attacks/grid_<FAMILY>.txt: poison -> victim -> eval.
#
# Env (set by sbatch_attacks.sh, or by hand for tests):
#   FAMILY        mf | cnn | gbdt                       (required)
#   TASK          grid line index, 0-based              (default: SLURM_ARRAY_TASK_ID)
#   GPUS          candidate GPU ids on the node         (default: "3 4 5 6 7")
#   DEVICE        cuda | cpu                            (default: cuda)
#   EPOCHS        neural victim epoch cap               (default: 50)
#   ROUNDS        GBDT victim round cap                 (default: 5000)
#   TRAIN_SPLIT / DEV_SPLIT                             (default: MINDsmall_train / MINDsmall_dev)
#   DRY_RUN=1     print the commands only
#
# Victim configs match the clean victims in sbatch_*.sh, so poisoned and clean runs
# differ only by the poison rows.
set -euo pipefail
cd "$(dirname "$0")/.."

FAMILY=${FAMILY:?set FAMILY to mf, cnn or gbdt}
TASK=${TASK:-${SLURM_ARRAY_TASK_ID:?no TASK or SLURM_ARRAY_TASK_ID}}
GPUS=${GPUS:-"3 4 5 6 7"}
DEVICE=${DEVICE:-cuda}
EPOCHS=${EPOCHS:-50}
ROUNDS=${ROUNDS:-5000}
TRAIN_SPLIT=${TRAIN_SPLIT:-MINDsmall_train}
DEV_SPLIT=${DEV_SPLIT:-MINDsmall_dev}
DRY_RUN=${DRY_RUN:-0}
GRID_DIR=${GRID_DIR:-attacks}
# REP = repeat index (0 = the original run). Repeat r uses victim seed 1+r and poison seed r;
# its files get a _r<r> suffix so repeats never overwrite the original run.
REP=${REP:-0}
SUF=""; [ "$REP" -gt 0 ] && SUF="_r$REP"

DATA=data/processed
RES=results/$FAMILY
CKPT=models/attacks/$FAMILY
mkdir -p "$RES" "$CKPT" "$DATA/poison" "$GRID_DIR/locks" logs

GRID=$GRID_DIR/grid_$FAMILY.txt
LINE=$(sed -n "$((TASK + 1))p" "$GRID")
[ -n "$LINE" ] || { echo "no grid line $TASK in $GRID"; exit 1; }
read -r KIND STRATEGY TARGET BUDGET STEALTH LREP <<< "$LINE"
# optional 6th column: repeat index for this line (overrides REP)
[ -n "${LREP:-}" ] && REP=$LREP
SUF=""; [ "$REP" -gt 0 ] && SUF="_r$REP"

run() { echo "+ $*"; [ "$DRY_RUN" = 1 ] || "$@"; }

# ---- GPU: under Slurm (--gres=gpu:1) Slurm sets CUDA_VISIBLE_DEVICES; by hand, claim one ----
# Manual runs claim an idle GPU: one flock per GPU id, and low memory use.
if [ "$DEVICE" = cuda ] && [ "$DRY_RUN" != 1 ] && [ -z "${SLURM_JOB_GPUS:-}" ]; then
  claimed=""
  while [ -z "$claimed" ]; do
    for g in $GPUS; do
      exec {fd}>"$GRID_DIR/locks/gpu_$g.lock"
      if flock -n "$fd"; then
        used=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
        if [ "$used" -lt 2000 ]; then
          export CUDA_VISIBLE_DEVICES=$g
          claimed=$g
          break
        fi
        flock -u "$fd"
      fi
      exec {fd}>&-
    done
    [ -n "$claimed" ] || { echo "no idle GPU among [$GPUS]; waiting"; sleep 60; }
  done
fi
if [ "$DEVICE" = cuda ]; then
  echo "task $TASK ($FAMILY): CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-none}"
fi

# ---- skip lines whose results already exist (safe restart after cancellation) ----
if [ "$KIND" = clean ]; then
  DONE_TAG=clean$SUF
else
  if [ "$STRATEGY" = gradient ]; then DONE_TAG=gradient_${FAMILY}_${TARGET}_${BUDGET}_p${STEALTH}$SUF
  else DONE_TAG=random_${TARGET}_${BUDGET}_p${STEALTH}$SUF; fi
fi
ALL_DONE=1
for T in $( [ "$KIND" = clean ] && cat "$GRID_DIR/targets.txt" || echo "$TARGET" ); do
  [ -f "$RES/${DONE_TAG}__${T}.json" ] || ALL_DONE=0
done
if [ "$ALL_DONE" = 1 ]; then echo "task $TASK ($FAMILY $DONE_TAG): results exist, skipping"; exit 0; fi

# ---- tag and poison ----
if [ "$KIND" = clean ]; then
  TAG=clean$SUF
  POISON_ARGS=()
  TARGETS=$(cat "$GRID_DIR/targets.txt")
else
  if [ "$STRATEGY" = gradient ]; then
    TAG=gradient_${FAMILY}_${TARGET}_${BUDGET}_p${STEALTH}$SUF
  else
    TAG=random_${TARGET}_${BUDGET}_p${STEALTH}$SUF      # model-free, shared across families
  fi
  POISON=$DATA/poison/$TAG.npz
  # generate once even when several tasks need the same poison
  if [ ! -f "$POISON" ]; then
    (
      flock 9
      [ -f "$POISON" ] || run python src/attack.py --split "$TRAIN_SPLIT" --target "$TARGET" \
          --budget "$BUDGET" --strategy "$STRATEGY" --attacker "$FAMILY" --seed "$REP" \
          --stealth_pct "$STEALTH" --out_file "$POISON"
    ) 9>"$POISON.lock"
  fi
  POISON_ARGS=(--poison "$POISON")
  TARGETS=$TARGET
fi

# ---- victim (same config as the clean victims in sbatch_*.sh) ----
case $FAMILY in
  mf)
    run python src/train_mf.py --out_dir "$DATA" --train_split "$TRAIN_SPLIT" --dev_split "$DEV_SPLIT" \
        --device "$DEVICE" --dim 128 --seed $((1 + REP)) --lr 5e-4 --epochs "$EPOCHS" --batch_size 1024 \
        ${POISON_ARGS[@]+"${POISON_ARGS[@]}"} --checkpoint "$CKPT/$TAG.pt"
    ;;
  cnn)
    run python src/train_cnn.py --out_dir "$DATA" --train_split "$TRAIN_SPLIT" --dev_split "$DEV_SPLIT" \
        --device "$DEVICE" --no-freeze_embeddings --filters 64 --seed $((1 + REP)) --lr 5e-4 \
        --epochs "$EPOCHS" --batch_size 1024 \
        ${POISON_ARGS[@]+"${POISON_ARGS[@]}"} --checkpoint "$CKPT/$TAG.pt"
    ;;
  gbdt)
    run python src/train_gbdt.py --out_dir "$DATA" --train_split "$TRAIN_SPLIT" --dev_split "$DEV_SPLIT" \
        --device "$DEVICE" --seed $((1 + REP)) --max_depth 8 --lr 0.03 --rounds "$ROUNDS" \
        ${POISON_ARGS[@]+"${POISON_ARGS[@]}"} --prefix "$CKPT/$TAG"
    ;;
  *) echo "unknown FAMILY $FAMILY"; exit 1 ;;
esac

# ---- evaluate on real dev users (clean: every target; poison: its own target) ----
for T in $TARGETS; do
  OUT=$RES/${TAG}__${T}.json
  case $FAMILY in
    gbdt) run python src/eval_transfer.py --family gbdt --prefix "$CKPT/$TAG" \
              --out_dir "$DATA" --dev_split "$DEV_SPLIT" --target "$T" --poison_tag "$TAG" --out "$OUT" ;;
    *)    run python src/eval_transfer.py --family "$FAMILY" --checkpoint "$CKPT/$TAG.pt" \
              --out_dir "$DATA" --dev_split "$DEV_SPLIT" --target "$T" --poison_tag "$TAG" --out "$OUT" ;;
  esac
done
echo "task $TASK done: $FAMILY $TAG"
