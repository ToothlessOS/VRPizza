#!/bin/bash

# submit_lehd_sync.sh - per-action ("sync") LEHD training on one GPU.
#
# Usage:
#     sbatch scripts/submit_lehd_sync.sh                          # full 40 epochs, bf16-mixed
    ACTION_SPACE=2n sbatch scripts/submit_lehd_sync.sh           # 2N action-space arm
#     EPOCHS=2 sbatch scripts/submit_lehd_sync.sh                 # short pilot
#     SMOKE=1 sbatch scripts/submit_lehd_sync.sh                  # pipeline check
#     RESUME=1 EPOCHS=40 sbatch scripts/submit_lehd_sync.sh       # continue last.ckpt
#     PRECISION=bf16-mixed sbatch scripts/submit_lehd_sync.sh     # dtype ablation
#     CACHE_ENCODER=1 sbatch scripts/submit_lehd_sync.sh          # speed ablation
#
# This is the per-decoding-action arm: one optimizer step per teacher action, with the
# encoder recomputed at every step, against the reference's schedule
# (`REF/VRPTrainer.py:162-207`). It is much more expensive than the aggregated
# `notebooks/POMO_sl_lehd.py` arm, so run the smoke and a 1-2 epoch pilot before the full run.
#
# Run name and checkpoint directory are derived from PRECISION (and the script's batch/weight
# decay), not from EPOCHS. On a requeue, pass the same PRECISION and EPOCHS as the original:
# the epoch-count argument is the total budget, and the LR milestones are built from it.
#
# The run logs to the dedicated SwanLab project `cvrp-lehd-sync`.

#------------------------
# SLURM resource requests
#------------------------
#SBATCH -c 8
#SBATCH --mem-per-cpu=4G        # -> 32 GB; main process plus eight spawned DataLoader workers
#SBATCH --job-name=LEHD-SYNC
#SBATCH --partition=research-gpu
#SBATCH --gres=gpu:l20:1            # one card; switch to gpu:1 if the l20 pool is busy
#SBATCH --qos=qos_research
#SBATCH --time=4-00:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

#------------------------
# Environment setup
#------------------------
set -uo pipefail

cd /dkucc/home/sc927/VRPizza
uv sync

export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

mkdir -p logs/lehd_sync
LOG_DIR=logs/lehd_sync

PRECISION=${PRECISION:-bf16-mixed}
EPOCHS=${EPOCHS:-40}
RESUME=${RESUME:-0}
CACHE_ENCODER=${CACHE_ENCODER:-0}
NUM_WORKERS=${NUM_WORKERS:-8}
SMOKE=${SMOKE:-0}
ACTION_SPACE=${ACTION_SPACE:-n+1}

ARGS=(--precision "$PRECISION" --max-epochs "$EPOCHS" --num-workers "$NUM_WORKERS" --action-space "$ACTION_SPACE")
if [ "$CACHE_ENCODER" = "1" ]; then
    ARGS+=(--cache-encoder)
fi
if [ "$RESUME" = "1" ]; then
    ARGS+=(--resume)
fi
if [ "$SMOKE" = "1" ]; then
    ARGS+=(--smoke)
fi

LOG="$LOG_DIR/sync-$(date +%Y%m%d-%H%M%S).log"
echo "precision=$PRECISION epochs=$EPOCHS resume=$RESUME cache_encoder=$CACHE_ENCODER" \
     "workers=$NUM_WORKERS smoke=$SMOKE action_space=$ACTION_SPACE -> $LOG"

# `.venv/bin/python` rather than `uv run`: `uv sync` above has already built the environment,
# and a concurrent `uv run` would contend on the lock.
CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 \
    .venv/bin/python notebooks/experiments/POMO_sl_lehd_sync.py "${ARGS[@]}" \
    2>&1 | tee "$LOG"
STATUS=${PIPESTATUS[0]}

echo "exit $STATUS; log $LOG"
if [ "$STATUS" -ne 0 ]; then
    echo "training failed; see $LOG and the SLURM .err file."
fi
exit "$STATUS"

#------------------------
# Usage notes
#------------------------
# 1. Smoke first (cheap; no SwanLab logging or checkpoints):
#        SMOKE=1 sbatch scripts/submit_lehd_sync.sh
# 2. Then a short pilot; compare train/loss stability and val/reward_greedy against the
#    aggregated `lehd-` arm on the same data:
#        EPOCHS=2 sbatch scripts/submit_lehd_sync.sh
# 3. Full run:
#        sbatch scripts/submit_lehd_sync.sh
# 4. Requeue after a time limit:
#        RESUME=1 EPOCHS=40 sbatch scripts/submit_lehd_sync.sh
# 5. Watch the log:
#        tail -f logs/lehd_sync/sync-*.log
# 6. Check job state:
#        sacct -j <JOBID> --format=JobID,State,ExitCode,MaxRSS,ReqMem,Elapsed
#
# Memory: each spawned DataLoader worker re-imports torch and rl4co (~790 MB); lower
# NUM_WORKERS before raising --mem-per-cpu if the host is the constraint.
#
# Evaluate the checkpoint with the normal drivers; the run prefix is `lehd_sync`:
#     .venv/bin/python notebooks/eval_pomo.py --checkpoint lehd_sync=<ckpt> --datasets vrp100_test_lkh
#     .venv/bin/python notebooks/eval_rrc.py --checkpoints lehd_sync --datasets vrp100_test_lkh
