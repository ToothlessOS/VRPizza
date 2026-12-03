#!/bin/bash

# submit_rl_scaling.sh - run the three dataset-size RL arms side by side.
# Usage: sbatch scripts/submit_rl_scaling.sh
#
# The arms differ only in the population training instances come from: a fresh generator draw
# (`generated`), a fresh 100k draw from the 999k HGS pool (`hgs-1m`), or one fixed 100k subset
# of that pool (`hgs-100k`). Every arm trains on exactly 100,000 instances per epoch with the same
# POMO/REINFORCE recipe. Running them concurrently keeps their epoch counts aligned.
#
# Measure the target GPU before committing to the full 200 epochs:
#     .venv/bin/python scripts/benchmark_pomo_batch.py --batches 16 32 64 128
# The local 4060 probe measured ~2.3 GiB and ~0.4-0.7 s/step at B=64, so three concurrent arms
# need roughly 7 GiB of weights/activations plus CUDA contexts -- comfortable on a 48 GB L20.
# Validation is the memory peak (batch 256 x 8 augmentations); separate cards avoid it.
#
# A file-backed arm reads ~100k records per epoch (~19 s single-threaded, ~5 s with four workers).
# Spawned DataLoader workers re-import torch and rl4co at ~790 MB each; lower --num-workers before
# raising --mem-per-cpu if the host is the constraint.
#
# Requeueing: set RESUME=1 to pass --resume to every arm, which continues from each run's own
# `last.ckpt`. Leave it unset on the first launch, when no checkpoint exists yet.

#------------------------
# SLURM resource requests
#------------------------
#SBATCH -c 8
#SBATCH --mem-per-cpu=4G        # -> 32 GB; three main processes plus four workers each
#SBATCH --job-name=POMO-RL-SCALING
#SBATCH --partition=research-gpu
#SBATCH --gres=gpu:l20:3            # one card per arm; use gpu:1 and share one card if unavailable
#SBATCH --qos=qos_research
#SBATCH --time=4-00:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

#------------------------
# Environment setup
#------------------------
cd /dkucc/home/sc927/VRPizza
uv sync

export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

mkdir -p logs/rl_scaling
LOG_DIR=logs/rl_scaling

BATCH=${BATCH:-64}
SEED=${SEED:-0}
EPOCHS=${EPOCHS:-200}
RESUME_ARG=""
if [ "${RESUME:-0}" = "1" ]; then
    RESUME_ARG="--resume"
fi

# `.venv/bin/python` rather than `uv run`: concurrent `uv run` invocations contend on the
# environment lock, and `uv sync` above has already built everything they need.
CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1 \
    .venv/bin/python notebooks/experiments/POMO_og_scaling.py \
    --train-data generated --batch-size "$BATCH" --seed "$SEED" --epochs "$EPOCHS" \
    --num-workers 0 $RESUME_ARG > "$LOG_DIR/generated.log" 2>&1 &
GEN_PID=$!

CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 \
    .venv/bin/python notebooks/experiments/POMO_og_scaling.py \
    --train-data hgs-1m --batch-size "$BATCH" --seed "$SEED" --epochs "$EPOCHS" \
    --num-workers 4 $RESUME_ARG > "$LOG_DIR/hgs1m.log" 2>&1 &
HGS1M_PID=$!

CUDA_VISIBLE_DEVICES=2 PYTHONUNBUFFERED=1 \
    .venv/bin/python notebooks/experiments/POMO_og_scaling.py \
    --train-data hgs-100k --batch-size "$BATCH" --seed "$SEED" --epochs "$EPOCHS" \
    --num-workers 4 $RESUME_ARG > "$LOG_DIR/hgs100k.log" 2>&1 &
HGS100K_PID=$!

echo "generated (GPU 0) pid $GEN_PID -> $LOG_DIR/generated.log"
echo "hgs-1m    (GPU 1) pid $HGS1M_PID -> $LOG_DIR/hgs1m.log"
echo "hgs-100k  (GPU 2) pid $HGS100K_PID -> $LOG_DIR/hgs100k.log"

# Wait for all, then report: a failure in one must not be masked by another succeeding.
wait "$GEN_PID"
GEN_STATUS=$?
wait "$HGS1M_PID"
HGS1M_STATUS=$?
wait "$HGS100K_PID"
HGS100K_STATUS=$?

echo "generated exit $GEN_STATUS | hgs-1m exit $HGS1M_STATUS | hgs-100k exit $HGS100K_STATUS"
if [ "$GEN_STATUS" -ne 0 ] || [ "$HGS1M_STATUS" -ne 0 ] || [ "$HGS100K_STATUS" -ne 0 ]; then
    echo "At least one arm failed; see $LOG_DIR/."
    exit 1
fi

#------------------------
# Usage
#------------------------
# 1. Smoke-test every arm first (CPU-capable, no logging or checkpoints):
#        for arm in generated hgs-1m hgs-100k; do
#            .venv/bin/python notebooks/experiments/POMO_og_scaling.py --train-data "$arm" --smoke
#        done
# 2. Probe the target GPU: .venv/bin/python scripts/benchmark_pomo_batch.py --batches 16 32 64
# 3. Run this script:      sbatch scripts/submit_rl_scaling.sh
# 4. Watch an arm:         tail -f logs/rl_scaling/hgs100k.log
# 5. Requeue with:         RESUME=1 sbatch scripts/submit_rl_scaling.sh
# 6. Check job state:      sacct -j <JOBID> --format=JobID,State,ExitCode,MaxRSS,ReqMem,Elapsed
#
# Logs go to the dedicated SwanLab project `cvrp-rl-scaling`, one run per arm/seed/batch.
