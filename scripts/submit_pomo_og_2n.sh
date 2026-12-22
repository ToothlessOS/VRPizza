#!/bin/bash

# submit_pomo_og_2n.sh - train and evaluate plain POMO REINFORCE on generated CVRP100
# with the 2N (customer, via_depot) action space.
#
# Usage:
#     sbatch scripts/submit_pomo_og_2n.sh
#     EPOCHS=1 BATCH=4 sbatch scripts/submit_pomo_og_2n.sh          # short pilot
#     RESUME=1 sbatch scripts/submit_pomo_og_2n.sh                  # continue last.ckpt
#     EVAL_ONLY=1 CKPT=~/VRPizza/checkpoints/<run>/last.ckpt \
#         sbatch scripts/submit_pomo_og_2n.sh                       # re-run eval only
#     LIMIT=8 sbatch scripts/submit_pomo_og_2n.sh                   # smoke eval
#     SWANLAB_PROJECT=cvrp-lehd-2n sbatch scripts/submit_pomo_og_2n.sh
#     SWAN_EXTRA="--no-swanlab" sbatch scripts/submit_pomo_og_2n.sh
#
# The training recipe matches notebooks/POMO_og.py (POMO's original REINFORCE shared-baseline
# setup): 200 epochs x 100,000 generated CVRP100 instances, batch 64, LR 1e-4, weight decay
# 1e-6, bf16-mixed, no LR decay, gradient clip 1.0. Validation is the same file-backed
# held-out subset with 8 augmentations x N starts.
#
# Stage 1 writes logs/pomo_og_2n/train.log and checkpoints under checkpoints/rl_2n-*/.
# Stage 2 runs notebooks/eval_pomo.py only (no RRC) through scripts/swanlab_tee.py, writing
# results/rl_2n_eval_pomo.txt and logs/eval_pomo/rl_2n_results.npz.

#------------------------
# SLURM resource requests
#------------------------
#SBATCH -c 8
#SBATCH --mem-per-cpu=4G        # -> 32 GB
#SBATCH --job-name=POMO-RL-2N
#SBATCH --partition=mix-gpu
#SBATCH --gres=gpu:l20:1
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
export PYTHONUNBUFFERED=1

#------------------------
# Configuration
#------------------------
LABEL="rl_2n"
EPOCHS=${EPOCHS:-200}
BATCH=${BATCH:-64}
SEED=${SEED:-0}
PRECISION=${PRECISION:-bf16-mixed}
RESUME=${RESUME:-0}
EVAL_ONLY=${EVAL_ONLY:-0}
LIMIT=${LIMIT:-}                # empty = full eval sets; e.g. 8 for a smoke test
DATASETS=${DATASETS:-"vrp100_test_lkh vrp200_test_lkh vrp500_test_lkh vrp1000_test_lkh vrplib_192instances"}
SWANLAB_PROJECT=${SWANLAB_PROJECT:-cvrp-pomo-2n}
SWAN_EXTRA=${SWAN_EXTRA:-}      # e.g. "--no-swanlab" for a dry run
SAVE_INTERVAL=${SAVE_INTERVAL:-600}

RESUME_ARG=""
if [ "$RESUME" = "1" ]; then
    RESUME_ARG="--resume"
fi

mkdir -p logs/pomo_og_2n logs/eval_pomo results

echo "[submit_pomo_og_2n] label=$LABEL epochs=$EPOCHS batch=$BATCH seed=$SEED" \
     "precision=$PRECISION resume=$RESUME eval_only=$EVAL_ONLY project=$SWANLAB_PROJECT"

#------------------------
# Stage 1: training
#------------------------
if [ "$EVAL_ONLY" != "1" ]; then
    TRAIN_LOG="logs/pomo_og_2n/train.log"
    echo "[submit_pomo_og_2n] training -> $TRAIN_LOG"
    .venv/bin/python notebooks/experiments/POMO_og_2n.py \
        --epochs "$EPOCHS" --batch-size "$BATCH" --seed "$SEED" \
        --precision "$PRECISION" --swanlab-project "$SWANLAB_PROJECT" \
        $RESUME_ARG 2>&1 | tee "$TRAIN_LOG"
    TRAIN_STATUS=${PIPESTATUS[0]}
    echo "[submit_pomo_og_2n] training exit $TRAIN_STATUS"
    if [ "$TRAIN_STATUS" -ne 0 ]; then
        echo "[submit_pomo_og_2n] training failed; skipping evaluation" >&2
        exit "$TRAIN_STATUS"
    fi
fi

#------------------------
# Stage 2: POMO evaluation (no RRC), mirrored to SwanLab
#------------------------
if [ -n "${CKPT:-}" ]; then
    CKPT_PATH="$CKPT"
else
    shopt -s nullglob
    CKPTS=(checkpoints/${LABEL}-*/last.ckpt)
    shopt -u nullglob
    if [ "${#CKPTS[@]}" -eq 0 ]; then
        echo "[submit_pomo_og_2n] no checkpoints/${LABEL}-*/last.ckpt found" >&2
        exit 1
    fi
    CKPT_PATH=$(ls -1t "${CKPTS[@]}" | head -n 1)
fi
if [ ! -f "$CKPT_PATH" ]; then
    echo "[submit_pomo_og_2n] checkpoint not found: $CKPT_PATH" >&2
    exit 2
fi

LIMIT_ARGS=""
if [ -n "$LIMIT" ]; then
    LIMIT_ARGS="--limit $LIMIT"
fi

POMO_TXT="results/${LABEL}_eval_pomo.txt"
POMO_OUT="logs/eval_pomo/${LABEL}_results.npz"
POMO_NAME="${LABEL}-eval-pomo"

echo "[submit_pomo_og_2n] POMO eval $LABEL <- $CKPT_PATH"
echo "[submit_pomo_og_2n] log $POMO_TXT  npz $POMO_OUT  swanlab=$SWANLAB_PROJECT/$POMO_NAME"
.venv/bin/python scripts/swanlab_tee.py \
    --project "$SWANLAB_PROJECT" --name "$POMO_NAME" \
    --log-file "$POMO_TXT" --save-interval "$SAVE_INTERVAL" $SWAN_EXTRA \
    --config task=pomo --config arm=rl_2n --config action_space=2n \
    --config label="$LABEL" --config checkpoint="$CKPT_PATH" \
    --config datasets="$DATASETS" --config limit="${LIMIT:-full}" \
    -- .venv/bin/python notebooks/eval_pomo.py \
        --checkpoint "${LABEL}=${CKPT_PATH}" \
        --datasets $DATASETS $LIMIT_ARGS \
        --out "$POMO_OUT"
EVAL_STATUS=$?
echo "[submit_pomo_og_2n] POMO eval exit $EVAL_STATUS"
exit "$EVAL_STATUS"

#------------------------
# Usage notes
#------------------------
# 1. Smoke training + eval on a short budget:
#        EPOCHS=1 BATCH=4 LIMIT=8 sbatch scripts/submit_pomo_og_2n.sh
#        (or locally: .venv/bin/python notebooks/experiments/POMO_og_2n.py --smoke)
# 2. Requeue a time-limited run:
#        RESUME=1 sbatch scripts/submit_pomo_og_2n.sh
# 3. Re-evaluate an existing checkpoint:
#        EVAL_ONLY=1 CKPT=~/VRPizza/checkpoints/<run>/last.ckpt \
#            sbatch scripts/submit_pomo_og_2n.sh
# 4. Watch the logs:
#        tail -f logs/pomo_og_2n/train.log
#        tail -f results/rl_2n_eval_pomo.txt
# 5. Re-print a saved result without inference:
#        .venv/bin/python notebooks/eval_pomo.py --report-from logs/eval_pomo/rl_2n_results.npz
