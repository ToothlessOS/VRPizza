#!/bin/bash

# submit_lehd_abl_2n.sh - train and evaluate the three 2N action-space experiments
# of the LEHD action-space ablation.
#
# Usage:
#     sbatch scripts/submit_lehd_abl_2n.sh                    # 3 array tasks: sl, sync, rl
#     sbatch --array=0 scripts/submit_lehd_abl_2n.sh          # only aggregated SL
#     sbatch --array=1 scripts/submit_lehd_abl_2n.sh          # only per-action sync
#     sbatch --array=2 scripts/submit_lehd_abl_2n.sh          # only RL shared K=4
#     EVAL_ONLY=1 sbatch --array=0 scripts/submit_lehd_abl_2n.sh   # re-run eval only
#     LIMIT=8 sbatch --array=0 scripts/submit_lehd_abl_2n.sh       # smoke eval
#     SWAN_EXTRA="--no-swanlab" ...                            # disable eval SwanLab
#     EPOCHS=200 ...                                           # override 40 epochs
#
# Each array task:
#   1. trains one arm with the shared ablation recipe (LR 1e-4, WD 1e-6, gamma 1.0,
#      bf16-mixed, clip 1.0) under its own run label;
#   2. evaluates its last.ckpt with notebooks/eval_pomo.py only (no RRC), mirroring the
#      console output to SwanLab via scripts/swanlab_tee.py.
#
# Labels:
#     0 sl    -> lehd_abl_2n
#     1 sync  -> lehd_sync_abl_2n
#     2 rl    -> lehd_rl_shared_abl_2n   (shared baseline, K=4)
#
# Outputs:
#     logs/lehd_abl_2n/<arm>.log
#     results/<label>_eval_pomo.txt
#     logs/eval_pomo/<label>_results.npz
#
# For the N+1 action-space group use scripts/submit_lehd_abl_n1.sh.

#------------------------
# SLURM resource requests
#------------------------
#SBATCH --array=0-2
#SBATCH -c 16
#SBATCH --mem-per-cpu=4G
#SBATCH --job-name=LEHD-ABL-2N
#SBATCH --partition=research-gpu
#SBATCH --gres=gpu:l20:1
#SBATCH --qos=qos_research
#SBATCH --time=4-00:00:00
#SBATCH --output=%x-%A_%a.out
#SBATCH --error=%x-%A_%a.err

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
ACTION_SPACE="2n"
EVAL_ONLY=${EVAL_ONLY:-0}
EPOCHS=${EPOCHS:-}              # empty = training-script default (40 epochs)
LIMIT=${LIMIT:-}                # empty = full eval sets; e.g. 8 for a smoke test
DATASETS=${DATASETS:-"vrp100_test_lkh vrp200_test_lkh vrp500_test_lkh vrp1000_test_lkh vrplib_192instances"}
SWAN_EXTRA=${SWAN_EXTRA:-}      # e.g. "--no-swanlab" for a dry run
SAVE_INTERVAL=${SAVE_INTERVAL:-600}

ARMS=(sl sync rl)
if [ -n "${ARM:-}" ]; then
    case "$ARM" in
        sl|sync|rl) ;;
        *) echo "ARM must be one of sl, sync, rl (got '$ARM')" >&2; exit 2 ;;
    esac
    TASK_ARM="$ARM"
else
    IDX=${SLURM_ARRAY_TASK_ID:-0}
    if [ "$IDX" -lt 0 ] || [ "$IDX" -ge 3 ]; then
        echo "array index must be 0, 1 or 2 (got '$IDX')" >&2
        exit 2
    fi
    TASK_ARM=${ARMS[$IDX]}
fi

case "$TASK_ARM" in
    sl)
        LABEL="lehd_abl_2n"
        TRAIN_CMD=(.venv/bin/python notebooks/POMO_sl_lehd.py --action-space "$ACTION_SPACE" --precision bf16-mixed)
        ;;
    sync)
        LABEL="lehd_sync_abl_2n"
        TRAIN_CMD=(.venv/bin/python notebooks/experiments/POMO_sl_lehd_sync.py --action-space "$ACTION_SPACE" --precision bf16-mixed)
        ;;
    rl)
        LABEL="lehd_rl_shared_abl_2n"
        TRAIN_CMD=(.venv/bin/python notebooks/POMO_rl_lehd.py --action-space "$ACTION_SPACE" --baseline shared --num-samples 4)
        ;;
esac
EVAL_SWAN_PROJECT=${EVAL_SWAN_PROJECT:-cvrp-lehd-2n}

if [ -n "$EPOCHS" ]; then
    TRAIN_CMD+=(--max-epochs "$EPOCHS")
fi

LOG_DIR="logs/lehd_abl_2n"
mkdir -p "$LOG_DIR" logs/eval_pomo results

echo "[submit_lehd_abl_2n] arm=$TASK_ARM label=$LABEL action_space=$ACTION_SPACE" \
     "epochs=${EPOCHS:-default} eval_only=$EVAL_ONLY"

#------------------------
# Stage 1: training
#------------------------
if [ "$EVAL_ONLY" != "1" ]; then
    TRAIN_LOG="$LOG_DIR/${TASK_ARM}.log"
    echo "[submit_lehd_abl_2n] training -> $TRAIN_LOG"
    "${TRAIN_CMD[@]}" 2>&1 | tee "$TRAIN_LOG"
    TRAIN_STATUS=${PIPESTATUS[0]}
    echo "[submit_lehd_abl_2n] training exit $TRAIN_STATUS"
    if [ "$TRAIN_STATUS" -ne 0 ]; then
        echo "[submit_lehd_abl_2n] training failed; skipping evaluation" >&2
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
        echo "[submit_lehd_abl_2n] no checkpoints/${LABEL}-*/last.ckpt found" >&2
        exit 1
    fi
    CKPT_PATH=$(ls -1t "${CKPTS[@]}" | head -n 1)
fi
if [ ! -f "$CKPT_PATH" ]; then
    echo "[submit_lehd_abl_2n] checkpoint not found: $CKPT_PATH" >&2
    exit 2
fi

LIMIT_ARGS=""
if [ -n "$LIMIT" ]; then
    LIMIT_ARGS="--limit $LIMIT"
fi

POMO_TXT="results/${LABEL}_eval_pomo.txt"
POMO_OUT="logs/eval_pomo/${LABEL}_results.npz"
POMO_NAME="${LABEL}-eval-pomo"

echo "[submit_lehd_abl_2n] POMO eval $LABEL <- $CKPT_PATH"
echo "[submit_lehd_abl_2n] log $POMO_TXT  npz $POMO_OUT  swanlab=$EVAL_SWAN_PROJECT/$POMO_NAME"
.venv/bin/python scripts/swanlab_tee.py \
    --project "$EVAL_SWAN_PROJECT" --name "$POMO_NAME" \
    --log-file "$POMO_TXT" --save-interval "$SAVE_INTERVAL" $SWAN_EXTRA \
    --config task=pomo --config ablation=2N --config arm="$TASK_ARM" \
    --config label="$LABEL" --config action_space="$ACTION_SPACE" \
    --config checkpoint="$CKPT_PATH" --config datasets="$DATASETS" \
    --config limit="${LIMIT:-full}" \
    -- .venv/bin/python notebooks/eval_pomo.py \
        --checkpoint "${LABEL}=${CKPT_PATH}" \
        --datasets $DATASETS $LIMIT_ARGS \
        --out "$POMO_OUT"
EVAL_STATUS=$?
echo "[submit_lehd_abl_2n] POMO eval exit $EVAL_STATUS"
exit "$EVAL_STATUS"

#------------------------
# Usage notes
#------------------------
# 1. Smoke evaluation after a short training run:
#        EPOCHS=1 LIMIT=8 sbatch --array=0 scripts/submit_lehd_abl_2n.sh
# 2. Re-evaluate an existing checkpoint (no training):
#        EVAL_ONLY=1 CKPT=~/VRPizza/checkpoints/<run>/last.ckpt \
#            sbatch --array=0 scripts/submit_lehd_abl_2n.sh
# 3. Watch the logs:
#        tail -f logs/lehd_abl_2n/sl.log
#        tail -f results/lehd_abl_2n_eval_pomo.txt
# 4. Re-print a saved result without inference:
#        .venv/bin/python notebooks/eval_pomo.py --report-from logs/eval_pomo/lehd_abl_2n_results.npz
