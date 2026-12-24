#!/bin/bash

# submit_lehd_abl_200_epochs.sh - 200-epoch continuation of the three promising
# action-space ablation runs, saved under a new SwanLab project and checkpoint suffix.
#
# Runs (job array 0-2):
#     0 sl_n1  -> lehd_abl (N+1, aggregated SL, LEHD partials)
#     1 rl_n1  -> lehd_rl_shared_abl (N+1, RL shared baseline K=4, LEHD partials)
#     2 rl_2n  -> lehd_rl_shared_abl_2n (2N, RL shared baseline K=4, LEHD partials)
#
# Usage:
#     sbatch scripts/submit_lehd_abl_200_epochs.sh
#     sbatch --array=0 scripts/submit_lehd_abl_200_epochs.sh        # one arm only
#     RESUME=1 sbatch --array=0 scripts/submit_lehd_abl_200_epochs.sh  # continue last.ckpt
#     EVAL_ONLY=1 CKPT=<path> sbatch --array=0 scripts/submit_lehd_abl_200_epochs.sh
#     SWANLAB_PROJECT=my-project sbatch scripts/submit_lehd_abl_200_epochs.sh
#
# Everything else matches the current six-run ablation recipe (LR 1e-4, WD 1e-6,
# gamma 1.0, bf16-mixed, clip 1.0, effective batch 1024). Only:
#   * --max-epochs 200 (default here),
#   * --run-suffix 200-epochs, appended to the run/checkpoint directory name so the existing
#     40-epoch checkpoints are not overwritten,
#   * --swanlab-project cvrp-lehd-200-epochs (override with SWANLAB_PROJECT).
#
# Each array task trains, then evaluates its checkpoint with notebooks/eval_pomo.py only
# (no RRC) through scripts/swanlab_tee.py. Evaluation labels/results also carry the epoch
# suffix (e.g. lehd_abl_200e), so they do not overwrite the 40-epoch results.

#------------------------
# SLURM resource requests
#------------------------
#SBATCH --array=0-2
#SBATCH -c 16
#SBATCH --mem-per-cpu=4G        # -> 64 GB; 8 DataLoader workers plus the training process
#SBATCH --job-name=LEHD-ABL-200E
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
EPOCHS=${EPOCHS:-200}
RUN_SUFFIX=${RUN_SUFFIX:-${EPOCHS}-epochs}
SWANLAB_PROJECT=${SWANLAB_PROJECT:-cvrp-lehd-200-epochs}
RESUME=${RESUME:-0}
EVAL_ONLY=${EVAL_ONLY:-0}
LIMIT=${LIMIT:-}                # empty = full eval sets; e.g. 8 for a smoke test
DATASETS=${DATASETS:-"vrp100_test_lkh vrp200_test_lkh vrp500_test_lkh vrp1000_test_lkh vrplib_192instances"}
SWAN_EXTRA=${SWAN_EXTRA:-}      # e.g. "--no-swanlab" for a dry run
SAVE_INTERVAL=${SAVE_INTERVAL:-600}

ARMS=(sl_n1 rl_n1 rl_2n)
if [ -n "${ARM:-}" ]; then
    case "$ARM" in
        sl_n1|rl_n1|rl_2n) ;;
        *) echo "ARM must be one of sl_n1, rl_n1, rl_2n (got '$ARM')" >&2; exit 2 ;;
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
    sl_n1)
        LABEL="lehd_abl"
        TRAIN_CMD=(.venv/bin/python notebooks/POMO_sl_lehd.py --action-space n+1 --precision bf16-mixed)
        ;;
    rl_n1)
        LABEL="lehd_rl_shared_abl"
        TRAIN_CMD=(.venv/bin/python notebooks/POMO_rl_lehd.py --action-space n+1 --baseline shared --num-samples 4)
        ;;
    rl_2n)
        LABEL="lehd_rl_shared_abl_2n"
        TRAIN_CMD=(.venv/bin/python notebooks/POMO_rl_lehd.py --action-space 2n --baseline shared --num-samples 4)
        ;;
esac

TRAIN_CMD+=(--max-epochs "$EPOCHS" --run-suffix "$RUN_SUFFIX" --swanlab-project "$SWANLAB_PROJECT")
if [ "$RESUME" = "1" ]; then
    TRAIN_CMD+=(--resume)
fi

LOG_DIR="logs/lehd_abl_200_epochs"
mkdir -p "$LOG_DIR" logs/eval_pomo results

echo "[submit_lehd_abl_200_epochs] arm=$TASK_ARM label=$LABEL epochs=$EPOCHS" \
     "suffix=$RUN_SUFFIX project=$SWANLAB_PROJECT resume=$RESUME eval_only=$EVAL_ONLY"

#------------------------
# Stage 1: training
#------------------------
if [ "$EVAL_ONLY" != "1" ]; then
    TRAIN_LOG="$LOG_DIR/${TASK_ARM}.log"
    echo "[submit_lehd_abl_200_epochs] training -> $TRAIN_LOG"
    "${TRAIN_CMD[@]}" 2>&1 | tee "$TRAIN_LOG"
    TRAIN_STATUS=${PIPESTATUS[0]}
    echo "[submit_lehd_abl_200_epochs] training exit $TRAIN_STATUS"
    if [ "$TRAIN_STATUS" -ne 0 ]; then
        echo "[submit_lehd_abl_200_epochs] training failed; skipping evaluation" >&2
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
    CKPTS=(checkpoints/${LABEL}-*${RUN_SUFFIX}/last.ckpt)
    shopt -u nullglob
    if [ "${#CKPTS[@]}" -eq 0 ]; then
        echo "[submit_lehd_abl_200_epochs] no checkpoints/${LABEL}-*${RUN_SUFFIX}/last.ckpt found" >&2
        exit 1
    fi
    CKPT_PATH=$(ls -1t "${CKPTS[@]}" | head -n 1)
fi
if [ ! -f "$CKPT_PATH" ]; then
    echo "[submit_lehd_abl_200_epochs] checkpoint not found: $CKPT_PATH" >&2
    exit 2
fi

LIMIT_ARGS=""
if [ -n "$LIMIT" ]; then
    LIMIT_ARGS="--limit $LIMIT"
fi

EVAL_LABEL="${LABEL}_${EPOCHS}e"
POMO_TXT="results/${EVAL_LABEL}_eval_pomo.txt"
POMO_OUT="logs/eval_pomo/${EVAL_LABEL}_results.npz"
POMO_NAME="${EVAL_LABEL}-eval-pomo"

echo "[submit_lehd_abl_200_epochs] POMO eval $EVAL_LABEL <- $CKPT_PATH"
echo "[submit_lehd_abl_200_epochs] log $POMO_TXT  npz $POMO_OUT  swanlab=$SWANLAB_PROJECT/$POMO_NAME"
.venv/bin/python scripts/swanlab_tee.py \
    --project "$SWANLAB_PROJECT" --name "$POMO_NAME" \
    --log-file "$POMO_TXT" --save-interval "$SAVE_INTERVAL" $SWAN_EXTRA \
    --config task=pomo --config ablation=200-epochs --config arm="$TASK_ARM" \
    --config label="$LABEL" --config run_suffix="$RUN_SUFFIX" \
    --config checkpoint="$CKPT_PATH" --config datasets="$DATASETS" \
    --config limit="${LIMIT:-full}" \
    -- .venv/bin/python notebooks/eval_pomo.py \
        --checkpoint "${EVAL_LABEL}=${CKPT_PATH}" \
        --datasets $DATASETS $LIMIT_ARGS \
        --out "$POMO_OUT"
EVAL_STATUS=$?
echo "[submit_lehd_abl_200_epochs] POMO eval exit $EVAL_STATUS"
exit "$EVAL_STATUS"

#------------------------
# Usage notes
#------------------------
# 1. Watch training:
#        tail -f logs/lehd_abl_200_epochs/sl_n1.log
#        tail -f logs/lehd_abl_200_epochs/rl_n1.log
#        tail -f logs/lehd_abl_200_epochs/rl_2n.log
# 2. Requeue after a time limit (same directory because the suffix is unchanged):
#        RESUME=1 sbatch scripts/submit_lehd_abl_200_epochs.sh
# 3. Re-run evaluation without training:
#        EVAL_ONLY=1 CKPT=~/VRPizza/checkpoints/<run>-200-epochs/last.ckpt \
#            sbatch --array=0 scripts/submit_lehd_abl_200_epochs.sh
# 4. New checkpoints land under checkpoints/<run_name>-200-epochs/; the old 40-epoch
#    directories are untouched. New SwanLab project: cvrp-lehd-200-epochs.
