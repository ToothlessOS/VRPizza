#!/bin/bash

# submit_eval_lehd_sync.sh - evaluate the `lehd_sync` run with both evaluation drivers.
#
# Usage:
#     sbatch scripts/submit_eval_lehd_sync.sh                 # POMO, then RRC
#     TASK=pomo sbatch scripts/submit_eval_lehd_sync.sh       # POMO only
#     TASK=rrc  sbatch scripts/submit_eval_lehd_sync.sh       # RRC only
#     LIMIT=8 RRC_BUDGETS="1 2 5" sbatch scripts/submit_eval_lehd_sync.sh   # cheap smoke
#     CKPT=~/VRPizza/checkpoints/<run>/last.ckpt sbatch scripts/submit_eval_lehd_sync.sh
#     POMO_ARGS="--num-starts 1 --num-augment 1" RRC_INIT=greedy \
#         RRC_NUM_AUGMENT=1 sbatch scripts/submit_eval_lehd_sync.sh   # LEHD greedy preset
#     DATASETS="vrp1000_test_lkh" APPEND=1 TASK=rrc sbatch ...    # rerun one dataset
#     SPLIT_RRC=0 sbatch scripts/submit_eval_lehd_sync.sh      # one combined RRC invocation
#
# Outputs:
#     results/lehd_sync_eval_pomo.txt
#     results/lehd_sync_eval_rrc.txt
#     logs/eval_pomo/lehd_sync_results.npz
#     logs/eval_rrc/lehd_sync_<dataset>.npz    (SPLIT_RRC=1, the default)
#     logs/eval_rrc/lehd_sync_results.npz      (SPLIT_RRC=0)
#
# The defaults follow scripts/submit_rrc.sh's primary arm: the plain POMO rollout at
# 8 augmentations x N starts, and RRC from the matched multistart incumbent with one
# reconstruction augmentation. That pairing cross-checks: eval_pomo's `lehd_sync` row
# should match eval_rrc's `lehd_sync_ms8xN` baseline row on the same dataset. For the
# LEHD greedy protocol, use the preset above on both stages.
#
# RRC runs one dataset per process so a time-limit kill preserves the datasets already
# finished (the driver saves its .npz only after all its datasets complete). Every
# stage's console output is mirrored to SwanLab project `cvrp-lehd-sync` - the same
# project as the training run - by scripts/swanlab_tee.py.

#------------------------
# SLURM resource requests
#------------------------
#SBATCH -c 8
#SBATCH --mem-per-cpu=4G        # -> 32 GB; these drivers spawn no DataLoader workers
#SBATCH --job-name=EVAL-LEHD-SYNC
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
export PYTHONUNBUFFERED=1

mkdir -p logs/eval_pomo logs/eval_rrc results

#------------------------
# Configuration
#------------------------
TASK=${TASK:-all}
LABEL=${LABEL:-lehd_sync}
CKPT=${CKPT:-checkpoints/lehd_sync-vrp100-lr-0.0001-wd-1e-06-B-1024-p-32true/last.ckpt}
DATASETS=${DATASETS:-"vrp100_test_lkh vrp200_test_lkh vrp500_test_lkh vrp1000_test_lkh vrplib_192instances"}
LIMIT=${LIMIT:-}                # empty = full set; e.g. 8 for a smoke test

POMO_ARGS=${POMO_ARGS:-}        # e.g. "--num-starts 1 --num-augment 1"
RRC_INIT=${RRC_INIT:-multistart}
RRC_NUM_AUGMENT=${RRC_NUM_AUGMENT:-8}
RRC_RECON_AUGMENT=${RRC_RECON_AUGMENT:-1}
RRC_BUDGETS=${RRC_BUDGETS:-"50 100 300 500 1000"}
RRC_BATCH_SIZE=${RRC_BATCH_SIZE:-}
SPLIT_RRC=${SPLIT_RRC:-1}
APPEND=${APPEND:-0}             # append to the RRC txt on a partial rerun

POMO_TXT=${POMO_TXT:-results/lehd_sync_eval_pomo.txt}
RRC_TXT=${RRC_TXT:-results/lehd_sync_eval_rrc.txt}
POMO_OUT=${POMO_OUT:-logs/eval_pomo/lehd_sync_results.npz}
RRC_OUT_DIR=${RRC_OUT_DIR:-logs/eval_rrc}

SWAN_PROJECT=${SWAN_PROJECT:-cvrp-lehd-sync}
POMO_NAME=${POMO_NAME:-lehd_sync-eval-pomo}
RRC_NAME=${RRC_NAME:-lehd_sync-eval-rrc}
SAVE_INTERVAL=${SAVE_INTERVAL:-600}
SWAN_EXTRA=${SWAN_EXTRA:-}      # e.g. "--no-swanlab" for a dry run

#------------------------
# Validation
#------------------------
case "$TASK" in
    all|pomo|rrc) ;;
    *) echo "TASK must be one of all, pomo, rrc (got '$TASK')" >&2; exit 2 ;;
esac

case "$RRC_NUM_AUGMENT" in
    1|8) ;;
    *) echo "RRC_NUM_AUGMENT must be 1 or 8 (got '$RRC_NUM_AUGMENT')" >&2; exit 2 ;;
esac

# Expand a leading ~ from an environment override; repo-relative paths work after the cd.
case "$CKPT" in
    "~/"*) CKPT="$HOME/${CKPT#\~/}" ;;
esac
if [ ! -f "$CKPT" ]; then
    echo "checkpoint not found: $CKPT" >&2
    exit 2
fi

LIMIT_ARGS=""
if [ -n "$LIMIT" ]; then
    LIMIT_ARGS="--limit $LIMIT"
fi

RRC_ARGS="--rrc-init $RRC_INIT --num-augment $RRC_NUM_AUGMENT --rrc-num-augment $RRC_RECON_AUGMENT"
if [ -n "$RRC_BATCH_SIZE" ]; then
    RRC_ARGS="$RRC_ARGS --batch-size $RRC_BATCH_SIZE"
fi
# --rrc-budgets is nargs="+": keep it last so it cannot swallow another flag.
RRC_BUDGET_ARGS="--rrc-budgets $RRC_BUDGETS"

#------------------------
# Signal forwarding
#------------------------
# SLURM sends SIGTERM at the time limit; pass it to the wrapper so it can finalize the
# SwanLab run and the txt file. The wrapper forwards it to the evaluation child.
CHILD_PID=""
on_term() {
    trap - TERM INT
    echo "[submit_eval] caught signal; forwarding to ${CHILD_PID:-none}" >&2
    if [ -n "${CHILD_PID:-}" ] && kill -0 "$CHILD_PID" 2>/dev/null; then
        kill -TERM "$CHILD_PID" 2>/dev/null || true
        wait "$CHILD_PID" 2>/dev/null || true
    fi
    exit 143
}
trap on_term TERM INT

run_wrapped() {
    "$@" &
    CHILD_PID=$!
    wait "$CHILD_PID"
    local status=$?
    CHILD_PID=""
    return "$status"
}

POMO_STATUS=0
RRC_STATUS=0

#------------------------
# Stage 1: plain POMO
#------------------------
if [ "$TASK" = "all" ] || [ "$TASK" = "pomo" ]; then
    echo "[submit_eval] POMO -> $POMO_TXT"
    run_wrapped .venv/bin/python scripts/swanlab_tee.py \
        --project "$SWAN_PROJECT" --name "$POMO_NAME" \
        --log-file "$POMO_TXT" --save-interval "$SAVE_INTERVAL" $SWAN_EXTRA \
        --config task=pomo --config checkpoint="$CKPT" \
        --config datasets="$DATASETS" --config limit="${LIMIT:-full}" \
        -- .venv/bin/python notebooks/eval_pomo.py \
            --checkpoint "${LABEL}=${CKPT}" \
            --datasets $DATASETS $LIMIT_ARGS \
            --out "$POMO_OUT" $POMO_ARGS
    POMO_STATUS=$?
    echo "[submit_eval] POMO exit $POMO_STATUS"
fi

#------------------------
# Stage 2: Random Re-Construct
#------------------------
if [ "$TASK" = "all" ] || [ "$TASK" = "rrc" ]; then
    if [ "$SPLIT_RRC" = "1" ]; then
        FIRST=1
        for DS in $DATASETS; do
            APPEND_ARG=""
            if [ "$APPEND" = "1" ] || [ "$FIRST" = "0" ]; then
                APPEND_ARG="--append"
            fi
            FIRST=0
            echo "[submit_eval] RRC $DS -> $RRC_TXT"
            run_wrapped .venv/bin/python scripts/swanlab_tee.py \
                --project "$SWAN_PROJECT" --name "$RRC_NAME" \
                --group "$RRC_NAME" --tag "$DS" \
                --log-file "$RRC_TXT" $APPEND_ARG \
                --save-interval "$SAVE_INTERVAL" $SWAN_EXTRA \
                --config task=rrc --config checkpoint="$CKPT" \
                --config dataset="$DS" --config limit="${LIMIT:-full}" \
                -- .venv/bin/python notebooks/eval_rrc.py \
                    --checkpoint "${LABEL}=${CKPT}" \
                    --datasets "$DS" $LIMIT_ARGS \
                    --out "${RRC_OUT_DIR}/${LABEL}_${DS}.npz" \
                    $RRC_ARGS $RRC_BUDGET_ARGS
            STATUS=$?
            echo "[submit_eval] RRC $DS exit $STATUS"
            if [ "$STATUS" -ne 0 ]; then
                RRC_STATUS=$STATUS
            fi
        done
    else
        echo "[submit_eval] RRC (single invocation) -> $RRC_TXT"
        run_wrapped .venv/bin/python scripts/swanlab_tee.py \
            --project "$SWAN_PROJECT" --name "$RRC_NAME" \
            --log-file "$RRC_TXT" --save-interval "$SAVE_INTERVAL" $SWAN_EXTRA \
            --config task=rrc --config checkpoint="$CKPT" \
            --config datasets="$DATASETS" --config limit="${LIMIT:-full}" \
            -- .venv/bin/python notebooks/eval_rrc.py \
                --checkpoint "${LABEL}=${CKPT}" \
                --datasets $DATASETS $LIMIT_ARGS \
                --out "${RRC_OUT_DIR}/${LABEL}_results.npz" \
                $RRC_ARGS $RRC_BUDGET_ARGS
        RRC_STATUS=$?
        echo "[submit_eval] RRC exit $RRC_STATUS"
    fi
fi

#------------------------
# Summary
#------------------------
echo "[submit_eval] pomo=$POMO_STATUS rrc=$RRC_STATUS"
if [ "$POMO_STATUS" -ne 0 ] || [ "$RRC_STATUS" -ne 0 ]; then
    echo "[submit_eval] at least one stage failed; see the txt files and the SLURM .err"
    exit 1
fi
exit 0

#------------------------
# Usage notes
#------------------------
# 1. Smoke first (minutes):
#        LIMIT=8 RRC_BUDGETS="1 2 5" sbatch scripts/submit_eval_lehd_sync.sh
# 2. Full run:
#        sbatch scripts/submit_eval_lehd_sync.sh
# 3. Watch it:
#        tail -f results/lehd_sync_eval_rrc.txt
#        sacct -j <JOBID> --format=JobID,State,ExitCode,Elapsed,MaxRSS
# 4. Re-print a saved result without inference:
#        .venv/bin/python notebooks/eval_pomo.py --report-from logs/eval_pomo/lehd_sync_results.npz
#        .venv/bin/python notebooks/eval_rrc.py --report-from logs/eval_rrc/lehd_sync_vrp100_test_lkh.npz
