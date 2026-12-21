"""POMO trained LEHD-style with the reference's per-decoding-step optimizer schedule.

This is the ``sync`` arm for the POMO-backbone LEHD experiment. The data, network and
validation protocol are identical to ``notebooks/POMO_sl_lehd.py``; only the training loop
changes: instead of one optimizer step on the aggregated per-row loss, this arm takes one
``zero_grad -> backward -> optimizer.step`` per teacher action, like the reference
(``REF/VRPTrainer.py:162-207``).

Why a separate script rather than a flag:

* the reference recomputes the encoder at every train step because the weights change between
  steps, so the effective batch is a single 1024-row forward with no gradient accumulation;
* the reference runs fp32; the shared six-run recipe uses bf16-mixed for both arms.
  Precision remains a CLI choice so the stability experiment can isolate the schedule from
  the dtype.

Run it with the project's virtualenv::

    .venv/bin/python notebooks/experiments/POMO_sl_lehd_sync.py --smoke
    .venv/bin/python notebooks/experiments/POMO_sl_lehd_sync.py --precision 32-true --max-epochs 2
    .venv/bin/python notebooks/experiments/POMO_sl_lehd_sync.py                  # full 40 epochs
    .venv/bin/python notebooks/experiments/POMO_sl_lehd_sync.py --resume       # continue last.ckpt

The partial dataset keys its one-``w``-per-batch draw by ``index // effective_batch_size``.
This arm uses the whole effective batch as one forward, so the draw is one ``w`` per optimizer
step, which is the reference's batch size (1024).
"""

import argparse

import rootutils

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from pathlib import Path

import torch

from lightning.pytorch.callbacks import ModelCheckpoint, RichModelSummary
from swanlab.integration.pytorch_lightning import SwanLabLogger

from rl4co.utils.trainer import RL4COTrainer

from src.envs import LEHD2NCVRPEnv, LEHDCVRPEnv, project_root
from src.models import LEHDPOMOSLStepwise, LEHDPOMOSLStepwiseTwoN
from src.utils.comparison import reanchor_epoch, resolve_resume

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
DATA_PATH = "data/CVRP/vrp100_hgs_train_100w-001.txt"
VAL_DATA_PATH = None

NUM_LOC = 100
CAPACITY = 50.0

# The reference batch. No microbatch/accumulation: the per-step loop advances the environment
# after every optimizer step, so the whole batch is one forward.
EFFECTIVE_BATCH_SIZE = 1024

# One partial per training instance per epoch. The file has 1M lines and 1k are held out.
TRAIN_PARTIALS = 999_000
MAX_EPOCHS = 40

# Shared six-run ablation recipe (matches POMO_og_scaling.py): Adam 1e-4, weight decay
# 1e-6, constant LR (gamma 1.0), gradient clip 1.0, bf16-mixed.
LR = 1e-4
WEIGHT_DECAY = 1e-6
LR_GAMMA = 1.0

VAL_BATCH_SIZE = 256
VAL_DATA_SIZE = 10_000
NUM_AUGMENT = 8

DATALOADER_WORKERS = 8

# Shared six-run ablation recipe: the RL4COTrainer default clip, as in POMO_og_scaling.py.
GRADIENT_CLIP_VAL = 1.0

# Shared six-run ablation recipe: bf16-mixed for every arm, including this one. The CE is
# always computed in float32 from the logits, so the dtype only affects the network forward.
DEFAULT_PRECISION = "bf16-mixed"

# A dedicated SwanLab project: the sync arm has a different update schedule, so keeping it
# separate from `cvrp-train-pomo` makes its curves easy to find and compare.
# SwanLab projects for the six-run ablation: N+1 and 2N are kept in separate projects.
SWANLAB_PROJECT_N_PLUS_ONE = "cvrp-lehd-n-1"
SWANLAB_PROJECT_TWO_N = "cvrp-lehd-2n"


def _precision_tag(precision: str) -> str:
    """A filesystem-safe suffix for the precision."""
    return precision.replace("-", "").replace(".", "")


def parse_args() -> argparse.Namespace:
    """Parse the optional smoke, precision and budget overrides."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="tiny run (128 partials, one epoch, no SwanLab logging) for pipeline checks",
    )
    parser.add_argument(
        "--precision",
        default=DEFAULT_PRECISION,
        choices=("32-true", "bf16-mixed"),
        help="trainer precision; the reference used 32-true",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=None,
        help="override MAX_EPOCHS (total budget, not additional epochs)",
    )
    parser.add_argument(
        "--cache-encoder",
        action="store_true",
        help="reuse the first step's encoder output within a batch (faster, stale after the "
        "first update; not the reference behaviour)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue from <checkpoints>/<run_name>/last.ckpt; pass the same --precision and "
        "--max-epochs as the original run so the directory and LR schedule match",
    )
    parser.add_argument(
        "--ckpt-path",
        default=None,
        help="explicit checkpoint to resume from (mutually exclusive with --resume)",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="override DATALOADER_WORKERS",
    )
    parser.add_argument(
        "--action-space",
        choices=("n+1", "2n"),
        default="n+1",
        help="POMO's N+1 action space or LEHD's 2N (direct/via-depot) action space",
    )
    return parser.parse_args()


def main() -> None:
    """Build the environment, model and trainer, then fit."""
    args = parse_args()

    train_partials = TRAIN_PARTIALS
    max_epochs = MAX_EPOCHS if args.max_epochs is None else args.max_epochs
    val_data_size = VAL_DATA_SIZE
    val_batch_size = VAL_BATCH_SIZE
    dataloader_workers = (
        DATALOADER_WORKERS if args.num_workers is None else args.num_workers
    )
    num_augment = NUM_AUGMENT
    batch_size = EFFECTIVE_BATCH_SIZE
    action_space = args.action_space
    swanlab_project = (
        SWANLAB_PROJECT_TWO_N if action_space == "2n" else SWANLAB_PROJECT_N_PLUS_ONE
    )
    run_label = "lehd_sync_abl_2n" if action_space == "2n" else "lehd_sync_abl"
    run_name = (
        f"{run_label}-vrp100-lr-{LR}-wd-{WEIGHT_DECAY}-g{LR_GAMMA}"
        f"-B-{EFFECTIVE_BATCH_SIZE}-p-{_precision_tag(args.precision)}"
    )

    if args.smoke:
        # Keep the smoke cheap: the per-step loop pays an encoder forward per action.
        train_partials = 128
        max_epochs = 1
        val_data_size = 128
        val_batch_size = 32
        dataloader_workers = 0
        num_augment = 1
        batch_size = 64
        run_name = f"{run_name}-smoke"

    checkpoint_dir = Path(project_root()) / "checkpoints" / run_name
    resume_path = resolve_resume(
        resume=args.resume, ckpt_path=args.ckpt_path, checkpoint_dir=checkpoint_dir
    )

    env_cls = LEHD2NCVRPEnv if action_space == "2n" else LEHDCVRPEnv
    model_cls = LEHDPOMOSLStepwiseTwoN if action_space == "2n" else LEHDPOMOSLStepwise
    env = env_cls(
        data_path=DATA_PATH,
        val_data_path=VAL_DATA_PATH,
        num_loc=NUM_LOC,
        capacity=CAPACITY,
        val_instances=val_data_size // 10,
        effective_batch_size=batch_size,
    )
    if resume_path is not None:
        # The env's epoch counter is not in the checkpoint; anchor it so the first dataset
        # after the resume continues the seed sequence instead of replaying earlier draws.
        reanchor_epoch(env, resume_path)

    model = model_cls(
        env,
        cache_encoder=args.cache_encoder,
        # `batch_size` is the DataLoader batch and also the effective update batch: the
        # per-step loop does not accumulate microbatches.
        batch_size=batch_size,
        val_batch_size=val_batch_size,
        train_data_size=train_partials,
        val_data_size=val_data_size,
        optimizer_kwargs={"lr": LR, "weight_decay": WEIGHT_DECAY},
        lr_scheduler="MultiStepLR",
        lr_scheduler_kwargs={
            "milestones": list(range(1, max_epochs)),
            "gamma": LR_GAMMA,
        },
        lr_scheduler_interval="epoch",
        num_augment=num_augment,
        # Load-bearing: the dataset's one-w-per-effective-batch draw assumes sequential row
        # batching. Randomisation comes from the epoch draw, not from row shuffling.
        shuffle_train_dataloader=False,
        dataloader_num_workers=dataloader_workers,
    )

    chunks = -(-train_partials // batch_size)
    print(
        f"train: {action_space} action space, {train_partials:,} partials per epoch, "
        f"{max_epochs} epochs, {chunks:,} w draws; one optimizer step per teacher action"
    )
    print(
        f"       batch {batch_size} (no accumulation), lr {LR}, wd {WEIGHT_DECAY}, "
        f"gamma {LR_GAMMA}, precision {args.precision}, clip {GRADIENT_CLIP_VAL}, "
        f"cache_encoder={args.cache_encoder}, swanlab={swanlab_project}"
    )
    print(
        f"val:   {env.num_trajectories('val'):,} held-out trajectories, "
        f"num_augment={num_augment}"
    )
    print(
        f"resume: {resume_path}" if resume_path is not None else "resume: fresh run",
    )

    callbacks = [RichModelSummary(max_depth=3)]
    if not args.smoke:
        checkpoint_callback = ModelCheckpoint(
            dirpath=checkpoint_dir,
            filename="epoch_{epoch:03d}",
            auto_insert_metric_name=False,
            save_top_k=1,
            save_last=True,
            monitor="val/reward",
            mode="max",
        )
        callbacks.append(checkpoint_callback)
    # The smoke run deliberately writes no checkpoint: a `lehd_sync-...-smoke` directory
    # would be discovered as the `lehd_sync` label and could shadow the real run.

    logger = (
        False
        if args.smoke
        else SwanLabLogger(project=swanlab_project, experiment_name=run_name)
    )

    trainer = RL4COTrainer(
        max_epochs=max_epochs,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        logger=logger,
        callbacks=callbacks,
        precision=args.precision,
        # One forward per update: the per-step loop owns the step count.
        accumulate_grad_batches=1,
        # The per-step loop logs once per batch. Lightning's default (50) would delay the
        # first SwanLab point until 50 batches have finished, which can look like a hang.
        log_every_n_steps=1,
        gradient_clip_val=GRADIENT_CLIP_VAL,
        enable_checkpointing=not args.smoke,
    )
    trainer.fit(model, ckpt_path=resume_path)


if __name__ == "__main__":
    main()
