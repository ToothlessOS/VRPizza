"""POMO RL trained on three data regimes, for the dataset-size scaling experiment.

This is :mod:`notebooks.POMO_og` with one variable changed: the population training instances are
drawn from. Everything else -- the REINFORCE shared baseline, 100 POMO starts, lr 1e-4, wd 1e-6,
bf16-mixed, 200 epochs, and the same 1,000-instance held-out validation tail / 10,000-trajectory
validation draw -- is held fixed.

Arms (``--train-data``):

``generated``
    100,000 freshly generated CVRP100 instances per epoch. The original POMO control.
``hgs-1m``
    Each epoch draws 100,000 instances without replacement from the file's 999,000 training
    instances. Instances may recur across epochs.
``hgs-100k``
    One fixed 100,000-instance subset of the 999,000, drawn with the run seed and reshuffled every
    epoch. Over 200 epochs every member is seen exactly 200 times.

An epoch is always exactly 100,000 instances. The draws are seeded and made in the main process by
:class:`~src.envs.DataSizeRLCVRPEnv`, so they do not depend on the DataLoader batch size or worker
count. See ``prompts/POMO_RL_scaling.md`` and ``src/envs/instance_dataset.py``.

Run it with the project's virtualenv::

    .venv/bin/python notebooks/POMO_og_scaling.py --train-data hgs-100k

Resume an interrupted run with ``--resume`` (continues from ``last.ckpt`` in the run's own
checkpoint directory); pass ``--ckpt-path`` to name a checkpoint explicitly. ``--smoke`` runs one
tiny epoch with no logging or checkpointing; ``--no-swanlab`` keeps a debug run's checkpoints but
keeps it out of the experiment's SwanLab project.

Everything is behind ``main()`` and a ``__name__`` guard because importing rl4co forces the
``spawn`` multiprocessing start method: each DataLoader worker re-imports this module, so
unguarded module-level setup would run once per worker.
"""

import argparse
import math

import rootutils

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from pathlib import Path

import torch

from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint, RichModelSummary
from swanlab.integration.pytorch_lightning import SwanLabLogger

from rl4co.utils.trainer import RL4COTrainer

from src.envs import DataSizeRLCVRPEnv, project_root
from src.models import POMORL
from src.utils.comparison import reanchor_epoch, resolve_resume

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
DATA_PATH = "data/CVRP/vrp100_hgs_train_100w-001.txt"

NUM_LOC = 100
CAPACITY = 50.0

# POMO's original REINFORCE settings, unchanged from POMO_og.py.
LR = 1e-4
WEIGHT_DECAY = 1e-6
BATCH_SIZE = 64
TRAIN_DATA_SIZE = 100_000
VAL_BATCH_SIZE = 256  # matches POMO_sl.py, so the epoch mean is weighted identically
VAL_DATA_SIZE = 10_000
MAX_EPOCHS = 200

# rl4co's `16-mixed` default underflows the log-softmax on long sequences and trips
# `get_log_likelihood`'s assertion; bf16 keeps the log-likelihood sum bounded.
PRECISION = "bf16-mixed"

#: A dedicated project, so these runs do not mix with the canonical `cvrp-train-pomo` ones.
SWANLAB_PROJECT = "cvrp-rl-scaling"

#: ``--train-data`` value -> (environment ``train_source``, run-name suffix).
ARMS = {
    "generated": ("generated", "gen"),
    "hgs-1m": ("resample", "hgs1m"),
    "hgs-100k": ("fixed", "hgs100k"),
}


def parse_args() -> argparse.Namespace:
    """Parse the arm, schedule and run-management flags."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-data",
        choices=sorted(ARMS),
        default="generated",
        help="training population: generated, the 999k HGS pool, or a fixed 100k subset",
    )
    parser.add_argument(
        "--batch-size", type=int, default=BATCH_SIZE, help="DataLoader batch size"
    )
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS, help="total epochs")
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="DataLoader workers (default: 0 for generated, 4 for the file arms)",
    )
    parser.add_argument("--seed", type=int, default=0, help="base seed for data and weights")
    parser.add_argument(
        "--precision", default=PRECISION, help="Lightning precision (default bf16-mixed)"
    )
    parser.add_argument("--resume", action="store_true", help="resume from last.ckpt")
    parser.add_argument("--ckpt-path", default=None, help="explicit checkpoint to resume from")
    parser.add_argument(
        "--run-suffix", default="", help="appended to the run name, e.g. for scratch runs"
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="one tiny epoch with no logging or checkpointing",
    )
    parser.add_argument(
        "--no-swanlab",
        action="store_true",
        help="disable SwanLab logging while keeping checkpoints (scratch runs)",
    )
    parser.add_argument(
        "--max-steps", type=int, default=None, help="optional global step cap for debug runs"
    )
    parser.add_argument(
        "--train-data-size",
        type=int,
        default=TRAIN_DATA_SIZE,
        help=f"instances per epoch (default {TRAIN_DATA_SIZE:,}; debug override only)",
    )
    parser.add_argument(
        "--val-data-size",
        type=int,
        default=VAL_DATA_SIZE,
        help=f"validation trajectories (default {VAL_DATA_SIZE:,})",
    )
    parser.add_argument(
        "--val-batch-size",
        type=int,
        default=VAL_BATCH_SIZE,
        help=f"validation batch (default {VAL_BATCH_SIZE}; lower it for local debug runs)",
    )
    return parser.parse_args()


def main() -> None:
    """Build the environment, model and trainer, then fit."""
    args = parse_args()
    train_source, arm_suffix = ARMS[args.train_data]

    batch_size = args.batch_size
    epochs = args.epochs
    train_data_size = args.train_data_size
    val_data_size = args.val_data_size
    val_batch_size = args.val_batch_size
    precision = args.precision
    num_augment = 8
    # The generated arm's TensorDictDataset pickles 100k per-item dicts; file-backed rows are
    # read lazily, where a few workers hide the ~19 s/epoch of parsing.
    num_workers = args.num_workers
    if num_workers is None:
        num_workers = 0 if train_source == "generated" else 4

    if args.smoke:
        batch_size = 4
        epochs = 1
        train_data_size = 64
        val_data_size = 4
        val_batch_size = 2
        num_augment = 1
        precision = "32-true"
        num_workers = 0

    val_instances = max(1, val_data_size // 10)
    steps = math.ceil(train_data_size / batch_size)

    run_name = (
        f"rl-vrp{NUM_LOC}-lr-{LR}-wd-{WEIGHT_DECAY}-B-{batch_size}-{arm_suffix}-s{args.seed}"
    )
    if train_data_size != TRAIN_DATA_SIZE:
        # Keep a debug draw out of the real run's checkpoint directory.
        run_name = f"{run_name}-data{train_data_size}"
    if args.run_suffix:
        run_name = f"{run_name}-{args.run_suffix}"

    checkpoint_dir = Path(project_root()) / "checkpoints" / run_name
    resume_path = resolve_resume(
        resume=args.resume, ckpt_path=args.ckpt_path, checkpoint_dir=checkpoint_dir
    )

    seed_everything(args.seed, workers=True)

    env = DataSizeRLCVRPEnv(
        data_path=DATA_PATH,
        val_data_path=None,
        num_loc=NUM_LOC,
        capacity=CAPACITY,
        val_instances=val_instances,
        seed=args.seed,
        train_source=train_source,
    )
    if resume_path is not None:
        # `setup()` builds the first dataset before Lightning restores `current_epoch`, and the
        # env's draw counter is not in the checkpoint. Re-anchoring it continues the seed
        # sequence instead of replaying it.
        reanchor_epoch(env, resume_path)

    model = POMORL(
        env,
        batch_size=batch_size,
        val_batch_size=val_batch_size,
        train_data_size=train_data_size,
        val_data_size=val_data_size,
        optimizer_kwargs={"lr": LR, "weight_decay": WEIGHT_DECAY},
        num_augment=num_augment,
        # Randomness lives in the per-epoch draw, not in the DataLoader's global RNG.
        shuffle_train_dataloader=False,
        dataloader_num_workers=num_workers,
    )

    print(f"arm:          {args.train_data} (train_source={train_source})")
    if train_source == "generated":
        print("train pool:   generator (unbounded)")
    else:
        pool = env.train_range[1] - env.train_range[0]
        print(
            f"train pool:   instances [{env.train_range[0]:,}, "
            f"{env.train_range[1]:,}) = {pool:,}"
        )
        draw = (
            "fixed 100k membership, reshuffled per epoch"
            if train_source == "fixed"
            else "fresh 100k subset per epoch"
        )
        print(f"draw:         {draw}")
    print(
        f"epoch:        {train_data_size:,} instances / batch {batch_size} "
        f"= {steps:,} steps"
    )
    print(
        f"validation:   {val_data_size:,} trajectories from {val_instances:,} "
        "held-out instances"
    )
    print(f"run:          {run_name}")
    print(f"checkpoints:  {checkpoint_dir}")
    print(
        f"swanlab:      {'disabled' if (args.smoke or args.no_swanlab) else SWANLAB_PROJECT}"
    )
    if resume_path is not None:
        print(f"resume from:  {resume_path}")

    callbacks = [RichModelSummary(max_depth=3)]
    if not args.smoke:
        callbacks.insert(
            0,
            ModelCheckpoint(
                dirpath=checkpoint_dir,
                filename="epoch_{epoch:03d}",
                auto_insert_metric_name=False,
                save_top_k=1,
                save_last=True,
                monitor="val/reward",
                mode="max",
            ),
        )

    logger = (
        False
        if (args.smoke or args.no_swanlab)
        else SwanLabLogger(project=SWANLAB_PROJECT, experiment_name=run_name)
    )

    trainer_kwargs = {}
    if args.max_steps is not None:
        trainer_kwargs["max_steps"] = args.max_steps
    if args.smoke:
        trainer_kwargs["num_sanity_val_steps"] = 0

    trainer = RL4COTrainer(
        max_epochs=epochs,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        logger=logger,
        callbacks=callbacks,
        precision=precision,
        **trainer_kwargs,
    )

    if resume_path is None:
        trainer.fit(model)
    else:
        Trainer.fit(trainer, model, ckpt_path=resume_path, weights_only=False)


if __name__ == "__main__":
    main()
