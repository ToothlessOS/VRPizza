"""POMO trained by plain REINFORCE on generated CVRP100 instances with the 2N action space.

This is :mod:`notebooks.POMO_og` with the action space changed from POMO's ``N + 1``
``depot / customer`` tokens to LEHD's ``2N`` ``(customer, via_depot)`` decisions: each step
names a customer and whether the vehicle returns to the depot first. The training data
(freshly generated CVRP100 instances each epoch), validation split, shared-baseline
REINFORCE objective and POMO inference metrics are otherwise the same as ``POMO_og``.

Run it with the project's virtualenv::

    .venv/bin/python notebooks/experiments/POMO_og_2n.py
    .venv/bin/python notebooks/experiments/POMO_og_2n.py --smoke
    .venv/bin/python notebooks/experiments/POMO_og_2n.py --resume

Everything is behind ``main()`` because importing rl4co sets the multiprocessing start method
to ``spawn``; each DataLoader worker re-imports this module.
"""

from __future__ import annotations

import argparse

import rootutils

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from pathlib import Path

import torch

from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint, RichModelSummary
from swanlab.integration.pytorch_lightning import SwanLabLogger

from rl4co.utils.trainer import RL4COTrainer

from src.envs import RLCVRP2NEnv, project_root
from src.models import POMORLTwoN
from src.utils.comparison import resolve_resume

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
# Same validation split as POMO_og / POMO_sl: the held-out tail of the HGS file.
DATA_PATH = "data/CVRP/vrp100_hgs_train_100w-001.txt"
VAL_DATA_PATH = None

NUM_LOC = 100
CAPACITY = 50.0

# POMO's original REINFORCE settings, unchanged from POMO_og.py.
LR = 1e-4
WEIGHT_DECAY = 1e-6
BATCH_SIZE = 64
TRAIN_DATA_SIZE = 100_000
VAL_BATCH_SIZE = 256
VAL_DATA_SIZE = 10_000
MAX_EPOCHS = 200
PRECISION = "bf16-mixed"
NUM_AUGMENT = 8

# Distinct checkpoint label from POMO_og's `rl-` runs so eval_pomo can tell the 2N model
# apart. The label is the text before the first "-".
RUN_LABEL = "rl_2n"
SWANLAB_PROJECT = "cvrp-pomo-2n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="tiny run (64 generated instances, one epoch, no SwanLab logging or checkpoints)",
    )
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS, help="total epochs")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help="generated instances per batch",
    )
    parser.add_argument(
        "--precision",
        default=PRECISION,
        choices=("bf16-mixed", "32-true"),
        help="trainer precision (default bf16-mixed)",
    )
    parser.add_argument("--resume", action="store_true", help="resume from last.ckpt")
    parser.add_argument(
        "--ckpt-path", default=None, help="explicit checkpoint to resume from"
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="base seed for data and weights"
    )
    parser.add_argument(
        "--swanlab-project",
        default=SWANLAB_PROJECT,
        help=f"SwanLab project (default {SWANLAB_PROJECT}; e.g. cvrp-lehd-2n)",
    )
    parser.add_argument(
        "--num-workers", type=int, default=0, help="DataLoader workers (generated data)"
    )
    return parser.parse_args()


def main() -> None:
    """Build the environment, model and trainer, then fit."""
    args = parse_args()

    epochs = args.epochs
    batch_size = args.batch_size
    train_data_size = TRAIN_DATA_SIZE
    val_batch_size = VAL_BATCH_SIZE
    val_data_size = VAL_DATA_SIZE
    num_augment = NUM_AUGMENT
    precision = args.precision
    num_workers = args.num_workers

    if args.smoke:
        epochs = 1
        batch_size = 4
        train_data_size = 64
        val_batch_size = 2
        val_data_size = 4
        num_augment = 1
        num_workers = 0
        precision = "32-true" if not torch.cuda.is_available() else args.precision

    run_name = (
        f"{RUN_LABEL}-vrp{NUM_LOC}-lr-{LR}-wd-{WEIGHT_DECAY}"
        f"-B-{batch_size}-s{args.seed}"
    )
    if args.smoke:
        run_name = f"{run_name}-smoke"

    checkpoint_dir = Path(project_root()) / "checkpoints" / run_name
    resume_path = resolve_resume(
        resume=args.resume, ckpt_path=args.ckpt_path, checkpoint_dir=checkpoint_dir
    )

    seed_everything(args.seed, workers=True)

    env = RLCVRP2NEnv(
        data_path=DATA_PATH,
        val_data_path=VAL_DATA_PATH,
        num_loc=NUM_LOC,
        capacity=CAPACITY,
        val_instances=max(1, val_data_size // 10),
        seed=args.seed,
    )

    model = POMORLTwoN(
        env,
        batch_size=batch_size,
        val_batch_size=val_batch_size,
        train_data_size=train_data_size,
        val_data_size=val_data_size,
        optimizer_kwargs={"lr": LR, "weight_decay": WEIGHT_DECAY},
        num_augment=num_augment,
        shuffle_train_dataloader=False,
        dataloader_num_workers=num_workers,
    )

    print(
        f"train: 2n action space, {train_data_size:,} generated instances per epoch, "
        f"{epochs} epochs, batch {batch_size}"
    )
    print(
        f"       lr {LR}, wd {WEIGHT_DECAY}, precision {precision}, "
        f"grad clip default 1.0"
    )
    print(
        f"val:   {env.num_trajectories('val'):,} held-out trajectories (POMO SL subset)"
    )
    print(f"run:   {run_name}")
    print(f"resume: {resume_path}" if resume_path is not None else "resume: fresh run")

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
        if args.smoke
        else SwanLabLogger(project=args.swanlab_project, experiment_name=run_name)
    )

    trainer = RL4COTrainer(
        max_epochs=epochs,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        logger=logger,
        callbacks=callbacks,
        precision=precision,
        accumulate_grad_batches=1,
        log_every_n_steps=1,
        enable_checkpointing=not args.smoke,
    )
    if resume_path is None:
        trainer.fit(model)
    else:
        Trainer.fit(trainer, model, ckpt_path=resume_path, weights_only=False)


if __name__ == "__main__":
    main()
