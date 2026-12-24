"""POMO trained LEHD-style on partial solutions sampled from the HGS reference tours.

The existing ``POMO_sl`` trains on whole reference trajectories; LEHD's supervised scheme
instead samples a contiguous window of ``w ~ Unif{4..N}`` customers ending at a route end,
discards the rest of the tour, and trains the model to reconstruct the window from its first
customer and the remaining capacity. See ``docs/LEHD_SL.md`` and
:mod:`src.lehd.subpath` for the geometry and the reference implementation.

This script keeps the POMO backbone and validation protocol, so ``val/reward`` is directly
comparable with the ``sl-`` and ``rl-`` runs. Two batching details matter:

* **The optimizer batch is 1024 partials, and the DataLoader microbatch is 1024** in the
  shared six-run recipe (no gradient accumulation; accumulation still works if the
  microbatch is lowered). The partial dataset keys its one-``w``-per-batch draw by
  ``index // effective_batch_size``, so the draw stays constant across microbatches, and
  ``collate_partials`` refuses a microbatch whose rows disagree on ``w``.
* **Row shuffling is off.** The dataset's rows are already a seeded permutation of instances;
  shuffling at row level would not change the loss value but would break the effective-batch
  grouping (and therefore the ``w`` draw).

Run it with the project's virtualenv::

    .venv/bin/python notebooks/POMO_sl_lehd.py
    .venv/bin/python notebooks/POMO_sl_lehd.py --action-space 2n
    .venv/bin/python notebooks/POMO_sl_lehd.py --smoke

Everything below is wrapped in ``main()`` behind a ``__name__`` guard because importing rl4co
sets the global multiprocessing start method to ``spawn``; under spawn each DataLoader worker
re-imports this module.
"""

import argparse

import rootutils

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from pathlib import Path

import torch

from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import ModelCheckpoint, RichModelSummary
from swanlab.integration.pytorch_lightning import SwanLabLogger

from rl4co.utils.trainer import RL4COTrainer

from src.envs import LEHD2NCVRPEnv, LEHDCVRPEnv, project_root
from src.models import LEHDPOMOSL, LEHDPOMOSLTwoN
from src.utils.comparison import reanchor_epoch, resolve_resume

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
DATA_PATH = "data/CVRP/vrp100_hgs_train_100w-001.txt"
VAL_DATA_PATH = None

NUM_LOC = 100
CAPACITY = 50.0

# Shared six-run ablation recipe: effective batch 1024, microbatch 1024 on the 48 GB L20
# (no gradient accumulation). The effective batch is what the partial dataset uses to key
# its one-w-per-batch draw.
EFFECTIVE_BATCH_SIZE = 1024
MICRO_BATCH_SIZE = 1024
ACCUMULATE_GRAD_BATCHES = EFFECTIVE_BATCH_SIZE // MICRO_BATCH_SIZE

# One partial per training instance per epoch. The file has 1M lines and 1k are held out.
TRAIN_PARTIALS = 999_000
MAX_EPOCHS = 40

# Shared six-run ablation recipe (matches POMO_og_scaling.py): Adam 1e-4, weight decay
# 1e-6, constant LR (gamma 1.0), gradient clip 1.0, bf16-mixed.
LR = 1e-4
WEIGHT_DECAY = 1e-6
LR_GAMMA = 1.0
DEFAULT_PRECISION = "bf16-mixed"

VAL_BATCH_SIZE = 256
VAL_DATA_SIZE = 10_000
NUM_AUGMENT = 8

# Every worker is a fresh interpreter under spawn and re-imports torch and rl4co before it
# reads a record (~790 MB measured in docs/RL_SL_data_pipeline.md). Eight workers is ~6.3 GB;
# request job memory accordingly.
DATALOADER_WORKERS = 8

# Shared six-run ablation recipe: the RL4COTrainer default clip, as in POMO_og_scaling.py.
GRADIENT_CLIP_VAL = 1.0

# The run labels are distinct from the earlier `lehd-` run so checkpoint discovery and the
# evaluation drivers cannot confuse the ablation recipe with the original one.
RUN_LABEL_N_PLUS_ONE = "lehd_abl"
RUN_LABEL_TWO_N = "lehd_abl_2n"

# SwanLab projects for the six-run ablation: N+1 and 2N are kept in separate projects.
SWANLAB_PROJECT_N_PLUS_ONE = "cvrp-lehd-n-1"
SWANLAB_PROJECT_TWO_N = "cvrp-lehd-2n"


def _precision_tag(precision: str) -> str:
    return precision.replace("-", "").replace(".", "")


def run_name_for(action_space: str, precision: str) -> str:
    label = RUN_LABEL_TWO_N if action_space == "2n" else RUN_LABEL_N_PLUS_ONE
    return (
        f"{label}-vrp{NUM_LOC}-lr-{LR}-wd-{WEIGHT_DECAY}-g{LR_GAMMA}"
        f"-B-{EFFECTIVE_BATCH_SIZE}-p-{_precision_tag(precision)}-w-4-{NUM_LOC}"
    )


def parse_args() -> argparse.Namespace:
    """Parse the optional smoke-test overrides."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="tiny run (few thousand partials, one epoch, no SwanLab logging) for pipeline checks",
    )
    parser.add_argument(
        "--action-space",
        choices=("n+1", "2n"),
        default="n+1",
        help="POMO's N+1 action space or LEHD's 2N (direct/via-depot) action space",
    )
    parser.add_argument(
        "--precision",
        default=DEFAULT_PRECISION,
        choices=("bf16-mixed", "32-true"),
        help="trainer precision (default bf16-mixed, shared by all six ablation runs)",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=None,
        help="override MAX_EPOCHS (total budget, not additional epochs)",
    )
    parser.add_argument(
        "--run-suffix",
        default="",
        help="appended to the run name (and checkpoint directory), e.g. 200-epochs",
    )
    parser.add_argument(
        "--swanlab-project",
        default=None,
        help="override the action-space default SwanLab project",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume from <checkpoints>/<run_name>/last.ckpt; pass the same CLI options as "
        "the original run so run_name (and the checkpoint directory) match",
    )
    parser.add_argument(
        "--ckpt-path",
        default=None,
        help="explicit checkpoint to resume from; overrides --resume",
    )
    return parser.parse_args()


def main() -> None:
    """Build the environment, model and trainer, then fit."""
    args = parse_args()

    train_partials = TRAIN_PARTIALS
    max_epochs = MAX_EPOCHS if args.max_epochs is None else args.max_epochs
    val_data_size = VAL_DATA_SIZE
    val_batch_size = VAL_BATCH_SIZE
    dataloader_workers = DATALOADER_WORKERS
    num_augment = NUM_AUGMENT
    action_space = args.action_space
    precision = args.precision
    swanlab_project = args.swanlab_project or (
        SWANLAB_PROJECT_TWO_N if action_space == "2n" else SWANLAB_PROJECT_N_PLUS_ONE
    )
    run_name = run_name_for(action_space, precision)
    if args.run_suffix:
        run_name = f"{run_name}-{args.run_suffix}"
    micro_batch_size = MICRO_BATCH_SIZE
    effective_batch_size = micro_batch_size * ACCUMULATE_GRAD_BATCHES
    accumulate_grad_batches = ACCUMULATE_GRAD_BATCHES

    if args.smoke:
        train_partials = 4_096
        max_epochs = 1
        val_data_size = 512
        val_batch_size = 64
        dataloader_workers = 0
        num_augment = 1
        micro_batch_size = 64
        effective_batch_size = 64
        accumulate_grad_batches = 1
        run_name = f"{run_name}-smoke"

    if effective_batch_size % micro_batch_size != 0:
        raise ValueError(
            f"effective batch {effective_batch_size} is not a multiple of the microbatch "
            f"{micro_batch_size}; a microbatch would straddle two w draws"
        )

    checkpoint_dir = Path(project_root()) / "checkpoints" / run_name
    resume_path = resolve_resume(
        resume=args.resume, ckpt_path=args.ckpt_path, checkpoint_dir=checkpoint_dir
    )

    env_cls = LEHD2NCVRPEnv if action_space == "2n" else LEHDCVRPEnv
    model_cls = LEHDPOMOSLTwoN if action_space == "2n" else LEHDPOMOSL
    env = env_cls(
        data_path=DATA_PATH,
        val_data_path=VAL_DATA_PATH,
        num_loc=NUM_LOC,
        capacity=CAPACITY,
        val_instances=val_data_size // 10,
        effective_batch_size=effective_batch_size,
    )
    if resume_path is not None:
        if args.smoke:
            raise ValueError("--smoke runs write no checkpoints; pass --ckpt-path explicitly")
        reanchor_epoch(env, resume_path)

    model = model_cls(
        env,
        # `batch_size` counts partial examples in a microbatch; `train_data_size` counts
        # partials per epoch and is passed to the environment's dataset.
        batch_size=micro_batch_size,
        val_batch_size=val_batch_size,
        train_data_size=train_partials,
        val_data_size=val_data_size,
        optimizer_kwargs={"lr": LR, "weight_decay": WEIGHT_DECAY},
        lr_scheduler="MultiStepLR",
        lr_scheduler_kwargs={"milestones": list(range(1, max_epochs)), "gamma": LR_GAMMA},
        lr_scheduler_interval="epoch",
        num_augment=num_augment,
        # Load-bearing: the dataset's one-w-per-effective-batch draw assumes sequential row
        # batching. Randomisation comes from the epoch draw, not from row shuffling.
        shuffle_train_dataloader=False,
        dataloader_num_workers=dataloader_workers,
    )

    chunks = -(-train_partials // effective_batch_size)
    print(
        f"train: {action_space} action space, {train_partials:,} partials per epoch, "
        f"{max_epochs} epochs, {chunks:,} w draws"
    )
    print(
        f"       microbatch {micro_batch_size} x {accumulate_grad_batches} accumulation "
        f"= effective batch {effective_batch_size}; lr {LR}, wd {WEIGHT_DECAY}, "
        f"gamma {LR_GAMMA}, precision {precision}, clip {GRADIENT_CLIP_VAL}, "
        f"swanlab={swanlab_project}"
    )
    print(
        f"val:   {env.num_trajectories('val'):,} held-out trajectories, "
        f"num_augment={num_augment}"
    )
    print(f"resume: {resume_path}" if resume_path is not None else "resume: fresh run")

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
    # The smoke run deliberately writes no checkpoint: a `lehd-...-smoke` directory would be
    # discovered as the `lehd` label and could shadow the real run's `last.ckpt`.

    logger = (
        False if args.smoke else SwanLabLogger(project=swanlab_project, experiment_name=run_name)
    )

    trainer = RL4COTrainer(
        max_epochs=max_epochs,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        logger=logger,
        callbacks=callbacks,
        precision=precision,
        accumulate_grad_batches=accumulate_grad_batches,
        gradient_clip_val=GRADIENT_CLIP_VAL,
        # The smoke run writes nothing: no explicit checkpoint callback, and Lightning's
        # default callback would otherwise drop a `epoch=...ckpt` beside the run directories.
        enable_checkpointing=not args.smoke,
    )
    if resume_path is None:
        trainer.fit(model)
    else:
        # `RL4COTrainer.fit` predates Lightning's `weights_only` argument and does not forward
        # it; our checkpoints embed the training env, so call the base implementation.
        Trainer.fit(trainer, model, ckpt_path=resume_path, weights_only=False)


if __name__ == "__main__":
    main()
