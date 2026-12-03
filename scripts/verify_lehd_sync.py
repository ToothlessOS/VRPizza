#!/usr/bin/env python
"""Verify the per-action LEHD training schedule, without pytest.

Run from the project root::

    .venv/bin/python scripts/verify_lehd_sync.py

The checks pin what distinguishes :class:`~src.models.LEHDPOMOSLStepwise` from the aggregated
arm: the number of optimizer steps and which rows contribute at each step, that the weights
change between steps, that the per-step cross-entropy matches the aggregated objective when
every row has the same length, that the encoder is recomputed (or cached) as requested, and
that the scheduler advances once per epoch. A final group runs one tiny Lightning fit.
"""

from __future__ import annotations

import sys
import tempfile

from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.envs.cvrp_sl_lehd import LEHDEvalCVRPEnv  # noqa: E402
from src.envs import LEHDCVRPEnv  # noqa: E402
from src.envs.lehd_dataset import collate_partials  # noqa: E402
from src.models.pomo_sl_lehd import partial_teacher_forced_train_step  # noqa: E402
from src.models.pomo_sl_lehd_stepwise import (  # noqa: E402
    LEHDPOMOSLStepwise,
    per_step_teacher_forced_update,
)
from src.utils.comparison import reanchor_epoch, resolve_resume  # noqa: E402

DATA = Path("data/CVRP/testing dataset/vrp100_test_lkh.txt")

failures: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    """Record and report the outcome of a single assertion."""
    print(f"  {'PASS' if condition else 'FAIL'}  {name}{f'  ({detail})' if detail else ''}")
    if not condition:
        failures.append(name)


def make_item(w: int, actions: list[int], seed: int) -> dict:
    """Build one synthetic partial item for ``collate_partials``."""
    rng = np.random.default_rng(seed)
    return {
        "depot": rng.random(2).astype(np.float32),
        "locs": rng.random((w, 2)).astype(np.float32),
        "demand": np.ones(w, dtype=np.float32),
        "capacity": np.float32(50.0),
        # The start is customer 1 and is already served, so the residual load is its demand.
        "start_node": np.int64(1),
        "used_capacity0": np.float32(1.0),
        "cost": np.float32(0.0),
        "actions": np.asarray(actions, dtype=np.int64),
        "num_loc": np.int64(w),
    }


def build_batch(lengths: list[list[int]], w: int):
    """Collate synthetic actions; every row visits customers 2..w after the start."""
    return collate_partials([make_item(w, actions, seed=i) for i, actions in enumerate(lengths)])


def build_module(w: int, **kwargs) -> LEHDPOMOSLStepwise:
    """Build the stepwise module on a dataset-free environment."""
    env = LEHDEvalCVRPEnv(num_loc=w, capacity=50.0)
    return LEHDPOMOSLStepwise(
        env,
        batch_size=4,
        train_data_size=4,
        val_data_size=4,
        num_augment=1,
        **kwargs,
    )


def parameter_checksum(module: torch.nn.Module) -> float:
    """A scalar fingerprint of every parameter, to detect an optimizer step."""
    return float(
        sum(float(p.detach().double().sum()) for p in module.parameters())
    )


def verify_schedule() -> None:
    """Update count, active rows and encoder recomputation."""
    print("\n[1/5] per-action schedule and encoder recomputation")
    torch.manual_seed(0)

    # Equal-length batch: three direct customers, no depot tokens.
    equal = build_batch([[2, 3, 4]] * 3, w=4)
    module = build_module(4)
    optimizer = torch.optim.Adam(module.parameters(), lr=1e-4)
    result = per_step_teacher_forced_update(module, equal, optimizer, perform_steps=False)
    check("equal-length batch has w-1 updates", result.updates == 3, f"{result.updates}")
    check(
        "equal-length batch activates every row at every step",
        torch.equal(result.active_rows, torch.full((3,), 3)),
        str(result.active_rows.tolist()),
    )
    check(
        "the encoder is recomputed once per step",
        result.encoder_forwards == 3,
        f"{result.encoder_forwards}",
    )

    # Mixed-length batch: row 1 has a depot token, so it finishes one step later.
    mixed = build_batch([[2, 3, 4], [2, 0, 3, 4]], w=4)
    module = build_module(4)
    optimizer = torch.optim.Adam(module.parameters(), lr=1e-4)
    result = per_step_teacher_forced_update(module, mixed, optimizer, perform_steps=False)
    check("mixed-length batch runs to the longest action sequence", result.updates == 4, f"{result.updates}")
    check(
        "finished rows drop out of later steps",
        torch.equal(result.active_rows, torch.tensor([2, 2, 2, 1])),
        str(result.active_rows.tolist()),
    )

    cached = build_module(4, cache_encoder=True)
    cached_optimizer = torch.optim.Adam(cached.parameters(), lr=1e-4)
    cached_result = per_step_teacher_forced_update(
        cached, mixed, cached_optimizer, perform_steps=False
    )
    check(
        "cache_encoder=True forwards the encoder once",
        cached_result.encoder_forwards == 1,
        f"{cached_result.encoder_forwards}",
    )


def verify_loss_matches_aggregate() -> None:
    """With equal-length rows, the per-step mean equals the aggregated per-row mean."""
    print("\n[2/5] per-step CE equals the aggregated loss at one weight vector")
    torch.manual_seed(0)
    batch = build_batch([[2, 3, 4]] * 3, w=4)
    module = build_module(4)
    optimizer = torch.optim.Adam(module.parameters(), lr=1e-4)

    per_step = per_step_teacher_forced_update(module, batch, optimizer, perform_steps=False)
    aggregated = partial_teacher_forced_train_step(module, batch)["ce_loss"].detach()
    diff = float((per_step.losses.mean() - aggregated).abs())
    check(
        "mean per-step loss equals the aggregated per-row loss",
        diff < 1e-5,
        f"|diff|={diff:.2e}",
    )


def verify_weights_change_between_steps() -> None:
    """The optimizer really steps between decoding actions."""
    print("\n[3/5] the optimizer steps between actions")
    torch.manual_seed(0)
    batch = build_batch([[2, 3, 4], [2, 0, 3, 4]], w=4)
    module = build_module(4)

    snapshots: list[float] = []

    class RecordingAdam(torch.optim.Adam):
        def step(self, closure=None):
            out = super().step(closure)
            snapshots.append(parameter_checksum(module))
            return out

    optimizer = RecordingAdam(module.parameters(), lr=1e-4)
    result = per_step_teacher_forced_update(module, batch, optimizer, perform_steps=True)
    check("one optimizer step per action", len(snapshots) == result.updates, f"{len(snapshots)}")
    check(
        "weights change after the first step",
        len(snapshots) >= 2 and snapshots[0] != snapshots[1],
        f"{snapshots[:3]}",
    )
    check(
        "every step changes the parameters",
        all(a != b for a, b in zip(snapshots, snapshots[1:])),
    )


def verify_scheduler_plumbing() -> None:
    """The scheduler is retained and the resume helpers anchor the epoch."""
    print("\n[4/5] scheduler and resume plumbing")
    module = build_module(
        4,
        optimizer_kwargs={"lr": 1e-4, "weight_decay": 0.0},
        lr_scheduler="MultiStepLR",
        lr_scheduler_kwargs={"milestones": [1], "gamma": 0.9},
        lr_scheduler_interval="epoch",
    )
    configured = module.configure_optimizers()
    check("configure_optimizers returns only the optimizer(s)", not isinstance(configured, tuple))
    scheduler = module._manual_scheduler
    check("the scheduler is retained for manual replay", scheduler is not None)
    check(
        "the scheduler starts at epoch 0",
        scheduler is not None and scheduler.last_epoch == 0,
        str(None if scheduler is None else scheduler.last_epoch),
    )

    # Resume helpers: `resolve_resume` finds last.ckpt (or an explicit path) and
    # `reanchor_epoch` sets the environment's epoch counter one past the checkpoint.
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp) / "run"
        run_dir.mkdir()
        checkpoint = run_dir / "last.ckpt"
        torch.save({"epoch": 3}, checkpoint)
        resolved = resolve_resume(
            resume=True, ckpt_path=None, checkpoint_dir=run_dir
        )
        check("resolve_resume finds last.ckpt", Path(resolved) == checkpoint, str(resolved))
        explicit = resolve_resume(
            resume=False, ckpt_path=str(checkpoint), checkpoint_dir=run_dir
        )
        check("resolve_resume accepts an explicit checkpoint", Path(explicit) == checkpoint)
        try:
            resolve_resume(resume=True, ckpt_path=str(checkpoint), checkpoint_dir=run_dir)
        except ValueError:
            both_rejected = True
        else:
            both_rejected = False
        check("resolve_resume rejects --resume with --ckpt-path", both_rejected)

        env = LEHDEvalCVRPEnv(num_loc=4, capacity=50.0)
        env._epoch = 0
        reanchor_epoch(env, str(checkpoint))
        check(
            "reanchor_epoch continues after the checkpoint epoch",
            env._epoch == 4,
            f"{env._epoch}",
        )


def verify_smoke_fit() -> None:
    """A two-epoch Lightning fit with the manual-optimization module."""
    print("\n[5/5] two-epoch Lightning fit")
    from lightning.pytorch import Trainer

    torch.manual_seed(0)
    env = LEHDCVRPEnv(
        data_path=str(DATA),
        num_loc=100,
        capacity=50.0,
        val_instances=1,
        effective_batch_size=8,
    )
    module = LEHDPOMOSLStepwise(
        env,
        batch_size=8,
        train_data_size=8,
        val_data_size=8,
        num_augment=1,
        optimizer_kwargs={"lr": 1e-4, "weight_decay": 0.0},
        lr_scheduler="MultiStepLR",
        lr_scheduler_kwargs={"milestones": [1], "gamma": 0.9},
        lr_scheduler_interval="epoch",
        shuffle_train_dataloader=False,
        dataloader_num_workers=0,
    )
    trainer = Trainer(
        max_epochs=2,
        limit_train_batches=1,
        limit_val_batches=0,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        accelerator="cpu",
        devices=1,
        precision="32-true",
    )
    before = parameter_checksum(module)
    trainer.fit(module)
    check(
        "the fit changes the parameters",
        parameter_checksum(module) != before,
        f"{before:.6f} -> {parameter_checksum(module):.6f}",
    )
    check(
        "the epoch LR schedule replays to the second epoch",
        module._manual_scheduler is not None and module._manual_scheduler.last_epoch == 1,
        str(None if module._manual_scheduler is None else module._manual_scheduler.last_epoch),
    )
    lr = float(module.optimizers().param_groups[0]["lr"])
    check(
        "the second epoch uses the decayed LR",
        abs(lr - 1e-4 * 0.9) < 1e-12,
        f"{lr:.3e}",
    )


def main() -> int:
    """Run every group and return a shell-friendly exit code."""
    print("LEHD per-action training verification")
    verify_schedule()
    verify_loss_matches_aggregate()
    verify_weights_change_between_steps()
    verify_scheduler_plumbing()
    verify_smoke_fit()
    print()
    if failures:
        print(f"FAILED: {len(failures)} check(s): {failures}")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
