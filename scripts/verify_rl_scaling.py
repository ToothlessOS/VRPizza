#!/usr/bin/env python
"""Verify the RL data-size scaling setup without pytest.

Run from the project root::

    .venv/bin/python scripts/verify_rl_scaling.py

The experiment only means what it claims if (a) every epoch exposes exactly the requested number
of instances, (b) the fixed subset keeps its membership while changing its order, (c) the
resampled arm draws a different 100,000 each epoch from the 999,000-instance training range,
(d) training batches carry demand divided by capacity exactly once, and (e) the validation draw
stays on the held-out tail. This script checks all five, plus a real POMO/REINFORCE step on a
partial last batch and a spawned-worker DataLoader. It does not train.

The real ``POMORL.shared_step`` is exercised by the ``--smoke`` run of the notebook; here the
policy and the REINFORCE loss are driven directly because ``log_metrics`` refuses to run outside a
Trainer.
"""

from __future__ import annotations

import argparse
import sys

from pathlib import Path

import numpy as np
import torch

from tensordict.tensordict import TensorDict
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rl4co.data.dataset import TensorDictDataset  # noqa: E402
from rl4co.utils.ops import unbatchify  # noqa: E402

from src.envs import DataSizeRLCVRPEnv, sample_instance_indices  # noqa: E402
from src.envs.dataset import CVRPSolutionDataset  # noqa: E402
from src.envs.instance_dataset import CVRPInstanceDataset, collate_instances  # noqa: E402
from src.models import POMORL  # noqa: E402

DATA = "data/CVRP/vrp100_hgs_train_100w-001.txt"
TRAIN_RANGE = (0, 999_000)
VAL_RANGE = (999_000, 1_000_000)
NUM_LOC = 100
CAPACITY = 50.0
EPOCH_SIZE = 100_000

failures: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    """Record and report one assertion."""
    print(f"  {'PASS' if condition else 'FAIL'}  {name}{f'  ({detail})' if detail else ''}")
    if not condition:
        failures.append(name)


def make_env(train_source: str, seed: int = 0) -> DataSizeRLCVRPEnv:
    """Build a scaling environment over the HGS file."""
    return DataSizeRLCVRPEnv(
        data_path=DATA,
        val_data_path=None,
        num_loc=NUM_LOC,
        capacity=CAPACITY,
        val_instances=1_000,
        seed=seed,
        train_source=train_source,
    )


def check_draw_helper() -> None:
    """Check sample_instance_indices directly."""
    print("\n== draw helper ==")
    indices = sample_instance_indices(TRAIN_RANGE, EPOCH_SIZE, 0)
    check("draw length", indices.size == EPOCH_SIZE, str(indices.size))
    check("draw is unique", np.unique(indices).size == EPOCH_SIZE)
    check("draw stays in train range", indices.min() >= 0 and indices.max() < TRAIN_RANGE[1])
    check(
        "draw avoids the validation tail",
        int(indices.max()) < VAL_RANGE[0],
    )
    again = sample_instance_indices(TRAIN_RANGE, EPOCH_SIZE, 0)
    check("same seed reproduces the draw", np.array_equal(indices, again))
    other = sample_instance_indices(TRAIN_RANGE, EPOCH_SIZE, 1)
    check("another seed changes the draw", not np.array_equal(indices, other))
    check("draw order is not sorted", not np.all(np.diff(indices) > 0))

    try:
        sample_instance_indices((0, 10), 11, 0)
    except ValueError:
        refused = True
    else:
        refused = False
    check("oversized draw is refused", refused)


def check_file_arms() -> tuple[DataSizeRLCVRPEnv, CVRPInstanceDataset]:
    """Check the fixed and resampled draws, returning the fixed env and a dataset."""
    print("\n== fixed arm (hgs-100k) ==")
    fixed = make_env("fixed")
    check("train range", fixed.train_range == TRAIN_RANGE, str(fixed.train_range))
    check("val range", fixed.val_range == VAL_RANGE, str(fixed.val_range))

    first = fixed.dataset(EPOCH_SIZE, "train")
    second = fixed.dataset(EPOCH_SIZE, "train")
    check("fixed dataset type", isinstance(first, CVRPInstanceDataset))
    check("fixed epoch length", len(first) == EPOCH_SIZE, str(len(first)))
    check("fixed draw is unique", np.unique(first.instances).size == EPOCH_SIZE)
    check(
        "fixed membership is stable across epochs",
        np.array_equal(np.sort(first.instances), np.sort(second.instances)),
    )
    check(
        "fixed order changes across epochs",
        not np.array_equal(first.instances, second.instances),
    )

    print("\n== resampled arm (hgs-1m) ==")
    resampled = make_env("resample")
    first_r = resampled.dataset(EPOCH_SIZE, "train")
    second_r = resampled.dataset(EPOCH_SIZE, "train")
    check("resampled epoch length", len(first_r) == EPOCH_SIZE, str(len(first_r)))
    check("resampled draw is unique", np.unique(first_r.instances).size == EPOCH_SIZE)
    check(
        "resampled membership changes across epochs",
        not np.array_equal(np.sort(first_r.instances), np.sort(second_r.instances)),
    )
    check(
        "resampled draw stays in train range",
        first_r.instances.max() < TRAIN_RANGE[1],
    )

    return fixed, first


def check_generated_arm() -> None:
    """Check the generated control's type, size and per-epoch draw."""
    print("\n== generated arm ==")
    generated = make_env("generated")
    small = generated.dataset(1_000, "train")
    check("generated dataset type", isinstance(small, TensorDictDataset))
    check("generated epoch length", len(small) == 1_000, str(len(small)))
    check(
        "generated fields",
        set(small[0].keys()) == {"locs", "depot", "demand", "capacity"},
        str(sorted(small[0].keys())),
    )
    other = generated.dataset(1_000, "train")
    check(
        "generated draw changes across epochs",
        not torch.equal(small[0]["locs"], other[0]["locs"]),
    )
    full = generated.dataset(EPOCH_SIZE, "train")
    check("generated 100k epoch length", len(full) == EPOCH_SIZE, str(len(full)))
    del full


def check_collate_and_reset(env: DataSizeRLCVRPEnv, dataset: CVRPInstanceDataset) -> None:
    """Check demand normalisation and the reset mask on file-backed batches."""
    print("\n== collate / reset ==")
    item = dataset[0]
    collated = collate_instances([item])
    check("capacity is in file units", float(collated["capacity"][0]) == CAPACITY)
    expected = item["demand"] / item["capacity"]
    check(
        "collate normalises demand once",
        np.allclose(collated["demand"][0].numpy(), expected, rtol=0, atol=0),
    )

    raw = TensorDict(
        {
            "depot": torch.as_tensor(item["depot"])[None],
            "locs": torch.as_tensor(item["locs"])[None],
            "demand": torch.as_tensor(item["demand"])[None],
            "capacity": torch.as_tensor(item["capacity"])[None],
        },
        batch_size=[1],
    )
    via_mixin = env.make_input_td(raw)
    check(
        "collate matches make_input_td",
        torch.equal(collated["demand"], via_mixin["demand"]),
    )

    # reset mutates its input, so this needs a fresh batch.
    fresh = collate_instances([dataset[i] for i in range(4)])
    td = env.reset(fresh)
    check(
        "vehicle capacity is 1.0",
        torch.allclose(td["vehicle_capacity"], torch.ones_like(td["vehicle_capacity"])),
    )
    check("action mask has no empty row", bool(td["action_mask"].any(dim=-1).all()))


def check_train_step(env: DataSizeRLCVRPEnv) -> None:
    """Run one real REINFORCE step on the partial last batch of a small epoch."""
    print("\n== train step ==")
    size, batch_size = 40, 24
    dataset = env.dataset(size, "train")
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=0,
        collate_fn=dataset.collate_fn,
    )
    batches = list(loader)
    batch = batches[-1]
    check("partial last batch", batch.batch_size[0] == size - batch_size, str(batch.batch_size[0]))

    model = POMORL(
        env,
        batch_size=batch_size,
        train_data_size=size,
        val_data_size=4,
        val_batch_size=2,
        num_augment=1,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.train()
    batch = batch.to(device)

    td = env.reset(batch)
    num_starts = model.env.get_num_starts(td)
    check("POMO trains on N starts", num_starts == NUM_LOC, str(num_starts))

    out = model.policy(td, model.env, phase="train", num_starts=num_starts)
    reward = unbatchify(out["reward"], (0, num_starts))
    log_likelihood = unbatchify(out["log_likelihood"], (0, num_starts))
    baseline, bl_loss = model.baseline.eval(td, reward, model.env)
    loss = -((reward - baseline) * log_likelihood).mean() + bl_loss
    loss.backward()

    rows = int(batch.batch_size[0])
    check(
        "reward is [B, num_starts]",
        tuple(reward.shape) == (rows, num_starts),
        str(tuple(reward.shape)),
    )
    check("loss is finite", bool(torch.isfinite(loss)), f"{float(loss.detach()):.4f}")
    grads = [p.grad for p in model.policy.parameters() if p.grad is not None]
    check(
        "backward produced gradients",
        bool(grads) and all(torch.isfinite(g).all() for g in grads),
    )


def check_workers(env: DataSizeRLCVRPEnv) -> None:
    """Check that spawned DataLoader workers read the same instances in the same order."""
    print("\n== spawned workers ==")
    dataset = env.dataset(256, "train")

    def first_batch(workers: int) -> TensorDict:
        loader = DataLoader(
            dataset, batch_size=8, shuffle=False, num_workers=workers,
            collate_fn=dataset.collate_fn,
        )
        return next(iter(loader))

    direct = first_batch(0)
    spawned = first_batch(2)
    check("worker batch has the same demand", torch.equal(direct["demand"], spawned["demand"]))
    check("worker batch has the same locs", torch.equal(direct["locs"], spawned["locs"]))


def check_validation(env: DataSizeRLCVRPEnv) -> None:
    """Check the validation draw is the fixed held-out tail and seed-deterministic."""
    print("\n== validation ==")
    val = env.dataset(1_000, "val")
    check("validation dataset type", isinstance(val, CVRPSolutionDataset))
    check("validation instance range", val.instance_range == VAL_RANGE, str(val.instance_range))
    other = make_env("fixed").dataset(1_000, "val")
    first, second = val[0], other[0]
    check(
        "validation draw is seed-deterministic",
        np.array_equal(first["locs"], second["locs"]),
    )


def main() -> int:
    """Run all checks and return a process exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-train-step",
        action="store_true",
        help="skip the policy/REINFORCE step (it is skipped on CPU regardless)",
    )
    parser.add_argument("--skip-workers", action="store_true", help="skip the spawn-worker check")
    args = parser.parse_args()

    check_draw_helper()
    env, dataset = check_file_arms()
    check_generated_arm()
    check_collate_and_reset(env, dataset)
    check_validation(env)
    if args.skip_workers:
        print("\n== spawned workers ==\n  SKIP  (--skip-workers)")
    else:
        check_workers(env)
    if args.skip_train_step:
        print("\n== train step ==\n  SKIP  (--skip-train-step)")
    elif not torch.cuda.is_available():
        print("\n== train step ==\n  SKIP  (no CUDA; the notebook smoke covers it)")
    else:
        check_train_step(env)

    print()
    if failures:
        print(f"{len(failures)} check(s) failed: {', '.join(failures)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
