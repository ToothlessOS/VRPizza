#!/usr/bin/env python
"""Measure POMO/CVRP100 training memory and step time per batch size.

The scaling experiment freezes one batch size across all three arms, so it has to be chosen before
launching. This probe builds the real model and environment (generated data; the file arms differ
only in where instances come from, not in what a training step costs) and runs real
forward/backward steps, reporting peak allocated VRAM and seconds per step.

Run on the local 4060 for the small sizes and on the target L20 for the full sweep::

    .venv/bin/python scripts/benchmark_pomo_batch.py --batches 16 32 64 128
    .venv/bin/python scripts/benchmark_pomo_batch.py --batches 256 384

It writes nothing and trains nothing.
"""

from __future__ import annotations

import argparse
import sys
import time

from pathlib import Path

import torch

from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rl4co.utils.ops import unbatchify  # noqa: E402

from src.envs import RLCVRPEnv  # noqa: E402
from src.models import POMORL  # noqa: E402

DATA = "data/CVRP/vrp100_hgs_train_100w-001.txt"
NUM_LOC = 100
CAPACITY = 50.0


def run_step(
    model: POMORL,
    env: RLCVRPEnv,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    amp: bool,
) -> None:
    """Run one POMO/REINFORCE forward and backward on a freshly collated batch."""
    # `env.reset` mutates its input, so every step needs a newly collated batch.
    batch = next(iter(loader)).to(next(model.parameters()).device)
    optimizer.zero_grad(set_to_none=True)

    device_type = "cuda" if batch.device.type == "cuda" else "cpu"
    with torch.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=amp):
        td = env.reset(batch)
        num_starts = env.get_num_starts(td)
        out = model.policy(td, env, phase="train", num_starts=num_starts)
        reward = unbatchify(out["reward"], (0, num_starts))
        log_likelihood = unbatchify(out["log_likelihood"], (0, num_starts))
        baseline, bl_loss = model.baseline.eval(td, reward, env)
        loss = -((reward - baseline) * log_likelihood).mean() + bl_loss

    loss.backward()


def measure(
    batch_size: int, device: torch.device, amp: bool, steps: int
) -> tuple[float, float]:
    """Return ``(peak_GiB, seconds_per_step)`` for one batch size.

    Everything is local to this call, so the model and its activations are released when it
    returns and do not contaminate the next measurement.
    """
    env = RLCVRPEnv(
        data_path=DATA,
        val_data_path=None,
        num_loc=NUM_LOC,
        capacity=CAPACITY,
        val_instances=1_000,
        seed=0,
    )
    dataset = env.dataset(batch_size, "train")
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=dataset.collate_fn,
    )
    model = POMORL(
        env,
        batch_size=batch_size,
        train_data_size=batch_size,
        val_data_size=4,
        val_batch_size=2,
        num_augment=1,
    )
    model.to(device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    # Warm-up also surfaces an OOM before the timed loop.
    run_step(model, env, loader, optimizer, amp)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()
    for _ in range(steps):
        run_step(model, env, loader, optimizer, amp)
    if device.type == "cuda":
        torch.cuda.synchronize()
    seconds = (time.perf_counter() - start) / steps

    peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else float("nan")
    return peak, seconds


def main() -> int:
    """Sweep batch sizes and print memory/time for each."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--batches", type=int, nargs="+", default=[16, 32, 64, 128],
        help="batch sizes to probe",
    )
    parser.add_argument("--steps", type=int, default=3, help="measured steps per batch size")
    parser.add_argument(
        "--precision", choices=("bf16-mixed", "32-true"), default="bf16-mixed",
        help="autocast mode (bf16 only takes effect on CUDA)",
    )
    args = parser.parse_args()

    cuda = torch.cuda.is_available()
    device = torch.device("cuda" if cuda else "cpu")
    if cuda:
        props = torch.cuda.get_device_properties(0)
        print(f"device: {props.name}, {props.total_memory / 2**30:.1f} GiB")
    else:
        print("device: CPU (no memory numbers will be reported)")
    amp = cuda and args.precision == "bf16-mixed"
    print(f"precision: {'bf16-mixed' if amp else '32-true'}, steps/size: {args.steps}\n")
    print(f"{'batch':>6}  {'peak GiB':>9}  {'s/step':>7}  {'inst/s':>9}")

    for batch_size in args.batches:
        try:
            peak, seconds = measure(batch_size, device, amp, args.steps)
        except torch.cuda.OutOfMemoryError:
            print(f"{batch_size:>6}  does not fit (CUDA OOM)", flush=True)
            if cuda:
                torch.cuda.empty_cache()
            continue
        print(
            f"{batch_size:>6}  {peak:>9.2f}  {seconds:>7.3f}  {batch_size / seconds:>9.1f}",
            flush=True,
        )
        if cuda:
            torch.cuda.empty_cache()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
