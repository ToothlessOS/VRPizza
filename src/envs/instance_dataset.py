"""A lazy, instance-level dataset over the tagged CVRP files.

:class:`~src.envs.dataset.CVRPSolutionDataset` is trajectory-level: each instance contributes
``2R`` supervised rows, one per label-feasible start. Reinforcement learning needs the opposite
unit -- one row per *instance*, with no reference tour attached -- because every rollout over an
instance already produces its own multi-start baseline.

This module supplies that view plus :func:`sample_instance_indices`, the seeded draw both
file-backed scaling arms are built on. The draw is computed in the main process and stored on the
dataset, so it is independent of the DataLoader worker count and of batch size: the same indices
are read by every worker, in the same order.

The demand-normalisation contract is the one described in ``docs/RL_SL_data_pipeline.md``:
``POMO.shared_step`` passes a training batch straight to ``env.reset`` and never through
:meth:`~src.envs.cvrp.InstanceInputMixin.make_input_td`, so the collate function here divides
demand by the per-instance capacity itself (``vehicle_capacity`` is 1.0). Do not normalise again
downstream.
"""

from __future__ import annotations

import os

import numpy as np
import torch

from tensordict.tensordict import TensorDict
from torch.utils.data import Dataset

from src.envs.dataset import build_index
from src.envs.parser import resolve_data_path
from src.envs.tagged_reader import TaggedFileReader

__all__ = ["CVRPInstanceDataset", "collate_instances", "sample_instance_indices"]


def sample_instance_indices(
    instance_range: tuple[int, int],
    size: int | None,
    seed: int,
) -> np.ndarray:
    """Draw instance indices from a half-open range, without replacement.

    Args:
        instance_range: Half-open ``(start, stop)`` range of instance indices.
        size: Number of instances to draw. ``None`` exposes the whole range, shuffled.
        seed: Seed for the draw. Callers pass ``base_seed + epoch`` so successive epochs cover
            fresh data; a constant seed is what makes a subset fixed across epochs.

    Returns:
        An int64 array of drawn instance ids, in random order. ``choose`` from
        :func:`numpy.random.Generator.choice` is already a random arrangement, so this is not
        sorted.

    Raises:
        ValueError: If the range is empty, ``size`` is non-positive, or ``size`` exceeds the
            number of available instances. The last case is an error rather than a silent clamp:
            the experiment defines an epoch as exactly the requested number of instances.
    """
    start, stop = int(instance_range[0]), int(instance_range[1])
    available = stop - start
    if available <= 0:
        raise ValueError(f"instance_range {instance_range} selects no instances")

    count = available if size is None else int(size)
    if count <= 0:
        raise ValueError(f"size must be positive, got {size}")
    if count > available:
        raise ValueError(
            f"requested {count:,} instances but range {instance_range} holds only "
            f"{available:,}"
        )

    rng = np.random.default_rng(int(seed))
    drawn = rng.choice(available, size=count, replace=False).astype(np.int64)
    return drawn + start


def collate_instances(batch: list[dict[str, np.ndarray]]) -> TensorDict:
    """Collate raw instances into the field set rl4co's CVRP generator emits.

    Demand is divided by the instance's own capacity here, exactly once. The environment's
    ``vehicle_capacity`` is 1.0, and :class:`~src.envs.cvrp.InstanceInputMixin.make_input_td`
    performs the same division for validation/test batches; training batches never pass through
    that helper, so doing it here keeps the action mask in the same units as generated data.

    Args:
        batch: Items as returned by :meth:`CVRPInstanceDataset.__getitem__`.

    Returns:
        A :class:`~tensordict.TensorDict` with ``depot [B,2]``, ``locs [B,N,2]``,
        ``demand [B,N]`` already normalised, and ``capacity [B]`` in file units.
    """
    size = len(batch)
    capacity = torch.as_tensor(
        np.stack([item["capacity"] for item in batch]), dtype=torch.float32
    )
    demand = torch.as_tensor(
        np.stack([item["demand"] for item in batch]), dtype=torch.float32
    )
    return TensorDict(
        {
            "depot": torch.as_tensor(
                np.stack([item["depot"] for item in batch]), dtype=torch.float32
            ),
            "locs": torch.as_tensor(
                np.stack([item["locs"] for item in batch]), dtype=torch.float32
            ),
            "demand": demand / capacity[:, None],
            "capacity": capacity,
        },
        batch_size=[size],
    )


class CVRPInstanceDataset(TaggedFileReader, Dataset):
    """One row per instance, read lazily from a tagged CVRP file.

    Args:
        path: Path to a tagged CVRP ``.txt`` file.
        instances: The instance ids this dataset exposes, in the order they should be read.
            Usually the output of :func:`sample_instance_indices`.

    The ids are stored on the object and pickled to spawned DataLoader workers, which is what
    keeps a draw identical regardless of how many workers read it.
    """

    collate_fn = staticmethod(collate_instances)

    def __init__(self, path: str | os.PathLike, instances: np.ndarray) -> None:
        super().__init__()
        self.path = resolve_data_path(path)
        self.offsets, _, self.layout = build_index(self.path)
        self.num_instances = int(self.offsets.size - 1)

        ids = np.asarray(instances, dtype=np.int64).reshape(-1)
        if ids.size == 0:
            raise ValueError("CVRPInstanceDataset requires at least one instance")
        if ids.min() < 0 or ids.max() >= self.num_instances:
            raise ValueError(
                f"instance ids must lie in [0, {self.num_instances}), got "
                f"[{ids.min()}, {ids.max()}]"
            )
        self.instances = ids

    def __len__(self) -> int:
        """Number of instances exposed by this dataset."""
        return int(self.instances.size)

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        """Return the raw fields of the instance at ``index``.

        Args:
            index: Position in ``[0, len(self))``, not necessarily an instance id.

        Returns:
            A dict with ``depot`` ``[2]``, ``locs`` ``[N,2]``, raw ``demand`` ``[N]`` and
            ``capacity`` ``[]``. No tour, actions or cost: RL consumes only the instance.
        """
        record = self._read_record(int(self.instances[index]))
        return {
            "depot": record["depot"],
            "locs": record["locs"],
            "demand": record["demand"],
            "capacity": record["capacity"],
        }
