"""REINFORCE CVRP whose training population is chosen for the dataset-size experiment.

The canonical RL arm (:class:`~src.envs.RLCVRPEnv`) draws 100,000 instances fresh from rl4co's
generator every epoch. This environment keeps the epoch unit at 100,000 instances but lets the run
choose the *population* those instances come from:

``generated``
    A fresh 100,000-instance generator draw each epoch -- POMO's original regime.
``resample``
    A fresh 100,000-instance draw without replacement from the file's 999,000 training instances
    each epoch. Instances may recur across epochs, just as generated ones can.
``fixed``
    One 100,000-instance subset of the 999,000, drawn once and reused every epoch. The membership
    never changes; only the order does, so the model sees the same dataset 200 times.

Validation and testing deliberately fall through to the parent's file-backed dataset, so the
held-out 1,000-instance tail and the 10,000-trajectory validation draw stay identical to
:mod:`notebooks.POMO_og` and the supervised runs.

Draws are seeded by ``seed + epoch`` and happen when the dataset is constructed, in the main
process. The environment's ``_epoch`` counter is incremented before the draw, so epoch ``e`` uses
``seed + e + 1``; :func:`~src.utils.comparison.reanchor_epoch` restores the counter on resume.
Nothing is drawn in DataLoader workers, which is what makes a subset independent of worker count.

The generated arm uses a dedicated per-epoch generator (``fork_rng`` + ``manual_seed``) rather than
consuming the global torch RNG stream as :class:`~src.envs.RLCVRPEnv` happens to. The distribution
and the number of instances are unchanged; separating the streams makes the control reproducible
and exact on resume, and keeps it independent of how many decode steps ran before the epoch.

The file-backed arms emit :class:`~src.envs.instance_dataset.CVRPInstanceDataset` batches, whose
collate divides demand by the per-instance capacity. ``POMO.shared_step`` passes training batches
straight to ``env.reset`` and never through ``make_input_td``, so that normalisation has to happen
exactly once on the dataset side; see ``docs/RL_SL_data_pipeline.md``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
import torch

from rl4co.data.dataset import TensorDictDataset

from src.envs.cvrp import CVRPEnv, _resolve_size
from src.envs.instance_dataset import CVRPInstanceDataset, sample_instance_indices

__all__ = ["DataSizeRLCVRPEnv"]

TrainSource = Literal["generated", "resample", "fixed"]


class DataSizeRLCVRPEnv(CVRPEnv):
    """A CVRP environment whose training population is chosen by ``train_source``.

    Args:
        data_path: Path to the reference-solution file. Its tail is held out for validation and
            its first ``instances - held_out`` are the pool the file-backed arms draw from.
        val_data_path: Optional separate file for validation and testing, forwarded to
            :class:`~src.envs.CVRPEnv`.
        num_loc: Number of customers. Inferred from the file when omitted.
        capacity: Vehicle capacity in the file's own demand units. Inferred from the file when
            omitted.
        val_instances: Number of held-out instances carved from the tail of ``data_path``. Must
            match the supervised and canonical RL runs for the validation draw to be the same
            subset.
        seed: Base seed for the draws. The validation subset uses it directly; training draws use
            ``seed + epoch`` (and, for ``fixed``, ``seed`` for the membership) so the run is
            reproducible.
        check_solution: Forwarded to :class:`~src.envs.CVRPEnv`.
        train_source: One of ``"generated"``, ``"resample"`` or ``"fixed"``, described in the
            module docstring.
        **kwargs: Forwarded to :class:`~src.envs.CVRPEnv`.
    """

    def __init__(
        self,
        data_path: str,
        val_data_path: str | None = None,
        num_loc: int | None = None,
        capacity: float | None = None,
        val_instances: int = 10_000,
        seed: int = 0,
        check_solution: bool = False,
        train_source: TrainSource = "generated",
        **kwargs,
    ) -> None:
        if train_source not in ("generated", "resample", "fixed"):
            raise ValueError(
                f"train_source must be 'generated', 'resample' or 'fixed', got {train_source!r}"
            )
        # Set before `super().__init__`, which sets the epoch counter these draws advance.
        self.train_source: TrainSource = train_source
        self._subset: np.ndarray | None = None
        super().__init__(
            data_path=data_path,
            val_data_path=val_data_path,
            num_loc=num_loc,
            capacity=capacity,
            val_instances=val_instances,
            seed=seed,
            check_solution=check_solution,
            **kwargs,
        )

    # -- data ---------------------------------------------------------------------

    def dataset(
        self, batch_size: int | Sequence = (), phase: str = "train", filename: str | None = None
    ) -> CVRPInstanceDataset | TensorDictDataset:
        """Build the epoch's training population, or defer val/test to the file-backed parent.

        Args:
            batch_size: Number of instances to expose (train) or trajectories (val/test). rl4co
                passes the phase's data size here; training requires an explicit one.
            phase: One of ``"train"``, ``"val"`` or ``"test"``.
            filename: Optional path overriding the configured file. A caller who names a file
                keeps the parent's behaviour for every phase, training included.

        Returns:
            A generated :class:`~rl4co.data.dataset.TensorDictDataset` or a file-backed
            :class:`~src.envs.instance_dataset.CVRPInstanceDataset` for training, and the parent's
            trajectory dataset otherwise.
        """
        if phase == "train" and filename is None:
            self._epoch += 1
            size = _resolve_size(batch_size)
            if size is None:
                raise ValueError(
                    "training requires an explicit train_data_size; got an empty batch size"
                )
            epoch_seed = self.seed + self._epoch

            if self.train_source == "generated":
                return self._generated_dataset(size, epoch_seed)

            if self.train_source == "resample":
                indices = sample_instance_indices(self.train_range, size, epoch_seed)
            else:
                # Membership is drawn once with the base seed; only the order changes each
                # epoch, which is what reshuffles batch composition without changing the data.
                if self._subset is None or self._subset.size != size:
                    self._subset = sample_instance_indices(self.train_range, size, self.seed)
                order = np.random.default_rng(epoch_seed).permutation(size)
                indices = self._subset[order]

            return CVRPInstanceDataset(self.data_path, indices)

        return super().dataset(batch_size, phase=phase, filename=filename)

    def _generated_dataset(self, size: int, epoch_seed: int) -> TensorDictDataset:
        """Generate one epoch of instances from a dedicated, epoch-keyed RNG.

        ``fork_rng`` saves and restores the global CPU RNG, so the generator draw does not
        perturb the stream used for rollout sampling (and vice versa).
        """
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(epoch_seed)
            td = self.generator(size)
        return TensorDictDataset(td)
