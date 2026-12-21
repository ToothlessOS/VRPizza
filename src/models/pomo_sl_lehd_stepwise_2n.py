"""Per-action LEHD-SL with the 2N action space.

This is :class:`~src.models.LEHDPOMOSLStepwiseTwoN` on the 2N environment and head. A
partial window has exactly ``w - 1`` actions (one per remaining customer, direct or via
depot), so the per-action loop takes ``w - 1`` optimizer steps per batch, all rows active
at every step -- the LEHD reference's update count and rhythm. With frozen weights the mean
of the per-step batch means equals the aggregated 2N per-row cross-entropy, because every
row has the same length; this arm therefore isolates the optimizer schedule from the
token-weighting difference that exists in the N+1 arms.
"""

from __future__ import annotations

from src.models.pomo_sl_lehd_2n import LEHDPOMOSLTwoN
from src.models.pomo_sl_lehd_stepwise import LEHDPOMOSLStepwise

__all__ = ["LEHDPOMOSLStepwiseTwoN"]


class LEHDPOMOSLStepwiseTwoN(LEHDPOMOSLStepwise, LEHDPOMOSLTwoN):
    """2N LEHD-SL with one optimizer step per remaining customer."""

    actions_key = "actions_2n"
    valid_key = "valid_2n"
