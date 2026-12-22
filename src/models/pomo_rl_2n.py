"""POMO RL with LEHD's 2N ``(customer, via_depot)`` action space.

This is plain POMO REINFORCE on generated CVRP instances (the training objective of
``notebooks/POMO_og.py``) with the 2N policy head. The shared baseline over POMO's ``N``
starts, the rl4co ``POMO.shared_step`` loop and ``POMOInferenceMixin`` validation are
inherited unchanged from :class:`~src.models.POMORL`.
"""

from __future__ import annotations

from src.models.components.pomo_2n import TwoNAttentionModelPolicy
from src.models.pomo_rl import POMORL

__all__ = ["POMORLTwoN"]


class POMORLTwoN(POMORL):
    """POMO REINFORCE with the 2N action space and shared-baseline training.

    Args:
        env: A :class:`~src.envs.RLCVRP2NEnv` (or another 2N CVRP environment).
        policy: Optional pre-built 2N policy.
        policy_kwargs: Extra arguments for :class:`TwoNAttentionModelPolicy` when
            ``policy`` is not given.
        **kwargs: Forwarded to :class:`~src.models.POMORL`.
    """

    two_n_actions = True

    def __init__(self, env, policy=None, policy_kwargs: dict | None = None, **kwargs) -> None:
        if policy is None:
            policy = TwoNAttentionModelPolicy(
                env_name=env.name, **(policy_kwargs or {})
            )
        super().__init__(env, policy=policy, **kwargs)
