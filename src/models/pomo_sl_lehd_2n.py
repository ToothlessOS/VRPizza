"""LEHD-style supervised POMO with LEHD's 2N ``(customer, via_depot)`` action space.

The objective is unchanged from :class:`~src.models.LEHDPOMOSL` -- per-row masked
cross-entropy against the window's remaining customers -- but the action space has one
decision per customer (with a direct/via-depot channel) instead of the N+1
``depot, customer`` token pairs. Every row has exactly ``w - 1`` actions, so the per-row
mean and the global token mean coincide, unlike the N+1 arm where route boundaries add
extra depot tokens to some rows.
"""

from __future__ import annotations

from src.models.components.pomo_2n import TwoNAttentionModelPolicy
from src.models.pomo_sl import _capture_logprobs
from src.models.pomo_sl_lehd import LEHDPOMOSL

__all__ = [
    "LEHDPOMOSLTwoN",
    "partial_teacher_forced_two_n_train_step",
]


def partial_teacher_forced_two_n_train_step(module, batch) -> dict:
    """Run one 2N teacher-forced CE step on a partial batch."""
    actions = batch["actions_2n"]
    valid = batch["valid_2n"]
    td = module.env.reset_partial(batch)

    captured: dict = {}
    with _capture_logprobs(captured):
        out = module.policy(
            td,
            module.env,
            phase="train",
            actions=actions,
            store_all_logp=True,
            return_sum_log_likelihood=False,
        )
    return LEHDPOMOSL.calculate_loss(
        module, td, batch, out, valid=valid, logprobs=captured.get("logprobs")
    )


class LEHDPOMOSLTwoN(LEHDPOMOSL):
    """LEHD-SL on the POMO backbone with the 2N action space.

    Args:
        env: A :class:`~src.envs.LEHD2NCVRPEnv`, which supplies ``reset_partial`` and
            training batches carrying ``actions_2n`` / ``valid_2n``.
        policy: Optional pre-built 2N policy.
        policy_kwargs: Extra arguments for :class:`TwoNAttentionModelPolicy` when
            ``policy`` is not given.
        **kwargs: Forwarded to :class:`~src.models.LEHDPOMOSL`.
    """

    two_n_actions = True
    actions_key = "actions_2n"
    valid_key = "valid_2n"

    def __init__(self, env, policy=None, policy_kwargs: dict | None = None, **kwargs) -> None:
        if policy is None:
            policy = TwoNAttentionModelPolicy(
                env_name=env.name, **(policy_kwargs or {})
            )
        super().__init__(env, policy=policy, **kwargs)

    def shared_step(self, batch, _batch_idx, phase: str, dataloader_idx=None) -> dict:
        """Run one 2N partial-reconstruction step, or POMO inference when evaluating."""
        if phase == "train":
            out = partial_teacher_forced_two_n_train_step(self, batch)
        else:
            out = self._inference_step(batch, phase)

        metrics = self.log_metrics(out, phase, dataloader_idx=dataloader_idx)
        return {"loss": out.get("loss", None), **metrics}
