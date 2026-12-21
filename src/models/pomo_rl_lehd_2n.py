"""POMO REINFORCE on LEHD partial solutions with the 2N action space.

The loss, baselines and sampling procedure are inherited from
:class:`~src.models.LEHDPOMORL`. Only three things change:

* the policy's action head is :class:`~src.models.components.pomo_2n.TwoNAttentionModelPolicy`;
* the environment is :class:`~src.envs.LEHDRL2NCVRPEnv`, whose reward scores a 2N
  reconstruction with the pre-served start prepended;
* the teacher baseline cost is computed from the 2N teacher actions with
  :func:`~src.envs.cvrp_2n.reduced_window_cost_2n` (same reduced window cost as the N+1
  helper, kept in one convention).
"""

from __future__ import annotations

from rl4co.utils.ops import unbatchify

from src.envs.cvrp_2n import reduced_window_cost_2n
from src.models.components.pomo_2n import TwoNAttentionModelPolicy
from src.models.pomo_rl_lehd import LEHDPOMORL

__all__ = ["LEHDPOMORLTwoN"]


class LEHDPOMORLTwoN(LEHDPOMORL):
    """REINFORCE on LEHD partials with the 2N action space."""

    two_n_actions = True

    def __init__(self, env, policy=None, policy_kwargs: dict | None = None, **kwargs) -> None:
        if policy is None:
            policy = TwoNAttentionModelPolicy(
                env_name=env.name, **(policy_kwargs or {})
            )
        super().__init__(env, policy=policy, **kwargs)

    def shared_step(self, batch, batch_idx, phase: str, dataloader_idx=None) -> dict:
        """One sampled-partial REINFORCE step, or the shared POMO inference step."""
        if phase != "train":
            return super().shared_step(batch, batch_idx, phase, dataloader_idx)

        if self.advantage_baseline == "teacher":
            teacher_cost = reduced_window_cost_2n(
                batch["depot"],
                batch["locs"],
                batch["actions_2n"],
                batch["start_node"],
            )
        else:
            teacher_cost = None

        decoding = {"decode_type": "sampling"}
        if self.num_samples > 1:
            decoding["num_samples"] = self.num_samples

        td = self.env.reset_partial(batch)
        out = self.policy(td, self.env, phase="train", **decoding)

        if self.num_samples > 1:
            reward = unbatchify(out["reward"], self.num_samples)
            logp = unbatchify(out["log_likelihood"], self.num_samples)
        else:
            reward = out["reward"][:, None]
            logp = out["log_likelihood"][:, None]

        out = self.calculate_loss(td, batch, out, reward, logp, teacher_cost=teacher_cost)
        metrics = self.log_metrics(out, phase, dataloader_idx=dataloader_idx)
        return {"loss": out.get("loss", None), **metrics}
