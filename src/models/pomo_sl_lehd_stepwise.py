"""LEHD-style supervised POMO with the reference's per-step optimizer schedule.

The canonical :class:`~src.models.LEHDPOMOSL` teacher-forces a whole partial window and takes
one optimizer step on the aggregated per-row loss. The reference trainer
(``REF/VRPTrainer.py:162-207``) instead takes one optimizer step per decoding action: it
recomputes the encoder, computes that step's batch-mean cross-entropy, calls
``zero_grad/backward/optimizer.step``, and only then advances the environment.

:class:`LEHDPOMOSLStepwise` reproduces that schedule on the same data and network:

* manual optimization (``automatic_optimization = False``), so Lightning does not add a
  second step;
* one ``zero_grad -> backward -> optimizer.step`` per teacher action, with the environment
  advanced only after the step;
* the encoder recomputed every step by default, because the weights change between steps
  (``REF/VRPModel.py:36-40``). ``cache_encoder=True`` reuses the first step's hidden state as
  a documented speed deviation.

The loss at each step is the batch mean over the rows that still have a teacher action. Rows
in one batch share ``w`` but differ in the number of depot tokens, so a finished row drops out
of later steps; ``valid`` already excludes padding. This is the per-token variant described in
the plan: a route boundary costs two updates (the depot action and the following customer),
unlike the reference's single via decision. A per-decision grouping can be added later.

The loop lives in :func:`per_step_teacher_forced_update` rather than in ``training_step`` so
the verifier can drive it with a plain optimizer, without a Lightning Trainer.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from rl4co.utils.decoding import process_logits

from src.models.pomo_sl_lehd import LEHDPOMOSL

__all__ = [
    "LEHDPOMOSLStepwise",
    "PerStepResult",
    "per_step_teacher_forced_update",
]


@dataclass
class PerStepResult:
    """What one per-action teacher-forced batch did.

    Attributes:
        losses: ``[updates]`` detached loss of each optimizer step, in order.
        updates: Number of optimizer steps taken.
        encoder_forwards: Number of encoder calls (one per step when recomputing, one total
            when caching).
        active_rows: ``[updates]`` number of rows that contributed to each step.
    """

    losses: torch.Tensor
    updates: int
    encoder_forwards: int
    active_rows: torch.Tensor


def per_step_teacher_forced_update(
    module,
    batch,
    optimizer,
    *,
    perform_steps: bool = True,
    backward=None,
) -> PerStepResult:
    """Teacher-force a partial window and step the optimizer after every action.

    Args:
        module: A module with ``env``, ``policy``, ``cache_encoder`` and ``ce_dtype``. The
            policy must expose rl4co's ``encoder(td) -> (hidden, init)`` and
            ``decoder(td, hidden, num_starts) -> (logits, mask)``, with the decoder's
            ``pre_decoder_hook`` called between them as ``AutoregressivePolicy`` does.
            Optional ``actions_key`` / ``valid_key`` attributes select which batch fields
            carry the teacher sequence (defaults ``"actions"`` / ``"valid"``; the 2N arms
            use ``"actions_2n"`` / ``"valid_2n"``).
        batch: A partial batch carrying the teacher actions and validity mask ``[B, T]``.
        optimizer: The optimizer stepped once per active action. Ignored when
            ``perform_steps`` is false.
        perform_steps: When false, compute the per-step losses without backward or optimizer
            steps. Used by the verifier to compare the per-step CE with the aggregated loss at
            one weight vector.
        backward: Optional backward callable. Training passes ``module.manual_backward`` so
            Lightning's precision plugin is used; the verifier leaves it ``None`` for
            ``loss.backward()``.

    Returns:
        A :class:`PerStepResult` whose ``losses`` are detached scalars.

    Raises:
        RuntimeError: If the batch has no active teacher actions.
    """
    actions_key = getattr(module, "actions_key", "actions")
    valid_key = getattr(module, "valid_key", "valid")
    actions = batch[actions_key]
    valid = batch[valid_key]
    td = module.env.reset_partial(batch)

    cache_encoder = bool(getattr(module, "cache_encoder", False))
    ce_dtype = getattr(module, "ce_dtype", torch.float32)
    temperature = float(getattr(module.policy, "temperature", 1.0))
    tanh_clipping = float(getattr(module.policy, "tanh_clipping", 0.0))
    backward_fn = backward or (lambda loss: loss.backward())

    hidden = None
    losses: list[torch.Tensor] = []
    active_rows: list[torch.Tensor] = []
    encoder_forwards = 0

    # A no-grad dry run still needs the forward values, and avoids retaining a graph that is
    # never backpropagated.
    with torch.set_grad_enabled(perform_steps):
        for step in range(actions.shape[1]):
            active = valid[:, step] & ~td["done"].squeeze(-1)
            if not active.any():
                break

            if hidden is None:
                hidden, _ = module.policy.encoder(td)
                encoder_forwards += 1

            # Same hook sequence as `AutoregressivePolicy.forward`: the AM decoder expects
            # the precomputed cache this returns; the LEHD decoder returns the encoder
            # output unchanged.
            td, step_env, decoder_input = module.policy.decoder.pre_decoder_hook(
                td, module.env, hidden, 0
            )
            logits, mask = module.policy.decoder(td, decoder_input, 0)
            # `process_logits` masks in place; clone so the decoder's output tensor is not
            # mutated underneath autograd.
            logp = process_logits(
                logits.to(ce_dtype).clone(),
                mask,
                temperature=temperature,
                tanh_clipping=tanh_clipping,
                mask_logits=True,
            )
            chosen = logp.gather(1, actions[:, step : step + 1]).squeeze(1)
            weights = active.to(chosen.dtype)
            loss = -(chosen * weights).sum() / weights.sum().clamp_min(1.0)

            if perform_steps:
                optimizer.zero_grad()
                backward_fn(loss)
                optimizer.step()

            if not cache_encoder:
                hidden = None

            td = step_env.step(td.set("action", actions[:, step]))["next"]
            losses.append(loss.detach())
            active_rows.append(active.sum().detach())

    if not losses:
        raise RuntimeError("the batch has no active teacher action to score")

    return PerStepResult(
        losses=torch.stack(losses),
        updates=len(losses),
        encoder_forwards=encoder_forwards,
        active_rows=torch.stack(active_rows),
    )


class LEHDPOMOSLStepwise(LEHDPOMOSL):
    """LEHD-style supervised POMO with one optimizer step per teacher action.

    Args:
        env: A :class:`~src.envs.LEHDCVRPEnv`, which supplies ``reset_partial``.
        cache_encoder: Reuse the first step's encoder output within a batch. This is faster
            but stale after the first optimizer step; default ``False`` matches the reference.
        ce_dtype: Dtype used for the cross-entropy. ``torch.float32`` is the default;
            ``torch.float64`` mirrors the reference's final log more closely.
        **kwargs: Forwarded to :class:`~src.models.LEHDPOMOSL`.

    The module is training-only; validation and testing still go through
    :meth:`~src.models.components.pomo_inference.POMOInferenceMixin._inference_step`, so the
    checkpoint metrics mean exactly what they mean in the aggregated ``lehd-`` arm.
    """

    def __init__(
        self,
        env,
        cache_encoder: bool = False,
        ce_dtype: torch.dtype = torch.float32,
        **kwargs,
    ) -> None:
        super().__init__(env, **kwargs)
        self.cache_encoder = bool(cache_encoder)
        self.ce_dtype = ce_dtype
        self._manual_scheduler = None
        # Manual optimization: the per-step loop owns zero_grad/backward/step.
        self.automatic_optimization = False

    # -- Lightning hooks --------------------------------------------------------

    def configure_optimizers(self):
        """Return the optimizer only; the scheduler is replayed at the start of each epoch.

        Lightning's automatic scheduler stepping is tied to automatic optimization, and a
        scheduler returned here is not restored correctly alongside a manually stepped
        optimizer. Keeping it out of the returned config and replaying it in
        ``on_train_epoch_start`` makes the reference's "decay once per epoch" explicit,
        resume-safe, and free of a double step.
        """
        configured = super().configure_optimizers()
        if isinstance(configured, tuple):
            optimizers, scheduler_config = configured
            scheduler = (
                scheduler_config.get("scheduler")
                if isinstance(scheduler_config, dict)
                else None
            )
            self._manual_scheduler = scheduler
            return optimizers
        self._manual_scheduler = None
        return configured

    def on_train_epoch_start(self) -> None:
        """Replay the epoch LR schedule up to the current epoch.

        Lightning restores the optimizer's learning rate from the checkpoint, but not this
        scheduler's ``last_epoch``: the scheduler is deliberately not returned from
        ``configure_optimizers``, so it is not checkpointed. Stepping here, rather than at the
        end of an epoch, makes a resumed run land on the same LR as a fresh run at the same
        epoch and avoids a double step.
        """
        if self._manual_scheduler is None:
            return
        while self._manual_scheduler.last_epoch < self.current_epoch:
            self._manual_scheduler.step()

    def training_step(self, batch, batch_idx: int):
        """Run one per-action teacher-forced batch, updating the optimizer each step."""
        optimizer = self.optimizers()
        if isinstance(optimizer, (list, tuple)):
            optimizer = optimizer[0]

        result = per_step_teacher_forced_update(
            self,
            batch,
            optimizer,
            perform_steps=True,
            backward=self.manual_backward,
        )

        mean_loss = result.losses.mean()
        # `on_step=True` matters here: the aggregated arm's epoch can take hours, and
        # `on_epoch=True` alone would not call the logger until the epoch ends. Each batch is
        # ~`w` optimizer steps, so this is one point per batch, not one per step.
        self.log(
            "train/loss",
            mean_loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )
        # The aggregated arm's `ce_loss` is the same scalar under a different schedule; keep
        # the key so the two runs can be compared without renaming columns.
        self.log(
            "train/ce_loss",
            mean_loss,
            on_step=True,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            "train/updates",
            float(result.updates),
            on_step=True,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            "train/active_rows",
            result.active_rows.float().mean(),
            on_step=True,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            "train/loss_step_std",
            result.losses.std(unbiased=False),
            on_step=True,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            "train/encoder_forwards",
            float(result.encoder_forwards),
            on_step=True,
            on_epoch=True,
            sync_dist=True,
        )
        self.log(
            "train/lr",
            float(optimizer.param_groups[0]["lr"]),
            on_step=True,
            on_epoch=True,
            sync_dist=True,
        )
        # The logger's x-axis is the batch count; this is the cumulative optimizer-step count,
        # the quantity that matters for comparing update budgets across arms.
        self.log(
            "train/optimizer_steps",
            float(self.trainer.global_step),
            on_step=True,
            on_epoch=False,
            sync_dist=True,
        )
        # Manual optimization: the loss has already been backpropagated and stepped.
        return None
