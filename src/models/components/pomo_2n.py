"""POMO policy with LEHD's 2N ``(customer, via_depot)`` action head.

The POMO encoder, context embedding and pointer attention are reused unchanged. Only the
final action distribution changes: instead of ``N + 1`` logits over ``[depot, customers]``,
the decoder produces ``2N`` logits over ``[direct customers, via-depot customers]``:

* direct logit for customer ``c``: ``glimpse . logit_key[c] / sqrt(E)`` (the ordinary POMO
  pointer score);
* via logit for customer ``c``: ``glimpse . via_logit_key[c] / sqrt(E)``, where
  ``via_logit_key`` is one additional linear projection of the node embeddings.

The two channels share the same glimpse, which already contains the remaining capacity
through rl4co's CVRP context embedding, so the direct/via choice is conditioned on the load
exactly as the customer choice is. This is the pointer analogue of LEHD's two-channel
``Linear_final`` head. Only ``via_logit_key`` is new parameter mass; the encoder, context
and pointer projections keep their POMO shapes.

The decoder returns the same ``(logits, mask)`` contract as rl4co's
``AttentionModelDecoder``, so sampling, greedy, teacher forcing, multistart, rewards and
``get_log_likelihood`` work without a special case.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch import Tensor

from einops import rearrange
from tensordict import TensorDict
from rl4co.models.zoo.am.decoder import AttentionModelDecoder, PrecomputedCache
from rl4co.models.zoo.am.policy import AttentionModelPolicy
from rl4co.utils.ops import batchify, unbatchify

__all__ = [
    "TwoNAttentionModelDecoder",
    "TwoNAttentionModelPolicy",
    "TwoNPrecomputedCache",
]


@dataclass
class TwoNPrecomputedCache(PrecomputedCache):
    """POMO's precomputed cache plus the via-depot logit keys."""

    via_logit_key: Tensor

    def batchify(self, num_starts):
        new_embs = []
        for emb in self.fields:
            if isinstance(emb, Tensor) or isinstance(emb, TensorDict):
                new_embs.append(batchify(emb, num_starts))
            else:
                new_embs.append(emb)
        return TwoNPrecomputedCache(*new_embs)


class TwoNAttentionModelDecoder(AttentionModelDecoder):
    """AttentionModelDecoder producing ``2N`` direct/via logits instead of ``N + 1``."""

    def __init__(
        self,
        embed_dim: int = 128,
        num_heads: int = 8,
        env_name: str = "tsp",
        linear_bias: bool = False,
        use_graph_context: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(
            embed_dim=embed_dim,
            num_heads=num_heads,
            env_name=env_name,
            linear_bias=linear_bias,
            use_graph_context=use_graph_context,
            **kwargs,
        )
        self.via_logit_key = nn.Linear(embed_dim, embed_dim, bias=linear_bias)

    def _precompute_cache(self, embeddings: Tensor, num_starts: int = 0):
        base = super()._precompute_cache(embeddings, num_starts=num_starts)
        return TwoNPrecomputedCache(
            node_embeddings=base.node_embeddings,
            graph_context=base.graph_context,
            glimpse_key=base.glimpse_key,
            glimpse_val=base.glimpse_val,
            logit_key=base.logit_key,
            via_logit_key=self.via_logit_key(embeddings),
        )

    def _scores(self, glimpse: Tensor, keys: Tensor) -> Tensor:
        """Pointer scores for ``keys [B, ..., N, E]``, matching PointerAttention's squeeze."""
        scores = torch.matmul(glimpse, keys.transpose(-2, -1)) / math.sqrt(
            glimpse.size(-1)
        )
        if scores.ndim >= 2 and scores.shape[-2] == 1:
            scores = scores.squeeze(-2)
        return scores

    def forward(self, td: TensorDict, cached: TwoNPrecomputedCache, num_starts: int = 0):
        has_dyn_emb_multi_start = self.is_dynamic_embedding and num_starts > 1

        if has_dyn_emb_multi_start:
            cached = cached.batchify(num_starts=num_starts)
        elif num_starts > 1:
            td = unbatchify(td, num_starts)

        glimpse_q = self._compute_q(cached, td)
        glimpse_k, glimpse_v, logit_k = self._compute_kvl(cached, td)

        # Inner attention over [depot, customers]. The depot stays visible (it is the
        # context node); visited customers are masked. Capacity-blocked direct customers
        # remain visible because they are still reachable via the depot.
        visited = td["visited"]
        unselected = visited[..., 1:] == 0
        ones = torch.ones_like(unselected[..., :1])
        node_mask = torch.cat([ones, unselected], dim=-1)

        heads = self.pointer._inner_mha(
            glimpse_q, glimpse_k, glimpse_v, node_mask
        )
        glimpse = self.pointer._project_out(heads)

        # Score only customer nodes (exclude the depot column).
        direct_keys = logit_k[..., 1:, :]
        via_keys = cached.via_logit_key[..., 1:, :]
        direct_logits = self._scores(glimpse, direct_keys)
        via_logits = self._scores(glimpse, via_keys)
        logits = torch.cat([direct_logits, via_logits], dim=-1)

        if getattr(self.pointer, "check_nan", False):
            assert not torch.isnan(logits).any(), "Logits contain NaNs"

        mask = td["action_mask"]
        if num_starts > 1 and not has_dyn_emb_multi_start:
            logits = rearrange(logits, "b s l -> (s b) l", s=num_starts)
            mask = rearrange(mask, "b s l -> (s b) l", s=num_starts)
        return logits, mask


class TwoNAttentionModelPolicy(AttentionModelPolicy):
    """POMO's attention policy with :class:`TwoNAttentionModelDecoder`."""

    def __init__(
        self,
        embed_dim: int = 128,
        num_encoder_layers: int = 6,
        num_heads: int = 8,
        normalization: str = "instance",
        feedforward_hidden: int = 512,
        env_name: str = "cvrp",
        use_graph_context: bool = False,
        linear_bias_decoder: bool = False,
        **kwargs,
    ) -> None:
        decoder = TwoNAttentionModelDecoder(
            embed_dim=embed_dim,
            num_heads=num_heads,
            env_name=env_name,
            linear_bias=linear_bias_decoder,
            use_graph_context=use_graph_context,
        )
        super().__init__(
            decoder=decoder,
            embed_dim=embed_dim,
            num_encoder_layers=num_encoder_layers,
            num_heads=num_heads,
            normalization=normalization,
            feedforward_hidden=feedforward_hidden,
            env_name=env_name,
            use_graph_context=use_graph_context,
            linear_bias_decoder=linear_bias_decoder,
            **kwargs,
        )
