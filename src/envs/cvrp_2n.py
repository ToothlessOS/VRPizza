"""CVRP environments with LEHD's 2N action space.

The reference LEHD decoder scores a ``2N`` distribution over ``(customer, via_depot)``
pairs at every step, so a route boundary is one decision instead of POMO's two tokens
(``0 = depot``, then the customer). The encoding used here mirrors the reference's flat
layout, zero-based:

* ``0 .. N-1``: direct visit to customer ``c = a + 1``;
* ``N .. 2N-1``: visit to customer ``c = a - N + 1`` after returning to the depot.

Every action serves exactly one customer, so a full instance takes ``N`` steps and a
LEHD partial window of width ``w`` takes ``w - 1`` steps after its pre-served start.
All rows in a batch therefore share the same horizon.

:class:`TwoNActionMixin` overrides only the action semantics of an existing CVRP
environment: stepping, masking, reward and multistart start nodes. The state fields
(``visited``, ``used_capacity``, ``current_node``, ...) are the same as in the N+1
environment, and the N+1 classes are untouched.
"""

from __future__ import annotations

import torch

from src.envs.cvrp_eval import EvalCVRPEnv
from src.envs.cvrp_rl import RLCVRPEnv
from src.envs.cvrp_rl_lehd import LEHDRLCVRPEnv
from src.envs.cvrp_sl_lehd import LEHDCVRPEnv, LEHDEvalCVRPEnv

__all__ = [
    "Eval2NCVRPEnv",
    "LEHD2NCVRPEnv",
    "LEHDEval2NCVRPEnv",
    "LEHDRL2NCVRPEnv",
    "RLCVRP2NEnv",
    "TwoNActionMixin",
    "cost_of_2n_actions",
    "reduced_window_cost_2n",
]


def _validate_actions(depot, locs, actions):
    """Validate the common shapes of a 2N cost call."""
    if depot.ndim != 2 or depot.shape[-1] != 2:
        raise ValueError(f"depot must be [B, 2], got {tuple(depot.shape)}")
    if locs.ndim != 3 or locs.shape[-1] != 2:
        raise ValueError(f"locs must be [B, n, 2], got {tuple(locs.shape)}")
    if actions.ndim != 2:
        raise ValueError(f"actions must be [B, T], got {tuple(actions.shape)}")
    if depot.shape[0] != locs.shape[0] or depot.shape[0] != actions.shape[0]:
        raise ValueError(
            f"batch sizes disagree: depot {tuple(depot.shape)}, locs {tuple(locs.shape)}, "
            f"actions {tuple(actions.shape)}"
        )


def cost_of_2n_actions(
    depot: torch.Tensor,
    locs: torch.Tensor,
    actions: torch.Tensor,
    start: torch.Tensor | None = None,
) -> torch.Tensor:
    """Closed-tour cost of a reconstruction in the 2N action space.

    Args:
        depot: ``[B, 2]`` depot coordinates.
        locs: ``[B, n, 2]`` customer coordinates in local id order (local id ``i`` is
            row ``i - 1``).
        actions: ``[B, T]`` 2N actions: ``a < n`` is direct to customer ``a + 1`` and
            ``a >= n`` is via the depot to customer ``a - n + 1``.
        start: Optional ``[B]`` 1-based local id of a pre-served start. When given, the
            first edge is ``start -> first action`` (or the via route through the
            depot) and the tour is closed back to the depot. When ``None`` the tour
            begins at the depot.

    Returns:
        ``[B]`` positive tour lengths in the coordinates' units.
    """
    actions = actions.to(torch.long)
    _validate_actions(depot, locs, actions)
    batch, n, _ = locs.shape
    if actions.shape[1] == 0:
        return torch.zeros(batch, dtype=depot.dtype, device=depot.device)
    if bool((actions < 0).any()) or bool((actions >= 2 * n).any()):
        raise ValueError(f"2N actions must lie in [0, {2 * n})")

    coords = torch.cat([depot[:, None, :], locs], dim=1)  # [B, n + 1, 2]
    customer = actions % n + 1  # coords index of the customer
    via = actions >= n

    # Previous location at every step: the start/depot before the first action, then
    # the customer of the preceding action.
    if start is None:
        first_prev = coords[:, 0:1, :].expand(-1, actions.shape[1], -1)
        start_edge = torch.zeros(batch, dtype=depot.dtype, device=depot.device)
    else:
        start = start.to(torch.long).reshape(-1)
        if start.shape[0] != batch:
            raise ValueError(
                f"start has {start.shape[0]} rows but actions has {batch}; the decoder's "
                "batchification did not carry the start through"
            )
        start_xy = coords.gather(
            1, start[:, None, None].expand(-1, -1, 2)
        )  # [B, 1, 2]
        first_prev = start_xy.expand(-1, actions.shape[1], -1)
        # The reduced tour starts at the depot and enters the pre-served start.
        start_edge = (coords[:, 0, :] - start_xy[:, 0, :]).norm(dim=-1)

    if actions.shape[1] > 1:
        rest_prev = coords.gather(
            1, customer[:, :-1, None].expand(-1, -1, 2)
        )  # [B, T-1, 2]
        prev = torch.cat([first_prev[:, :1], rest_prev], dim=1)
    else:
        prev = first_prev

    cur = coords.gather(1, customer[..., None].expand(-1, -1, 2))
    depot_xy = coords[:, 0:1, :].expand(-1, actions.shape[1], -1)

    direct_len = (cur - prev).norm(dim=-1)
    via_len = (depot_xy - prev).norm(dim=-1) + (cur - depot_xy).norm(dim=-1)
    edges = torch.where(via, via_len, direct_len).sum(dim=-1)

    last = cur[:, -1, :]
    return start_edge + edges + (coords[:, 0, :] - last).norm(dim=-1)


def reduced_window_cost_2n(
    depot: torch.Tensor,
    locs: torch.Tensor,
    actions: torch.Tensor,
    start: torch.Tensor,
) -> torch.Tensor:
    """Reduced closed-tour cost of a partial reconstruction in the 2N encoding.

    This is the 2N counterpart of :func:`~src.envs.cvrp_rl_lehd.reduced_window_cost`:
    the start is pre-served and prepended, and interior via-depot actions contribute
    the two edges through the depot.

    Args:
        depot: ``[B, 2]`` depot coordinates.
        locs: ``[B, w, 2]`` window customer coordinates.
        actions: ``[B, w-1]`` 2N reconstruction actions after the start.
        start: ``[B]`` 1-based local id of the pre-served start.

    Returns:
        ``[B]`` positive reduced window costs.
    """
    return cost_of_2n_actions(depot, locs, actions, start=start)


class TwoNActionMixin:
    """Action semantics for LEHD's 2N ``(customer, via_depot)`` space.

    Mix this in ahead of any CVRP environment in this repo. The environment state is
    unchanged; only stepping, masking, reward, multistart start selection and the
    optional solution check are overridden.
    """

    @staticmethod
    def get_action_mask(td):
        """Return the ``[B, 2n]`` feasibility mask for the 2N action space.

        A direct action is feasible when the customer is unvisited and fits the
        remaining capacity (the same feasibility rule as POMO's N+1 customer mask). A
        via-depot action is feasible when the customer is unvisited and the vehicle is
        not already at the depot (so returning from the depot is not a duplicate
        action). Done rows keep only action 0 available as a structural no-op so the
        masked softmax stays finite.
        """
        demand = td["demand"]
        visited = td["visited"]
        used = td["used_capacity"]
        capacity = td["vehicle_capacity"]
        current = td["current_node"]

        unvisited = visited[..., 1:] == 0
        fits = used + demand <= capacity + 1e-5
        direct = unvisited & fits
        via = unvisited & (current != 0)
        mask = torch.cat([direct, via], dim=-1)

        done = visited[..., 1:].sum(-1, keepdim=True) == visited.shape[-1] - 1
        if bool(done.any()):
            rows = done.squeeze(-1).bool()
            mask = mask.clone()
            mask[rows] = False
            mask[rows, 0] = True
        return mask

    def _step(self, td):
        action = td["action"].to(torch.long)
        n = td["demand"].shape[-1]
        customer = action % n + 1  # 1-based customer id
        via = action >= n

        was_done = td["done"].reshape(-1).bool()
        active = (~was_done).unsqueeze(-1)

        demand_c = td["demand"].gather(1, (customer - 1)[:, None])
        used = td["used_capacity"]
        new_used = torch.where(via.unsqueeze(-1), demand_c, used + demand_c)
        new_used = torch.where(active, new_used, used)

        previous_visited = td["visited"]
        new_visited = previous_visited.clone().scatter(1, customer[:, None], 1)
        new_visited = torch.where(active, new_visited, previous_visited)

        previous_current = td["current_node"]
        new_current = torch.where(active, customer[:, None], previous_current)

        new_done = (
            new_visited[..., 1:].sum(-1, keepdim=True) == new_visited.shape[-1] - 1
        )
        new_done = torch.where(active, new_done, td["done"])

        reward_dtype = (
            td["reward"].dtype if "reward" in td.keys() else torch.float32
        )
        reward = torch.zeros_like(td["done"], dtype=reward_dtype)
        td.update(
            {
                "current_node": new_current,
                "used_capacity": new_used,
                "visited": new_visited,
                "reward": reward,
                "done": new_done,
            }
        )
        td.set("action_mask", self.get_action_mask(td))
        return td

    def _get_reward(self, td, actions):
        actions = actions.to(torch.long)
        start = None
        if "start_node" in td.keys():
            start = td["start_node"].to(torch.long).reshape(-1)
        cost = cost_of_2n_actions(
            td["locs"][:, 0, :], td["locs"][:, 1:, :], actions, start=start
        )
        return -cost

    def get_num_starts(self, td):
        """Number of POMO start nodes: one per customer, not one per 2N action."""
        return int(td["demand"].shape[-1])

    def select_start_nodes(self, td, num_starts):
        """Select POMO start customers as their via-depot action indices.

        The base helper returns 1-based customer ids in start-major order
        (``arange(num_starts).repeat_interleave(B)``). A start at customer ``c`` is
        the via action ``n + c - 1`` in this encoding.
        """
        n = int(td["demand"].shape[-1])
        batch = int(td["demand"].shape[0])
        customers = (
            torch.arange(num_starts, device=td.device).repeat_interleave(batch) % n + 1
        )
        return customers + (n - 1)

    def check_solution_validity(self, td, actions):
        """Check uniqueness and capacity feasibility of a 2N action sequence."""
        actions = actions.to(torch.long)
        n = int(td["demand"].shape[-1])
        batch, length = actions.shape
        customer = actions % n  # 0-based
        via = actions >= n

        if "start_node" in td.keys():
            start = td["start_node"].to(torch.long).reshape(-1) - 1
            expected = torch.ones(batch, n, dtype=torch.bool, device=actions.device)
            expected.scatter_(1, start[:, None], False)
            covered = torch.zeros(batch, n, dtype=torch.long, device=actions.device)
            covered.scatter_add_(1, customer, torch.ones_like(customer))
            if not bool((covered == expected.long()).all()):
                raise AssertionError("2N actions must visit every non-start customer once")
            initial = td["demand"].gather(1, start[:, None]).squeeze(1)
        else:
            if length != n:
                raise AssertionError(f"full-instance 2N rollout has {length} actions, expected {n}")
            for row in range(batch):
                if sorted(customer[row].tolist()) != list(range(n)):
                    raise AssertionError("2N actions must be a permutation of all customers")
            initial = torch.zeros(batch, dtype=td["demand"].dtype, device=actions.device)

        used = initial
        capacity = td["vehicle_capacity"].reshape(batch)
        for step in range(length):
            demand_c = td["demand"].gather(1, customer[:, step : step + 1]).squeeze(1)
            used = torch.where(via[:, step], demand_c, used + demand_c)
            if bool((used > capacity + 1e-5).any()):
                raise AssertionError("2N actions exceed vehicle capacity")


class LEHD2NCVRPEnv(TwoNActionMixin, LEHDCVRPEnv):
    """LEHD partial-solution environment using the 2N action space."""

    emit_two_n_actions = True


class LEHDRL2NCVRPEnv(TwoNActionMixin, LEHDRLCVRPEnv):
    """LEHD RL environment using the 2N action space and fixed-start reward."""

    emit_two_n_actions = True


class LEHDEval2NCVRPEnv(TwoNActionMixin, LEHDEvalCVRPEnv):
    """Dataset-free partial-reset environment with the 2N action space."""


class Eval2NCVRPEnv(TwoNActionMixin, EvalCVRPEnv):
    """Dataset-free full-instance environment with the 2N action space."""


class RLCVRP2NEnv(TwoNActionMixin, RLCVRPEnv):
    """POMO RL environment with the 2N action space and generated training data.

    Training uses :class:`~src.envs.RLCVRPEnv`'s generated instances; validation and
    testing stay on the file-backed held-out dataset. The 2N action semantics come from
    :class:`TwoNActionMixin`.
    """
