#!/usr/bin/env python
"""Verify the 2N action-space implementation without pytest.

Run from the project root::

    .venv/bin/python scripts/verify_lehd_2n.py

Checks:

* the teacher action conversion to the 2N encoding round-trips to the same
  ``(customer, flag)`` pairs and has exactly ``w - 1`` actions;
* the 2N cost helpers agree with the N+1 reduced window cost and with
  :func:`cost_from_flags`, and the full-instance reward matches the N+1 reward;
* the environment's mask, capacity reload, done timing and partial reset state;
* the 2N decoder's logits/mask shapes, teacher-forced CE, multistart start
  actions (via-depot) and feasible rollouts;
* the 2N stepwise loop takes one update per remaining customer and matches the
  aggregated objective at fixed weights;
* the 2N RL reward equals ``-C_red`` of the sampled 2N actions and the shared
  loss ignores labels.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tensordict import TensorDict  # noqa: E402
from rl4co.utils.decoding import process_logits  # noqa: E402
from rl4co.utils.ops import unbatchify  # noqa: E402

from src.envs import (  # noqa: E402
    Eval2NCVRPEnv,
    EvalCVRPEnv,
    LEHDEval2NCVRPEnv,
    LEHDRL2NCVRPEnv,
    RLCVRP2NEnv,
    cost_of_2n_actions,
    reduced_window_cost,
    reduced_window_cost_2n,
)
from src.envs.lehd_dataset import collate_partials  # noqa: E402
from src.envs.parser import InstanceLayout  # noqa: E402
from src.lehd.subpath import (  # noqa: E402
    actions_to_2n,
    parse_window_actions,
    sample_window,
    split_routes,
)
from src.models import (  # noqa: E402
    LEHDPOMORLTwoN,
    LEHDPOMOSLStepwiseTwoN,
    LEHDPOMOSLTwoN,
    POMORLTwoN,
)
from src.models.components.pomo_2n import TwoNAttentionModelPolicy  # noqa: E402
from src.models.pomo_sl_lehd_2n import partial_teacher_forced_two_n_train_step  # noqa: E402
from src.models.pomo_sl_lehd_stepwise import per_step_teacher_forced_update  # noqa: E402

DATA = Path("data/CVRP/testing dataset/vrp100_test_lkh.txt")
CAPACITY = 50.0

failures: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(f"  {'PASS' if condition else 'FAIL'}  {name}{f'  ({detail})' if detail else ''}")
    if not condition:
        failures.append(name)


def sample_records(count: int) -> list[dict[str, np.ndarray]]:
    records = []
    with open(DATA) as handle:
        for line in itertools.islice(handle, count):
            layout = InstanceLayout.from_tokens(line.split(","))
            records.append(layout.parse(line))
    return records


def build_batch(records: list[dict], w: int, seed: int = 0):
    items, windows = [], []
    for index, record in enumerate(records):
        routes = split_routes(record["tour"], record["flags"])
        rng = np.random.default_rng([seed, index])
        window = sample_window(routes, record["locs"], record["demand"], w, rng)
        windows.append(window)
        items.append(
            {
                "depot": record["depot"],
                "locs": window.locs_w,
                "demand": window.demand_w,
                "capacity": record["capacity"],
                "cost": record["cost"],
                "start_node": np.int64(window.start_local),
                "used_capacity0": np.float32(window.used_capacity0),
                "actions": window.actions,
                "actions_2n": actions_to_2n(window.actions, w),
                "num_loc": np.int64(w),
            }
        )
    return collate_partials(items), windows


def expand_2n_to_n1(actions: np.ndarray, n: int) -> np.ndarray:
    out = []
    for raw in np.asarray(actions, dtype=np.int64).tolist():
        if raw >= n:
            out.append(0)
        out.append(raw % n + 1)
    return np.asarray(out, dtype=np.int64)


def verify_conversion_and_cost() -> None:
    print("\n[1/5] 2N action conversion and cost helpers")
    records = sample_records(4)
    all_equal = True
    all_length = True
    for w in (4, 10, 20):
        batch, windows = build_batch(records, w=w)
        for row, window in enumerate(windows):
            actions_n1 = window.actions
            actions_2n = batch["actions_2n"][row].numpy()
            if actions_2n.size != w - 1:
                all_length = False
            pairs_expected = parse_window_actions(
                window.start_local,
                1,
                actions_n1,
                np.arange(1, w + 1),
                w,
            )
            pairs_actual = parse_window_actions(
                window.start_local,
                1,
                expand_2n_to_n1(actions_2n, w),
                np.arange(1, w + 1),
                w,
            )
            if pairs_expected != pairs_actual:
                all_equal = False
    check("actions_to_2n emits w - 1 actions", all_length)
    check("2N round-trips to the same (customer, flag) pairs", all_equal)

    w = 10
    batch, windows = build_batch(sample_records(3), w=w)
    n1_cost = reduced_window_cost(
        batch["depot"],
        batch["locs"],
        torch.cat([batch["start_node"][:, None], batch["actions"]], dim=1),
    )
    two_n_cost = reduced_window_cost_2n(
        batch["depot"], batch["locs"], batch["actions_2n"], batch["start_node"]
    )
    check("teacher 2N reduced cost == N+1 reduced cost", torch.allclose(n1_cost, two_n_cost, atol=1e-5))

    flags_cost_equal = True
    rng = np.random.default_rng(123)
    for row, window in enumerate(windows):
        remaining = [c for c in range(1, w + 1) if c != window.start_local]
        rng.shuffle(remaining)
        flags = rng.integers(0, 2, size=len(remaining))
        # A reconstruction may either continue the start's route or break before the
        # first customer; both are legal 2N actions.
        actions = [
            (w + c - 1) if flag else (c - 1)
            for c, flag in zip(remaining, flags)
        ]
        helper = float(
            reduced_window_cost_2n(
                batch["depot"][row : row + 1],
                batch["locs"][row : row + 1],
                torch.tensor([actions], dtype=torch.long),
                batch["start_node"][row : row + 1],
            )[0]
        )
        coords = np.vstack([batch["depot"][row].numpy()[None, :], batch["locs"][row].numpy()])
        sequence = [coords[0], coords[window.start_local]]
        for c, flag in zip(remaining, flags):
            if flag:
                sequence.append(coords[0])
            sequence.append(coords[c])
        sequence.append(coords[0])
        manual = float(
            np.linalg.norm(np.diff(np.asarray(sequence), axis=0), axis=1).sum()
        )
        if not np.isclose(manual, helper, atol=1e-5):
            flags_cost_equal = False
    check("reduced_window_cost_2n == independent closed-tour cost", flags_cost_equal)

    # Full-instance 2N reward equals the N+1 reward on the expanded action sequence.
    full = Eval2NCVRPEnv(num_loc=6, capacity=1.0)
    n1_full = EvalCVRPEnv(num_loc=6, capacity=1.0)
    rng = np.random.default_rng(7)
    locs = torch.tensor(rng.random((2, 6, 2)), dtype=torch.float32)
    demand = torch.tensor(rng.random((2, 6)) * 0.15, dtype=torch.float32)
    full_batch = TensorDict(
        {"depot": torch.zeros(2, 2), "locs": locs, "demand": demand, "capacity": torch.ones(2)},
        batch_size=[2],
    )
    actions2 = []
    for _ in range(2):
        perm = rng.permutation(6) + 1
        via = rng.integers(0, 2, size=6)
        actions2.append([6 + c - 1 if f else c - 1 for c, f in zip(perm, via)])
    actions2 = torch.tensor(actions2, dtype=torch.long)
    td2 = full.reset(full.make_input_td(full_batch.clone()))
    td1 = n1_full.reset(n1_full.make_input_td(full_batch.clone()))
    reward2 = full.get_reward(td2, actions2)
    expanded_rows = [expand_2n_to_n1(a.numpy(), 6) for a in actions2]
    width = max(len(row) for row in expanded_rows)
    expanded = np.zeros((2, width), dtype=np.int64)
    for row, seq in enumerate(expanded_rows):
        expanded[row, : len(seq)] = seq
    reward1 = n1_full.get_reward(td1, torch.tensor(expanded, dtype=torch.long))
    check("full-instance 2N reward == N+1 reward", torch.allclose(reward2, reward1, atol=1e-5))


def verify_environment() -> None:
    print("\n[2/5] environment masks, stepping and partial state")
    env = Eval2NCVRPEnv(num_loc=3, capacity=1.0)
    batch = TensorDict(
        {
            "depot": torch.zeros(1, 2),
            "locs": torch.tensor([[[0.0, 1.0], [1.0, 0.0], [0.0, -1.0]]]),
            "demand": torch.tensor([[0.6, 0.6, 0.4]]),
            "capacity": torch.ones(1),
        },
        batch_size=[1],
    )
    td = env.reset(env.make_input_td(batch))
    mask = td["action_mask"]
    check("mask has shape 2N", tuple(mask.shape) == (1, 6))
    check("direct feasible at reset", bool(mask[0, :3].all()))
    check("via masked at reset", not bool(mask[0, 3:].any()))

    td["action"] = torch.tensor([0])
    td = env.step(td)["next"]
    mask = td["action_mask"]
    check(
        "direct blocked when visited or capacity exceeded",
        (not bool(mask[0, 0])) and (not bool(mask[0, 1])) and bool(mask[0, 2]),
    )
    check(
        "via feasible only for unvisited customers after a customer",
        (not bool(mask[0, 3])) and bool(mask[0, 4]) and bool(mask[0, 5]),
    )

    used_before = td["used_capacity"].clone()
    td["action"] = torch.tensor([3 + 1])  # via customer 2 resets capacity
    td = env.step(td)["next"]
    check("via reloads capacity", torch.allclose(td["used_capacity"], torch.tensor([[0.6]])))
    check("via updates current node", int(td["current_node"]) == 2)

    td["action"] = torch.tensor([3 + 2])  # via customer 3
    td = env.step(td)["next"]
    check("done fires on the last customer", bool(td["done"].all()))
    check("done row keeps a finite action", bool(td["action_mask"][0, 0]) and int(td["action_mask"].sum()) == 1)

    # Partial reset carries the residual load and the 2N mask.
    partial_env = LEHDEval2NCVRPEnv(num_loc=3, capacity=1.0)
    batch_p, _ = build_batch(sample_records(2), w=4)
    tp = partial_env.reset_partial(batch_p)
    check("partial mask has shape 2w", tuple(tp["action_mask"].shape) == (2, 8))
    check(
        "partial residual capacity carried",
        torch.allclose(tp["used_capacity"], (batch_p["used_capacity0"] / batch_p["capacity"])[:, None]),
    )
    check("partial current node is start", bool((tp["current_node"].squeeze(-1) == batch_p["start_node"]).all()))
    check("partial via allowed (route already started)", bool(tp["action_mask"][:, 4:].any(-1).all()))


def verify_model_and_inference() -> None:
    print("\n[3/5] 2N model, teacher forcing and multistart inference")
    torch.manual_seed(0)
    w = 6
    batch, _ = build_batch(sample_records(2), w=w)
    env = LEHDEval2NCVRPEnv(num_loc=w, capacity=1.0)
    model = LEHDPOMOSLTwoN(
        env,
        policy_kwargs={"num_encoder_layers": 1},
        batch_size=2,
        train_data_size=2,
        val_data_size=2,
        num_augment=1,
        eval_greedy=False,
    )
    check("2N state dict has via_logit_key", any("via_logit_key" in k for k in model.state_dict()))
    check("2N policy is TwoNAttentionModelPolicy", isinstance(model.policy, TwoNAttentionModelPolicy))

    td = env.reset_partial(batch)
    logits, mask = model.policy.decoder(
        td,
        model.policy.decoder.pre_decoder_hook(td, env, model.policy.encoder(td)[0], 0)[2],
        0,
    )
    check("decoder logits are [B, 2w]", tuple(logits.shape) == (2, 2 * w))
    check("decoder mask matches env mask", torch.equal(mask, td["action_mask"]))
    logp = process_logits(logits.float().clone(), mask, mask_logits=True)
    check("masked log-probs are finite where feasible", bool(torch.isfinite(logp[mask]).all()))

    out = model.shared_step(batch, 0, "train")
    check("teacher-forced CE is finite", bool(torch.isfinite(out["loss"])))
    out["loss"].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    check("backward produces finite gradients", bool(grads) and all(bool(torch.isfinite(g).all()) for g in grads))

    # Multistart on a full instance: forced first action is via-depot; rewards replay.
    full_batch = TensorDict(
        {
            "depot": batch["depot"],
            "locs": torch.stack([torch.linspace(0, 1, w), torch.zeros(w)], dim=1).repeat(2, 1, 1),
            "demand": torch.full((2, w), 0.1),
            "capacity": torch.ones(2),
            "cost": torch.ones(2),
        },
        batch_size=[2],
    )
    full_env = Eval2NCVRPEnv(num_loc=w, capacity=1.0)
    model.env = full_env
    with torch.no_grad():
        multi = model.policy(
            full_env.reset(full_env.make_input_td(full_batch)),
            full_env,
            phase="test",
            decode_type="multistart_greedy",
            num_starts=w,
        )
        check("multistart actions are [B*S, N]", tuple(multi["actions"].shape) == (2 * w, w))
        check("multistart first actions are via-depot starts", bool((multi["actions"][:, 0] >= w).all()))
        repeated = full_batch.repeat(w)
        replay = -reduced_window_cost_2n(
            repeated["depot"], repeated["locs"], multi["actions"], None
        )
        check("multistart rewards replay with the 2N helper", torch.allclose(multi["reward"], replay, atol=1e-5))

        val = model._inference_step(full_batch, "val")
        check("validation metrics are finite", bool(torch.isfinite(val["reward"]).all()) and bool(torch.isfinite(val["gap_ref"]).all()))


def verify_stepwise_and_rl() -> None:
    print("\n[4/5] 2N stepwise loop and RL objective")
    torch.manual_seed(1)
    w = 6
    batch, _ = build_batch(sample_records(3), w=w)
    env = LEHDEval2NCVRPEnv(num_loc=w, capacity=1.0)

    stepwise = LEHDPOMOSLStepwiseTwoN(
        env,
        policy_kwargs={"num_encoder_layers": 1},
        batch_size=3,
        train_data_size=3,
        val_data_size=3,
        num_augment=1,
        eval_greedy=False,
    )
    optimizer = torch.optim.Adam(stepwise.parameters(), lr=1e-4)
    dry = per_step_teacher_forced_update(stepwise, batch, optimizer, perform_steps=False)
    check("stepwise takes w - 1 updates", dry.updates == w - 1, str(dry.updates))
    check("every row is active at every step", bool((dry.active_rows == 3).all()))
    aggregated = partial_teacher_forced_two_n_train_step(stepwise, batch)["loss"]
    check(
        "fixed-weight per-step mean == aggregated 2N CE",
        torch.allclose(dry.losses.mean(), aggregated, atol=1e-5),
        f"{float(dry.losses.mean()):.6f} vs {float(aggregated):.6f}",
    )
    before = sum(float(p.detach().double().sum()) for p in stepwise.parameters())
    done = per_step_teacher_forced_update(stepwise, batch, optimizer, perform_steps=True)
    after = sum(float(p.detach().double().sum()) for p in stepwise.parameters())
    check("stepwise steps change the weights", done.updates == w - 1 and after != before)

    # RL env and teacher-cost convention.
    rl_env = LEHDRL2NCVRPEnv(
        data_path=str(DATA),
        num_loc=100,
        capacity=CAPACITY,
        val_instances=100,
        effective_batch_size=8,
    )
    rl_batch, _ = build_batch(sample_records(3), w=10)
    rl_model = LEHDPOMORLTwoN(
        rl_env,
        policy_kwargs={"num_encoder_layers": 1},
        advantage_baseline="shared",
        num_samples=4,
        num_augment=1,
        eval_greedy=False,
    )
    td = rl_env.reset_partial(rl_batch)
    with torch.no_grad():
        rolled = rl_model.policy(
            td, rl_env, phase="train", decode_type="sampling", num_samples=4
        )
        reward = unbatchify(rolled["reward"], 4)
        expected_flat = -reduced_window_cost_2n(
            rl_batch["depot"].repeat(4, 1),
            rl_batch["locs"].repeat(4, 1, 1),
            rolled["actions"],
            rl_batch["start_node"].repeat(4),
        )
        check("RL sample rewards replay with C_red", torch.allclose(rolled["reward"], expected_flat, atol=1e-5))

        logp = unbatchify(rolled["log_likelihood"], 4)
        clean = rl_model.calculate_loss(td, rl_batch, {}, reward, logp)
        perturbed = rl_batch.clone()
        perturbed["actions_2n"] = torch.randint(
            0, 2 * 10, rl_batch["actions_2n"].shape, dtype=torch.long
        )
        perturbed["cost"] = torch.rand_like(rl_batch["cost"])
        changed = rl_model.calculate_loss(td, perturbed, {}, reward, logp)
        check("shared 2N loss ignores actions_2n/cost", torch.allclose(clean["loss"], changed["loss"]))

    loss = rl_model.shared_step(rl_batch, 0, "train")["loss"]
    check("RL train loss is finite", bool(torch.isfinite(loss)))

    # Teacher cost convention matches the N+1 helper.
    teacher_cost = reduced_window_cost_2n(
        rl_batch["depot"], rl_batch["locs"], rl_batch["actions_2n"], rl_batch["start_node"]
    )
    n1_cost = reduced_window_cost(
        rl_batch["depot"],
        rl_batch["locs"],
        torch.cat([rl_batch["start_node"][:, None], rl_batch["actions"]], dim=1),
    )
    check("teacher 2N cost == N+1 cost", torch.allclose(teacher_cost, n1_cost, atol=1e-5))


def verify_plain_pomo_rl_2n() -> None:
    """Generated-train 2N POMO RL environment, model and evaluation registration."""
    print("\n[5/5] plain POMO RL (POMO_og) 2N env, model and eval label")
    env = RLCVRP2NEnv(
        data_path=str(DATA),
        num_loc=100,
        capacity=CAPACITY,
        val_instances=10,
    )
    batch = env.generator(2)
    td = env.reset(batch)
    check("RLCVRP2NEnv reset mask is 2N", tuple(td["action_mask"].shape) == (2, 200))
    check("RLCVRP2NEnv get_num_starts == N", env.get_num_starts(td) == 100)
    starts = env.select_start_nodes(td, 3)
    check("RLCVRP2NEnv start nodes are via indices", bool((starts >= 100).all()))
    check(
        "RLCVRP2NEnv training dataset is generated",
        hasattr(env, "generator") and len(env.dataset(4, phase="train")) == 4,
    )

    eval_env = Eval2NCVRPEnv(num_loc=5, capacity=1.0)
    model = POMORLTwoN(
        eval_env,
        policy_kwargs={"num_encoder_layers": 1},
        batch_size=2,
        train_data_size=2,
        val_data_size=2,
        num_augment=1,
        eval_greedy=False,
    )
    check("POMORLTwoN uses the 2N policy", isinstance(model.policy, TwoNAttentionModelPolicy))
    check("POMORLTwoN has via_logit_key", any("via_logit_key" in k for k in model.state_dict()))

    torch.manual_seed(3)
    rng = np.random.default_rng(4)
    locs = torch.tensor(rng.random((2, 5, 2)), dtype=torch.float32)
    demand = torch.tensor(rng.random((2, 5)) * 0.15, dtype=torch.float32)
    def make_batch():
        return TensorDict(
            {
                "depot": torch.zeros(2, 2),
                "locs": locs.clone(),
                "demand": demand.clone(),
                "capacity": torch.ones(2),
                "cost": torch.ones(2),
            },
            batch_size=[2],
        )

    out = model.shared_step(make_batch(), 0, "train")
    check("POMO 2N shared-baseline loss is finite", bool(torch.isfinite(out["loss"])))
    out["loss"].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    check(
        "POMO 2N backward produces finite gradients",
        bool(grads) and all(bool(torch.isfinite(g).all()) for g in grads),
    )
    with torch.no_grad():
        # Rewards from a 2N rollout replay with the 2N cost helper.
        full_batch = make_batch()
        reset = eval_env.reset(eval_env.make_input_td(full_batch.clone()))
        rolled = model.policy(
            reset, eval_env, phase="test", decode_type="multistart_greedy", num_starts=5
        )
        repeated = full_batch.repeat(5)
        replay = -cost_of_2n_actions(
            repeated["depot"], repeated["locs"], rolled["actions"], None
        )
        check(
            "POMO 2N rollout rewards replay with cost_of_2n_actions",
            torch.allclose(rolled["reward"], replay, atol=1e-5),
        )
        val = model._inference_step(full_batch, "val")
        check(
            "POMO 2N validation metrics are finite",
            bool(torch.isfinite(val["reward"]).all())
            and bool(torch.isfinite(val["gap_ref"]).all()),
        )

    import notebooks.eval_pomo as ep

    check(
        "eval_pomo registers rl_2n -> POMORLTwoN",
        ep.model_class_for("rl_2n") is POMORLTwoN,
    )


def main() -> int:
    verify_conversion_and_cost()
    verify_environment()
    verify_model_and_inference()
    verify_stepwise_and_rl()
    verify_plain_pomo_rl_2n()
    print()
    if failures:
        print(f"FAILED: {', '.join(failures)}")
        return 1
    print("PASSED: all 2N LEHD and plain POMO RL checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
