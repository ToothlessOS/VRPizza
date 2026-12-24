# LEHD's 2N action space on the POMO backbone

How the `2N` `(customer, via_depot)` action space is implemented for the three LEHD arms
(`sl_lehd`, `sl_lehd_sync`, `rl_lehd`), why it exists, and how the six-run action-space
ablation is configured. Written for anyone running or changing `src/envs/cvrp_2n.py`,
`src/models/components/pomo_2n.py`, the three `*_2n` model modules and the
`--action-space` flag on the three training scripts.

## Why this exists

POMO's action space is `N + 1` tokens: `0 = depot`, `1..N = customers`. A route boundary is
therefore two decisions — a depot token and then the customer — and a partial window of `w`
customers has a variable number of scored tokens (`w - 1` customers plus one depot token per
interior boundary).

LEHD's reference (`REF/CVRP/VRPModel.py`, `REF/CVRP/VRPEnv.py`) instead scores a `2N`
distribution every step: for each customer, a **direct** and a **via-depot** channel. Every
action serves exactly one customer, so a route boundary is one decision and every window has
exactly `w - 1` decisions.

The 2N variant isolates the action-space factorisation from the optimization-schedule
question. In particular, with 2N actions every row in a partial batch has the same length, so
the aggregated SL per-row CE and the per-step sync objective agree at fixed weights; that
equality does not hold for the N+1 token sequences when rows have different numbers of route
boundaries.

## Action encoding

Zero-based, width `2N` (for a partial window of width `w`, `2w`):

| action range | meaning |
| --- | --- |
| `0 .. N-1` | direct visit to customer `c = a + 1` |
| `N .. 2N-1` | via-depot visit to customer `c = a - N + 1` |

`a` is always a customer visit; the flag (`a >= N`) says whether the vehicle returns to
the depot first. The final return to the depot is implicit. A full instance takes `N` steps
and a partial window takes `w - 1` steps after the pre-served start, so all rows finish
together.

Teacher labels are produced by `actions_to_2n(actions, w)` in `src/lehd/subpath.py`: it walks
the existing N+1 sequence (`0` = depot, `1..w` = customers) and maps a customer following a
depot token to `w + c - 1`, and a direct customer to `c - 1`. The result has length `w - 1`
and no depot tokens. The original `actions`/`valid` fields stay unchanged, so the N+1 arms,
RRC and existing verifiers are unaffected. `LEHDPartialDataset(emit_two_n=True)` adds
`actions_2n [B, w-1]` and `valid_2n [B, w-1]` to the batch; `LEHD2NCVRPEnv` sets
`emit_two_n_actions = True` so its training dataset emits them.

## Environment semantics

`TwoNActionMixin` (`src/envs/cvrp_2n.py`) is mixed into the existing CVRP environments. It
reuses the same state fields (`visited`, `used_capacity`, `current_node`, ...) and overrides
only the action semantics:

- **Step**: decode `(customer, via)`; direct adds the demand to `used_capacity`, via reloads
  (`used_capacity = demand[c]`) before serving the customer; mark `visited`, set
  `current_node = customer`. `done` fires when all customers are visited (the depot is not
  an action). Already-done rows treat action 0 as a no-op.
- **Action mask** (`[B, 2w]`): a direct action is feasible when the customer is unvisited
  and fits the remaining capacity; a via action is feasible when the customer is unvisited
  and `current_node != 0` (no redundant return from the depot, so no duplicate
  depot-to-customer action). Done rows keep only action 0 available so the masked softmax
  stays finite.
- **Reward**: summed edge lengths of the closed tour. For each action, add `d(prev, c)` when
  direct or `d(prev, depot) + d(depot, c)` when via, starting from the depot (or the
  pre-served `start_node` for a partial), and add `d(last, depot)`. The helpers are
  `cost_of_2n_actions` and `reduced_window_cost_2n`; the latter equals
  `reduced_window_cost` on the expanded N+1 sequence.
- **Multistart**: `get_num_starts` returns `N` (one per customer); `select_start_nodes` maps
  each selected customer `c` to its via index `N + c - 1`, so POMO's multistart forces a
  route start. Single-start greedy masks via at the depot and starts with a direct action,
  which is physically identical.

The environment classes are:

- `LEHD2NCVRPEnv`: SL training environment (partial dataset + full-instance val/test);
- `LEHDRL2NCVRPEnv`: RL environment, keeps `start_node` and uses the 2N reward with the
  start prepended;
- `LEHDEval2NCVRPEnv`: dataset-free partial-reset environment for tests;
- `Eval2NCVRPEnv`: dataset-free full-instance environment for `eval_pomo.py`.

## Model architecture

`TwoNAttentionModelPolicy` / `TwoNAttentionModelDecoder` (`src/models/components/pomo_2n.py`)
reuse POMO's encoder (6 layers, instance normalization, no graph context), CVRP context /
step embeddings and pointer attention. Only the final head changes:

- direct logit for customer `c`: `glimpse · logit_key[c] / sqrt(E)` (the ordinary POMO
  pointer score);
- via logit for customer `c`: `glimpse · via_logit_key[c] / sqrt(E)`, where
  `via_logit_key` is one additional `Linear(E, E)` projection of the node embeddings.

The two channels share the same glimpse, which already contains the remaining capacity
through rl4co's CVRP context embedding. The output is `[direct (N), via (N)]`, matching the
environment mask layout. Inner attention over the node sequence uses depot plus unvisited
customers as its key mask (capacity-blocked direct customers remain visible because they are
still reachable via the depot), while the returned 2N action mask drives
`process_logits`/sampling as usual.

This is the POMO pointer analogue of LEHD's two-channel `Linear_final`. The only new
parameter is `via_logit_key`; the encoder, context and pointer projections keep their POMO
shapes. Because of the new key, 2N checkpoints are not state-dict compatible with N+1 POMO
checkpoints (and vice versa). All arms train from scratch.

## The three training arms

New model modules:

- `src/models/pomo_sl_lehd_2n.py`: `LEHDPOMOSLTwoN`, teacher-forced CE on `actions_2n`
  (per-row mean; all rows equal length). Validation uses `POMOInferenceMixin` on the 2N env,
  so `val/reward`, `val/reward_greedy` and `val/gap_ref` keep their meaning.
- `src/models/pomo_sl_lehd_stepwise_2n.py`: `LEHDPOMOSLStepwiseTwoN`, one optimizer step per
  remaining customer (`w - 1` updates per batch, all rows active). It reuses the per-action
  loop, which reads `actions_2n` / `valid_2n` via the module's `actions_key`/`valid_key`
  attributes. This is the reference's update count and rhythm.
- `src/models/pomo_rl_lehd_2n.py`: `LEHDPOMORLTwoN`, REINFORCE on 2N rollouts; the teacher
  baseline cost comes from `reduced_window_cost_2n(actions_2n, start_node)`; the shared
  baseline is label-free. The loss still divides by `w = batch["num_loc"]`, keeping the
  existing RL recipe; the number of sampled decisions is now exactly `w - 1`.

All three entry points accept `--action-space {n+1,2n}` (default `n+1`):

```bash
.venv/bin/python notebooks/POMO_sl_lehd.py --action-space 2n --smoke
.venv/bin/python notebooks/experiments/POMO_sl_lehd_sync.py --action-space 2n --smoke
.venv/bin/python notebooks/POMO_rl_lehd.py --action-space 2n --baseline shared --num-samples 4 --smoke
```

## Shared six-run ablation recipe

All six experiments — the three arms x `{n+1, 2n}` — use the POMO RL setup from
`notebooks/experiments/POMO_og_scaling.py`:

| setting | value |
| --- | --- |
| LR | `1e-4` |
| weight decay | `1e-6` |
| LR schedule | none (`gamma = 1.0`, MultiStepLR is constant) |
| precision | `bf16-mixed` (CPU fallback in the smoke docs is `32-true`) |
| gradient clip | `1.0` (the `RL4COTrainer` default) |
| effective batch | `1024` partials (one `w` draw per effective batch) |
| microbatch | SL aggregated and sync: `1024` x 1 accumulation |
| microbatch (RL) | shared `K=4`: `256` partials x 4 accumulation (= 1024 rollouts/forward) |

Run labels are distinct from the earlier `lehd-`, `lehd_sync-` and `lehd_rl_shared-` runs so
checkpoint discovery cannot collide:

| arm | N+1 label | 2N label |
| --- | --- | --- |
| aggregated SL | `lehd_abl` | `lehd_abl_2n` |
| stepwise SL | `lehd_sync_abl` | `lehd_sync_abl_2n` |
| RL shared `K=4` | `lehd_rl_shared_abl` | `lehd_rl_shared_abl_2n` |

The RL script's default baseline is now `shared` with `K=4`; `--baseline teacher` remains
available. Submit scripts accept `ACTION_SPACE=2n`.

The earlier `docs/LEHD_SYNC.md` and `docs/LEHD_RL.md` recipes differ in precision, weight
decay, LR decay and gradient clipping; the six-run recipe above is the controlled setting
for the action-space ablation.

## Evaluation

`notebooks/eval_pomo.py` registers the six new labels in `MODEL_CLASSES`. 2N models are
attached to `Eval2NCVRPEnv` per customer count, while N+1 models keep `EvalCVRPEnv`;
`_inference_step` and `run_batch` are unchanged. `--mcts` rejects 2N labels because the MCTS
oracle assumes the N+1 action space. `notebooks/eval_rrc.py` / `src/rrc` also still assume
N+1 action sequences; RRC on 2N checkpoints is a follow-up.

## Submitting the six runs

Two SLURM job-array scripts train and evaluate one action-space group each:

```bash
sbatch scripts/submit_lehd_abl_n1.sh    # tasks 0/1/2: sl, sync, rl (labels lehd_abl, lehd_sync_abl, lehd_rl_shared_abl)
sbatch scripts/submit_lehd_abl_2n.sh    # same three arms with 2N labels lehd_abl_2n, lehd_sync_abl_2n, lehd_rl_shared_abl_2n
```

Each array task trains one arm under the shared recipe, then runs `notebooks/eval_pomo.py`
only (no RRC) through `scripts/swanlab_tee.py`. N+1 training and evaluation log to the
SwanLab project `cvrp-lehd-n-1`; 2N log to `cvrp-lehd-2n`. writing
`results/<label>_eval_pomo.txt` and `logs/eval_pomo/<label>_results.npz`. Overrides:
`EPOCHS`, `LIMIT`, `CKPT` + `EVAL_ONLY=1` to re-run evaluation without training,
`DATASETS`, `SWAN_EXTRA="--no-swanlab"`, and `ARM=sl|sync|rl` for a non-array run.

## Plain POMO RL (POMO_og) on the 2N action space

For the plain REINFORCE baseline on generated CVRP100 there is a 2N counterpart of
`notebooks/POMO_og.py`:

- `src/envs.RLCVRP2NEnv(TwoNActionMixin, RLCVRPEnv)` — generated training instances plus the
  file-backed held-out validation split, with the 2N action semantics;
- `src/models.POMORLTwoN` — `POMORL` with the 2N policy head, inheriting POMO's
  shared-baseline REINFORCE training and `POMOInferenceMixin` validation;
- `notebooks/experiments/POMO_og_2n.py` — same POMO RL settings as `POMO_og.py` (200 epochs
  x 100k generated CVRP100 instances, batch 64, LR `1e-4`, WD `1e-6`, bf16-mixed, no LR
  decay, clip 1.0), run label `rl_2n-vrp100-lr-0.0001-wd-1e-06-B-64-s0`;
- `scripts/submit_pomo_og_2n.sh` — single-GPU training followed by POMO evaluation only (no
  RRC) through `scripts/swanlab_tee.py`, with `EPOCHS`/`BATCH`/`RESUME=1`/`EVAL_ONLY=1`/`CKPT`/
  `LIMIT`/`DATASETS`/`SWANLAB_PROJECT`/`SWAN_EXTRA` overrides. The default SwanLab project is
  `cvrp-pomo-2n`; pass `SWANLAB_PROJECT=cvrp-lehd-2n` to place it beside the 2N LEHD runs.

`rl_2n` is registered in `notebooks/eval_pomo.py`, which scores it on `Eval2NCVRPEnv`.

## 200-epoch continuation runs

`scripts/submit_lehd_abl_200_epochs.sh` reruns the three promising arms for 200 epochs with
the same recipe, saved separately from the 40-epoch runs:

- array 0: `sl_n1` — N+1, aggregated SL (`lehd_abl`);
- array 1: `rl_n1` — N+1, RL shared K=4 (`lehd_rl_shared_abl`);
- array 2: `rl_2n` — 2N, RL shared K=4 (`lehd_rl_shared_abl_2n`).

It passes `--max-epochs 200 --run-suffix 200-epochs` so checkpoints go to
`checkpoints/<run_name>-200-epochs/`, and `--swanlab-project cvrp-lehd-200-epochs` (override
with `SWANLAB_PROJECT`). Evaluation (POMO only, no RRC) uses the suffixed labels
`<label>_200e` and separate result/npz files. `RESUME=1` continues the 200-epoch runs.

## Deviations from the LEHD reference

- **Capacity masking.** The reference scores all unselected customers across both channels
  and silently forces `flag = 1` in the environment if the direct action would exceed
  capacity. Here direct actions that do not fit are masked (matching POMO's feasibility
  rule), and via is always available for an unvisited customer.
- **No duplicate via-at-depot action.** Via is masked when `current_node == 0`; the
  reference allows `flag = 1` on the first step and forces it in the tester.
- **POMO backbone, not LEHD's heavy decoder.** The encoder/decoder keep POMO's architecture;
  the 2N head adds the via logit-key projection described above.
- **Horizon normalisation.** The RL loss keeps `/ w` from the existing `LEHDPOMORL` recipe
  even though there are now `w - 1` decisions, so the action-space comparison changes only
  the action space.
- **No RRC/MCTS for 2N yet.**

## Verification

```bash
.venv/bin/python scripts/verify_lehd_2n.py
.venv/bin/python scripts/verify_lehd_data.py
.venv/bin/python scripts/verify_lehd_rl.py
.venv/bin/python scripts/verify_lehd_sync.py
```

`verify_lehd_2n.py` pins the 2N label conversion, cost equality with the N+1 helpers and an
independent closed-tour computation, env mask/capacity/done semantics, decoder shapes,
teacher-forced gradients, multistart via starts and reward replay, the stepwise `w-1` update
count and fixed-weight equality with the aggregated CE, and the RL reward/baseline
conventions. The three smoke commands above run the complete train/validation pipeline on
CPU without writing checkpoints.

## Files

| file | role |
| --- | --- |
| `src/envs/cvrp_2n.py` | `TwoNActionMixin`, 2N cost helpers, env classes |
| `src/models/components/pomo_2n.py` | `TwoNPrecomputedCache`, `TwoNAttentionModelDecoder`, `TwoNAttentionModelPolicy` |
| `src/models/pomo_sl_lehd_2n.py` | `LEHDPOMOSLTwoN` |
| `src/models/pomo_sl_lehd_stepwise_2n.py` | `LEHDPOMOSLStepwiseTwoN` |
| `src/models/pomo_rl_lehd_2n.py` | `LEHDPOMORLTwoN` |
| `src/models/pomo_rl_2n.py` | `POMORLTwoN` (plain POMO RL on 2N) |
| `src/lehd/subpath.py` | `actions_to_2n` teacher conversion |
| `src/envs/lehd_dataset.py` | opt-in `actions_2n` / `valid_2n` |
| `scripts/verify_lehd_2n.py` | PASS/FAIL verification suite |
| `notebooks/POMO_sl_lehd.py`, `notebooks/experiments/POMO_sl_lehd_sync.py`, `notebooks/POMO_rl_lehd.py` | `--action-space` entry points and shared recipe |
| `notebooks/experiments/POMO_og_2n.py`, `scripts/submit_pomo_og_2n.sh` | plain POMO RL 2N entry point and SLURM script |
| `scripts/submit_lehd_abl_200_epochs.sh` | 200-epoch continuation of the three promising arms |
| `notebooks/eval_pomo.py` | new labels and 2N eval env |
