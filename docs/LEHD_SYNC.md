# Per-action LEHD training: the reference optimizer schedule

How to train the POMO-backbone LEHD arm with **one optimizer step per decoding action**, as
the reference does, instead of one step per partial window. Written for anyone running or
changing `notebooks/experiments/POMO_sl_lehd_sync.py`, `src/models/pomo_sl_lehd_stepwise.py`
and `scripts/verify_lehd_sync.py`.

The reference is `REF/VRPTrainer.py:162-207` (where `REF` is
`CIAM-Group NCO_code main single_objective-LEHD/`). The aggregated arm it is compared with is
`notebooks/POMO_sl_lehd.py` / `LEHDPOMOSL`; see [LEHD_SL.md](LEHD_SL.md).

## Why this exists

The aggregated arm teacher-forces a whole partial in one forward pass and takes one optimizer
step on the per-row mean loss. The reference takes one step per decoding action: it recomputes
the encoder, computes that step's batch-mean cross-entropy, calls
`zero_grad/backward/optimizer.step`, and only then advances the environment.

At the LEHD recipe's batch size that is a large difference:

| | reference | aggregated arm (`lehd-`) | per-action arm (`lehd_sync-`) |
| --- | --- | --- | --- |
| partials / epoch | 1,000,000 | 999,000 | 999,000 |
| effective batch | 1,024 | 1,024 (128 × 8 accumulation) | 1,024 (no accumulation) |
| updates / epoch | ~49,800 | 976 | ~50,000 (one per token) |
| total updates (40 epochs) | ~1.99M | 39,040 | ~2M |
| token terms / full run | ~2.0B | ~2.1B | ~2.1B |
| weights between steps | updated | fixed for the whole window | updated |
| precision | fp32 | bf16-mixed | fp32 by default |

The token-level supervision is essentially the same in all three; what differs is how it is
batched into updates. The aggregated arm compresses ~52 token steps into one large update, so
it takes ~51× fewer optimizer steps and its weights are constant across the window. This arm
removes that aggregation.

## What is identical to the aggregated arm

- The partial dataset, `w ~ Unif{4..N}` once per effective batch, the flips, the route-end
  window, the capacity prefix and the ascending-id reindexing (`src/lehd/subpath.py`,
  `src/envs/lehd_dataset.py`).
- The POMO backbone, the `0 = depot, 1..N` action space, and the checkpoint format: the module
  has no new parameters, so a `lehd_sync-` checkpoint loads into `LEHDPOMOSL` and vice versa.
- Validation and testing: `POMOInferenceMixin._inference_step`, so `val/reward`,
  `val/reward_greedy` and `val/gap_ref` mean the same thing as in the `lehd-`, `sl-` and `rl-`
  runs.
- Adam `1e-4`, no gradient clipping, `MultiStepLR` with `gamma=0.9` replayed once per epoch,
  checkpoint on `val/reward`. Weight decay is `1e-6` in the shipped script; the reference and
  the aggregated arm use `0`, so set `WEIGHT_DECAY=0.0` for a like-for-like run.

## The training loop

`per_step_teacher_forced_update` (`src/models/pomo_sl_lehd_stepwise.py`) implements the
reference rhythm:

```python
td = env.reset_partial(batch)
for step in range(actions.shape[1]):
    active = valid[:, step] & ~td["done"].squeeze(-1)
    if not active.any():
        break
    hidden, _ = policy.encoder(td)                  # recomputed every step
    td, step_env, decoder_input = policy.decoder.pre_decoder_hook(td, env, hidden, 0)
    logits, mask = policy.decoder(td, decoder_input, 0)
    logp = process_logits(logits.to(float32).clone(), mask, mask_logits=True)
    loss = -(logp.gather(1, actions[:, step:step+1]).squeeze(1) * active).sum() \
           / active.sum().clamp_min(1)
    optimizer.zero_grad()
    manual_backward(loss)
    optimizer.step()
    td = step_env.step(td.set("action", actions[:, step]))["next"]
```

The order matches `REF/VRPTrainer.py:189-201`: predict, score the teacher action, step the
optimizer, then advance the environment. The reference's forced first node is already served by
`PartialResetMixin.reset_partial`, so the first update is the first action after the start,
exactly as the reference's step 1.

`LEHDPOMOSLStepwise` turns this into a Lightning module with manual optimization
(`automatic_optimization = False`), so Lightning does not add an automatic update on top. The
LR scheduler is kept out of `configure_optimizers` and stepped once in `on_train_epoch_end`,
because Lightning's automatic scheduler handling is tied to automatic optimization.

## Design choices and deviations

1. **Per-token, not per-reference-decision.** A route boundary is two actions in POMO's space
   (the depot action, then the customer), so a batch performs `max_i n_i` updates, not `w-1`.
   Rows share `w` but differ in boundary count, so the per-step batch is the **active** rows
   (`valid & ~done`), not all 1024. A per-decision variant that groups the `(0, customer)` pair
   into one loss and one update would match the reference's update count exactly; it is not
   implemented yet.
2. **Encoder recomputed every step.** The reference recomputes it because the weights change
   between steps (`REF/VRPModel.py:36-40`). `--cache-encoder` reuses the first step's hidden
   state; it is faster but stale after the first update and is not the reference behaviour.
3. **fp32 by default.** The reference runs fp32; the aggregated arm runs bf16-mixed.
   `--precision bf16-mixed` is the ablation. The CE is always computed in float32 from the
   logits, so precision only affects the network forward.
4. **No gradient accumulation.** The per-step loop advances the environment after every update,
   so the whole 1024-row batch is one forward. The dataset's `w` draw is keyed by
   `index // effective_batch_size`, so this keeps one `w` per optimizer step, the reference's
   batch size.
5. **No gradient clipping**, matching the reference. Lightning warns about
   `gradient_clip_val=None`; that is expected. If instability persists, precision and clipping
   are the next isolates, not the schedule.
6. **The objective is still POMO's N+1 CE** (A3 in the port review): a boundary is scored as
   `P(depot) · P(c | post-depot)`, not LEHD's joint via probability. This arm changes the update
   schedule, not the action-space factorization.

## Running

```bash
.venv/bin/python scripts/verify_lehd_sync.py                       # invariants, no training budget
.venv/bin/python notebooks/experiments/POMO_sl_lehd_sync.py --smoke            # 2 batches, one epoch
.venv/bin/python notebooks/experiments/POMO_sl_lehd_sync.py --precision 32-true --max-epochs 2
.venv/bin/python notebooks/experiments/POMO_sl_lehd_sync.py                    # full 40 epochs, fp32
.venv/bin/python notebooks/experiments/POMO_sl_lehd_sync.py --precision bf16-mixed   # dtype ablation
.venv/bin/python notebooks/experiments/POMO_sl_lehd_sync.py --resume           # continue last.ckpt
```

The smoke overrides the batch to 64 and the partials to 128 so the per-action loop is quick;
the full run uses the reference batch 1024 with no accumulation. `--cache-encoder` is the speed
ablation. `--resume` continues from `<checkpoints>/<run_name>/last.ckpt` and re-anchors the
environment's epoch counter so the data seed sequence continues; pass the same `--precision`
and `--max-epochs` as the original run so the checkpoint directory and LR milestones match.
`--ckpt-path` resumes from an explicit checkpoint instead.

The shipped SLURM template wraps the same options (cluster settings from
`submit_rl_scaling.sh`):

```bash
SMOKE=1 sbatch scripts/submit_lehd_sync.sh                  # pipeline check
EPOCHS=2 sbatch scripts/submit_lehd_sync.sh                 # pilot
sbatch scripts/submit_lehd_sync.sh                          # full run
RESUME=1 EPOCHS=40 sbatch scripts/submit_lehd_sync.sh       # requeue
```

The run logs to the dedicated SwanLab project `cvrp-lehd-sync`; the aggregated `lehd-` arms
remain in `cvrp-train-pomo`.

Evaluate the run with the normal drivers; the run prefix is registered as `lehd_sync`:

```bash
.venv/bin/python notebooks/eval_pomo.py --checkpoint lehd_sync=<ckpt> --datasets vrp100_test_lkh
.venv/bin/python notebooks/eval_rrc.py --checkpoints lehd_sync --datasets vrp100_test_lkh
```

## Verification

`scripts/verify_lehd_sync.py` pins:

1. **Update schedule.** An equal-length batch performs `w-1` updates; a batch with a depot
   token performs `max_i n_i`; finished rows drop out (`[2, 2, 2, 1]` in the mixed fixture).
2. **Encoder recomputation.** Once per step with the default; once per batch with
   `cache_encoder=True`.
3. **Loss equivalence.** With equal-length rows, the mean of the per-step losses equals the
   aggregated arm's per-row `ce_loss` at the same weights. This is the check that only the
   schedule changed, not the objective.
4. **Weights change between steps.** A recording optimizer sees a parameter change after every
   step, unlike the aggregated path.
5. **Scheduler and resume.** `configure_optimizers` returns only the optimizer; the retained
   scheduler is replayed at the start of each epoch (resume-safe), and `resolve_resume` /
   `reanchor_epoch` are exercised against a temporary checkpoint.
6. **Smoke fit.** A two-epoch Lightning fit changes the parameters, replays the epoch-1 LR,
   and uses the decayed learning rate.

## Reading the results

- `train/updates` is the number of optimizer steps per batch; `train/active_rows` is the mean
  active batch at each step; `train/loss_step_std` is the spread of the per-step losses. They
  are diagnostics for the variable-length schedule.
- Metrics are logged **once per batch** (`log_every_n_steps=1`), so the first SwanLab point
  arrives after the first batch rather than after the first epoch. The logger's x-axis is the
  batch count; `train/optimizer_steps` carries the cumulative optimizer-step count, and
  `train/updates` the steps in the current batch. Validation metrics appear at epoch end.
- `train/loss` is the mean of the per-step batch losses (the reference logs the same quantity,
  `REF/VRPTrainer.py:203-205`). It is **not** comparable to the aggregated arm's per-row
  `ce_loss`, and neither is comparable to the paper's CE because of the action-space
  factorization.
- Compare `val/reward_greedy` first: it is the unaugmented single rollout and the honest early
  signal. `val/reward` is the 8×1 checkpoint criterion.
- To test the instability hypothesis, hold the data and network fixed and change only the
  schedule: `lehd-` (aggregated) vs `lehd_sync-` (per action), then `lehd_sync-` fp32 vs bf16.

## Files

| file | role |
| --- | --- |
| `src/models/pomo_sl_lehd_stepwise.py` | `LEHDPOMOSLStepwise`, `per_step_teacher_forced_update` |
| `notebooks/experiments/POMO_sl_lehd_sync.py` | training entry point, precision/budget/resume flags |
| `scripts/submit_lehd_sync.sh` | SLURM template for the cluster |
| `scripts/verify_lehd_sync.py` | PASS/FAIL invariant suite |
| `src/models/__init__.py` | export |
| `notebooks/eval_pomo.py` | `lehd_sync` registry entry |

Caveat on cost: the POMO encoder is six layers, the reference's is one, and the per-step loop
recomputes it at every action. Run the smoke, then a 1-2 epoch pilot, before committing to 40
epochs.

## Current shared six-run config and 2N variant

The script's constants were updated for the six-run action-space ablation: default precision
is `bf16-mixed` (not fp32), weight decay is `1e-6`, LR is constant (`gamma = 1.0`), gradient
clip is `1.0`, and batch is `1024` with no accumulation. The run label is now
`lehd_sync_abl`. A 2N action-space version is available with `--action-space 2n`
(`LEHDPOMOSLStepwiseTwoN`, label `lehd_sync_abl_2n`); in 2N every window has exactly `w - 1`
actions, so this arm takes `w - 1` updates per batch and matches the reference's update
count. See [LEHD_2N.md](LEHD_2N.md). The earlier reference-recipe numbers above describe
the original `lehd_sync-` runs, which are kept for comparison.
