# Ablation for optimization and action spaces

I just trained to POMO-backbone with LEHD-style SL that backpropagates at each decoding action (`notebooks/experiments/POMO_sl_lehd_sync.py`).

This version of model have acceptable in-indistribution performance (a bit worse than RL), but the cross-size and cross-distribution generalization collapses. However, the old training script (`notebooks/POMO_sl_lehd.py`) have a better generalization performance - the difference is that this old version sum the loss at each action and only backpropagtes at the end.

# Tasks:

We want to see if the two different optimization implementation actually contribute to the performance difference.

1. Compare `notebooks/experiments/POMO_sl_lehd_sync.py` and `notebooks/POMO_sl_lehd.py` to confirm that the only difference is the optimization setups.
2. Compare the implementation of `notebooks/POMO_sl_lehd.py` and `notebooks/POMO_rl_lehd.py` to give me a review, especially on how `rl` differs from `sl`.
3. Refer to the LEHD implementation in `/home/toothlessos/Projects/nrp/CIAM-Group NCO_code main single_objective-LEHD/CVRP` and implement a version of POMO with $2N$ action spaces (Visit the $N$ customers via depot / direct) instead of the current $N+1$ actions ($N$ customers + 1 depot). This require changing both the model architecture and env - plan about this and we will look at the changes together. We will implement a version of this for `sl_lehd_sync`, `sl_lehd` and `rl_lehd`.