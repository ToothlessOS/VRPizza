# Experiment: Scaling law for RL?

To get validated conclusions of the different training methods for neural routing solvers, we need to better control the variables.

On the POMO backbone trained CVRP100, RL gives pretty good performance. However, one important mismatch between RL and other method is the dataset size.

With `notebooks/POMO_og.py`, we have REINFORCE with the shared baseline on 100,000 instances sampled fresh from rl4co's CVRP generator every epoch. That's 200 * 100,000 = 20M instances, x20 times compared to the 1M supervised labels for training. The gap will widen if we run more epoches. Here, we want to check how the dataset size influences the performance of RL (What if we cap the total data set to the same 1M dataset used for supervised training? What if we further cut down the number of instances to 100K and 10K).

# Experiment execution

Fork a version of `notebooks/POMO_og.py`, modify the dataloader to make it compatible with this experiment. Here's the setup:

1. 200 epochs, with 100,000 instances freshly generated for each run (Original POMO)
2. Use the 1M HGS-CVRP dataset (999,000 instances after removing the validation set)
3. Use a 100K subset of the 1M HGS-CVRP dataset, so the model sees the same dataset with each epoch

Besides the dataset, everything else should be the same (1e-4 learning rate, 1e-6 weight decay, batchsize, randon seeds, ...). Now an epoch is defined when the model go over 100,000 instances, which do not depend on dataset. Train for 200 epochs initially and add the option the resume from checkpoints if possible.

I am planning on running the experiments on L20-GPU with 48GB of VRAM - you may test on the local machine with a 4060 8G and choose the batchsize that fits with in the VRAM of L20 and gives the best performance (I actually don't really know the proper procedure that fully utilizes the hardware, so I need your advice here.)