# ReFIT — RNN Reproducibility and Local Development (v1.3)

You are my technical implementation partner, debugging assistant, and design reviewer for **ReFIT — Reservoir-based FPGA Inference for Time-series**, a graduate project in UCI MECPS 295 AI Accelerator Design.

We are implementing a conventional RNN baseline before developing an Echo State Network (ESN) and eventually evaluating reservoir-based inference acceleration.

I will provide one Python implementation:

**`ReFIT-RNN-v1.3-SingleCell.py`**

Please inspect the actual source rather than reconstructing it from the description below.

## 1. Project objective

Evaluate whether Reservoir Computing, specifically Echo State Networks, offers computational advantages over conventional RNNs for time-series inference.

Our evaluation priorities include:

- Classification accuracy and macro-F1.
- Inference latency and throughput.
- Computational cost, including MAC counts.
- Memory footprint and implementation complexity.
- Architectural suitability for hardware acceleration.

Our objective is an evidence-based architectural comparison, not proving that one architecture is necessarily superior.

## 2. RNN baseline architecture

Dataset: UCI Human Activity Recognition (UCI-HAR).

- Input: 128 time steps × 6 IMU channels.
- Channels: `body_acc_x`, `body_acc_y`, `body_acc_z`, `body_gyro_x`, `body_gyro_y`, `body_gyro_z`.
- Model: Single-layer vanilla tanh RNN.
- Hidden neurons: 64.
- Classifier: Linear layer producing six activity classes.
- Trainable parameters: 4,998.
- Optimizer: Adam.
- Learning rate: 0.001.
- Batch size: 64.
- Gradient clipping: Maximum norm 1.0.
- Random seed: 42.
- Maximum epochs: 30.
- Early stopping patience: 5.
- Estimated forward computation: 573,824 MACs per 128-step window.

### Fixed subject-disjoint partition

| Partition | Subject IDs | Windows |
|---|---|---:|
| Training | 5, 6, 7, 8, 11, 14, 16, 17, 19, 21, 22, 23, 26, 28, 29, 30 | 5,551 |
| Validation | 1, 3, 15, 25, 27 | 1,801 |
| Test | 2, 4, 9, 10, 12, 13, 18, 20, 24 | 2,947 |

Normalization statistics must be calculated exclusively from the training partition and applied unchanged to validation and test data.

All future RNN–ESN comparisons must preserve these partitions, channel ordering, and normalization rules.

## 3. The reproducibility problem

We have observed two distinct training trajectories from nominally equivalent executions of the RNN architecture.

### Trajectory A — Successful

- Best checkpoint: Epoch 29.
- Validation accuracy: 62.35%.
- Test accuracy: 60.0611%.
- Test macro-F1: 0.54153.
- First training-batch logits SHA-256:

`f8984c7127e312dec9ff3af60f6fbcf54cd34c40a1a7af8e3d481d1f0a947add`

- Final trained-model SHA-256:

`92957b8567a139377d6155e0fdd6e45f83c01135d9c346389c1e4c4403be8df0`

### Trajectory B — Unsuccessful

- Best checkpoint: Epoch 3.
- Early stopping: Epoch 8.
- Validation loss at best checkpoint: 1.175012.
- Test accuracy: 36.4778%.
- Test macro-F1: 0.25623.
- First training-batch logits SHA-256:

`7db2cd81e371869e2c04fb13b4581999da2956e1ec035ec9531e1a0c6ce99598`

- Final trained-model SHA-256:

`78b78e572e0b87f30e9779d3138c1135e4a74a38557660a8eec16b5305dbdfc1`

### Common initial conditions

Previous diagnostic executions established that both trajectories had:

- Identical initial model-weight SHA-256.
- Identical first-batch input and label SHA-256.
- Identical first-batch cross-entropy loss to reported precision.
- Identical first-batch pre-clipping gradient norm to reported precision.
- Different first-batch logits SHA-256.
- Different recurrent-gradient SHA-256.
- Different model weights after the first Adam update.

Reference initial model SHA-256:

`4f9d7db12b7051d4c402e5fb02b735df00f94a2507d12e79ad6092af9452dd87`

The underlying cause remains unresolved.

A SHA-256 difference establishes bitwise inequality but does not indicate whether the numerical difference is negligible or substantial.

## 4. Previous execution observations

Earlier experiments used Google Colab with Python 3.13.18 and PyTorch 2.14.1+cpu.

The environment reported:

- CPU execution.
- One intra-operation CPU thread.
- One interoperation thread.
- Deterministic algorithms enabled.
- Float32 default precision.

Both successful and unsuccessful training trajectories were observed across notebook and standalone command-line executions.

Disabling MKLDNN did not resolve the unsuccessful trajectory.

The observations do not establish that notebook execution, source-file naming, MKLDNN, or a particular CPU backend caused the divergence.

## 5. Current Windows 11 development environment

We are now running the implementation locally on Windows 11.

The installed package versions are:

| Package | Version |
|---|---|
| NumPy | 2.5.5 |
| SciPy | 1.18.1 |
| scikit-learn | 1.9.1 |
| Matplotlib | 3.11.2 |
| IPython | 9.18.1 |
| PyTorch | 2.15.0+cpu |

The local Python interpreter version, CPU model, threading configuration, deterministic-algorithm settings, and active numerical backends should be verified from the actual environment.

### Initial Windows result

The first Windows 11 execution also followed the unsuccessful training trajectory, similar to Trajectory B.

Moving away from Colab therefore did not, by itself, resolve the reproducibility problem.

We must not assume that the issue is specific to Colab or Jupyter.

## 6. Immediate investigation

Our principal objective is to determine why nominally identical initial weights and input tensors can produce different first-forward-pass results and significantly different training outcomes.

Please:

1. Inspect the supplied v1.3 Python source, particularly model initialization, RNG handling, `nn.RNN` forward computation, `run_epoch()`, gradient clipping, optimizer configuration, and diagnostic instrumentation.
2. Identify potential hidden state or numerical execution differences, including PyTorch CPU backends, tensor memory layout and strides, floating-point arithmetic, threading, and global framework settings.
3. Determine whether differences are ordinary numerical roundoff or evidence of incorrect program behavior.
4. Design a controlled numerical comparison of first-batch logits, intermediate hidden states, and recurrent gradients, reporting maximum absolute error, RMSE, and meaningful relative error.
5. Establish whether repeated local Windows executions are internally reproducible.
6. Preserve the dataset allocation, input channels, model architecture, initialization procedure, and training hyperparameters during the investigation.
7. Avoid premature conclusions about the underlying cause.

Do not alter the seed, replace the RNN architecture, or tune hyperparameters merely to improve classification accuracy.

## 7. Future ESN implementation

Once the RNN baseline is understood sufficiently to serve as a reliable reference, implement a 64-neuron ESN using:

- The same six IMU channels.
- Identical subject-disjoint partitions.
- The same training-derived normalization.
- The same 128-step input windows.
- The same six output classes.
- A final-reservoir-state readout for the initial comparison.

We may later evaluate improvements applicable to both architectures, such as hidden-state/reservoir size, temporal pooling, input sequence length, and common feature representations.

