# Implementation Plan: Latent Dynamics Simulator for HIL-SERL

**Version**: 1.0
**Date**: 2026-03-22
**Design Reference**: [`docs/learned_simulator_design_v2.md`](../learned_simulator_design_v2.md)
**Codebase Reference**: [`docs/code_implementation_guide.md`](../code_implementation_guide.md)

---

## Overview

This plan implements a lightweight learned simulator that operates in the SAC agent's representation space (ResNet-10 features + proprioception). The simulator is an MLP that predicts the next (visual features, proprio state, reward) given the current state and action. It integrates into the existing HIL-SERL training loop via the Dyna architecture — adding imagined transitions as a third data source alongside demo and online buffers.

See the [design doc](../learned_simulator_design_v2.md) for the full rationale. Key sections to read first:
- Section 1 ("Why This Works") — explains why we can simulate in latent space
- Section 2 ("Architecture") — the MLP dynamics model and sim env
- Section 7.1 ("What is Flax") — the neural network framework used throughout
- Section 7.2 ("What is Dyna") — the RL framework for mixing real and imagined data

---

## Milestones

| # | Milestone | Description | Dependencies |
|---|-----------|-------------|--------------|
| M0 | Environment Setup | Create and validate the conda environment with all dependencies | None |
| M1 | Latent Dataset Extraction | Encode demo images through frozen ResNet-10, produce training data for dynamics model | M0, Demo data, ResNet-10 weights |
| M2 | Dynamics Model Training | Train and validate the MLP dynamics model | M1 |
| M3 | Simulated Environment | Wrap dynamics model as a Gymnasium env, test standalone SAC training in sim | M2 |
| M4 | Dyna Integration | Add imagined buffer to the HIL-SERL learner loop | M2, M3 |
| M5 | Ensemble Uncertainty | Train model ensemble, filter imagined transitions by uncertainty | M4 |
| M6 | Online Co-Learning | Retrain dynamics model periodically as real data grows | M4, M5 |

---

## Milestone 0: Environment Setup

**Goal**: Create a single, reproducible conda environment that supports all milestones — from data encoding (M1) through Dyna integration (M4-M6). Every script and notebook in this project must run inside this one environment.

### Background: Existing Environment

HIL-SERL's README specifies a conda environment called `hilserl` with Python 3.10. The project has two pip-installable packages:

| Package | Location | Key Dependencies |
|---------|----------|-----------------|
| `serl_launcher` | `serl_launcher/setup.py` | agentlace, zmq, opencv-python, lz4 |
| `serl_robot_infra` | `serl_robot_infra/setup.py` | pyrealsense2, pyspacemouse, flask, scipy, gymnasium |

Additional dependencies are in `serl_launcher/requirements.txt`:
```
flax>=0.8.0, optax>=0.1.5, chex>=0.1.85, distrax>=0.1.2,
gymnasium==0.29.1, scipy==1.11.4, tensorflow>=2.15.0,
tensorflow_probability>=0.23.0, wandb>=0.12.14, matplotlib, ...
```

**Important**: The environment requires JAX with CUDA support. The project pins `jax[cuda12_pip]==0.4.35`.

On this machine, the `hilserl` conda env does not exist yet. We will create it from scratch and document the exact setup so it's reproducible.

### Tasks

#### M0.1: Create the conda environment

Create a conda environment definition file at `environment.yaml` in the project root:

```yaml
# environment.yaml
# Conda environment for HIL-SERL latent dynamics simulator
# Usage: conda env create -f environment.yaml
#        conda activate hilserl
name: hilserl
channels:
  - defaults
  - conda-forge
dependencies:
  - python=3.10
  - pip
  - pip:
    # --- JAX with CUDA (must be installed first) ---
    - "jax[cuda12_pip]==0.4.35"

    # --- Core RL / neural network stack ---
    - "flax>=0.8.0"
    - "optax>=0.1.5"
    - "chex>=0.1.85"
    - "distrax>=0.1.2"
    - "ml_collections>=0.1.0"

    # --- Environment ---
    - "gymnasium==0.29.1"

    # --- Data / math ---
    - "numpy>=1.24.3"
    - "scipy==1.11.4"
    - "scikit-learn>=1.3.0"         # NEW: PCA for latent feature reduction (M1)

    # --- Vision ---
    - "opencv-python"
    - "imageio>=2.31.1"
    - "moviepy>=1.0.3"

    # --- Logging / experiment tracking ---
    - "wandb>=0.12.14"
    - "matplotlib"
    - "tqdm>=4.60.0"

    # --- TensorFlow (used by existing reward classifier) ---
    - "tensorflow>=2.15.0"
    - "tensorflow_probability>=0.23.0"
    - "tf-keras"

    # --- Misc ---
    - "absl-py>=0.12.0"
    - "einops>=0.6.1"
    - "pynput"
    - "natsort"
    - "pre-commit==3.3.3"
    - "lz4"
    - "zmq"

    # --- HIL-SERL packages (editable installs, done in M0.2) ---
    # serl_launcher and serl_robot_infra are installed separately via pip install -e
```

#### M0.2: Install local packages in editable mode

After creating the conda env, install the two local packages so that imports like `from serl_launcher.vision.resnet_v1 import ...` work:

```bash
conda activate hilserl

# Install serl_launcher (core RL library)
cd serl_launcher && pip install -e . && cd ..

# Install serl_robot_infra (robot interface)
# Note: this requires pyrealsense2, pyspacemouse, hidapi which may fail
# on machines without USB hardware. Install with --no-deps if needed
# for development/simulation-only work:
cd serl_robot_infra && pip install -e . && cd ..
# OR, if no robot hardware available:
# cd serl_robot_infra && pip install --no-deps -e . && cd ..
```

**On machines without robot hardware** (e.g., a GPU training server without a Franka connected): `serl_robot_infra` has dependencies on `pyrealsense2` (Intel RealSense SDK) and `pyspacemouse` (HID device access) that will fail to install without the physical devices. Use `--no-deps` for these cases — the dynamics model training (M1-M3) does not require robot hardware.

#### M0.3: Verify the environment

Run these verification checks after setup. All must pass before proceeding to M1.

```bash
conda activate hilserl

# 1. Verify Python version
python --version  # Should be 3.10.x

# 2. Verify JAX sees GPU
python -c "import jax; print(jax.devices())"
# Should show: [CudaDevice(id=0)] or similar
# If it shows [CpuDevice(id=0)], JAX CUDA is not installed correctly

# 3. Verify Flax
python -c "import flax.linen as nn; print('Flax OK')"

# 4. Verify serl_launcher imports
python -c "from serl_launcher.vision.resnet_v1 import resnetv1_configs; print('ResNet configs:', list(resnetv1_configs.keys()))"
# Should show: ['resnetv1-10', 'resnetv1-10-frozen']

# 5. Verify serl_launcher agent imports
python -c "from serl_launcher.agents.continuous.sac import SACAgent; print('SAC OK')"

# 6. Verify scikit-learn (new dependency for M1)
python -c "from sklearn.decomposition import PCA; print('PCA OK')"

# 7. Verify demo data is accessible
python -c "import pickle; d=pickle.load(open('data/ram_insertion2_20_demos_2026-03-12_11-17-42.pkl','rb')); print(f'{len(d)} transitions loaded')"
# Should show: 1559 transitions loaded

# 8. Verify ResNet-10 pretrained weights download
python -c "from serl_launcher.utils.train_utils import load_resnet10_params; print('Weight loader OK')"
```

#### M0.4: Document environment for collaborators

Add a setup section to the project README or a `SETUP.md` with:
- Exact conda/pip commands
- GPU/CUDA requirements (CUDA 12.x for `jax[cuda12_pip]`)
- Which steps to skip on hardware-less machines
- How to verify the installation

### Environment Rules (for all milestones)

1. **All code runs inside `hilserl`**. Never install packages outside this env. Never use `pip install` without `conda activate hilserl` first.
2. **New dependencies go in `environment.yaml`**. If a milestone needs a new package, add it to `environment.yaml` and document why. Then run `pip install <package>` in the existing env (no need to recreate from scratch).
3. **Pin critical versions**. JAX, Flax, and Gymnasium versions are pinned because the SAC agent code depends on specific APIs. Do not upgrade these without testing the full pipeline.
4. **No Docker for now**. Conda is sufficient. Docker can be added later if we need to deploy to cloud training or share with external collaborators.
5. **GPU is required** for M1+ (ResNet encoding, dynamics model training, SAC training). CPU-only will work for development/debugging but will be very slow.

### Deliverables

- [ ] `environment.yaml` at project root
- [ ] All verification checks in M0.3 passing
- [ ] Documented setup instructions for collaborators

---

## Milestone 1: Latent Dataset Extraction

**Goal**: Convert the raw demo data (images + proprio + actions) into a dataset of transitions in the SAC agent's representation space.

### Background

The SAC agent never sees raw pixels. Images pass through a frozen pretrained ResNet-10 encoder that outputs a 256-dim feature vector per camera. The encoder architecture is:

```
Input: (128, 128, 3) uint8
  → Normalize (ImageNet mean/std)
  → Conv7x7(64, stride=2) → GroupNorm → ReLU → MaxPool3x3(stride=2)
  → ResNet stages 1-4 (1 block each, filters: 64→128→256→512)
  → SpatialLearnedEmbeddings (8 spatial blocks)
  → Dropout(0.1)
  → Dense(256) → LayerNorm → tanh
  → Output: (256,) float
```

**Important**: The frozen ResNet backbone (`resnetv1-10-frozen`) outputs pre-pooling features via `jax.lax.stop_gradient`. The `PreTrainedResNetEncoder` wrapper then applies `SpatialLearnedEmbeddings` + `Dense(256)` + `LayerNorm` + `tanh`. These pooling/bottleneck layers are **not frozen** — they are part of the SAC agent's parameters and are trained during SAC updates. This means:
- We cannot extract visual features independently of the SAC agent
- The features depend on the SAC agent's current pooling layer weights
- For M1, we'll use the **initialized** (but untrained) pooling layer weights, then update the latent dataset when the SAC agent's weights change (see M6)

Alternatively, a simpler approach: encode at the **pre-pooling level** (the frozen ResNet output), which is deterministic and agent-independent. The dynamics model then predicts transitions in this fixed feature space. The downside is higher dimensionality (the pre-pooling output is a spatial feature map, not a 256-dim vector).

**Decision**: Start with the simpler approach — use the frozen pre-pooling features and PCA them down to a manageable dimension. This avoids coupling the dynamics model to SAC's trained weights.

### Tasks

#### M1.1: Understand the encoder pipeline

Read these files to trace the full encoding path:

| File | What to look for |
|------|-----------------|
| `serl_launcher/serl_launcher/vision/resnet_v1.py:382-390` | `resnetv1_configs` dict — defines `resnetv1-10-frozen` (with `pre_pooling=True`) |
| `serl_launcher/serl_launcher/vision/resnet_v1.py:327-379` | `PreTrainedResNetEncoder` class — wraps frozen backbone + pooling + bottleneck |
| `serl_launcher/serl_launcher/agents/continuous/sac.py:433-512` | `create_pixels()` — how encoders are created for SAC agent |
| `serl_launcher/serl_launcher/utils/train_utils.py:103-164` | `load_resnet10_params()` — how pretrained weights are loaded into the agent |

**Action**: Document the exact tensor shapes at each stage of the encoder. Determine the pre-pooling output shape (should be `(2, 2, 512)` = 2048 floats per camera after the 4 ResNet stages with input 128x128).

#### M1.2: Write the encoding script

Create `serl_launcher/serl_launcher/data/encode_demos.py`:

```python
"""
Encode demo transitions from raw images to ResNet-10 latent features.

Usage:
    python -m serl_launcher.data.encode_demos \
        --demo_path data/ram_insertion2_20_demos_2026-03-12_11-17-42.pkl \
        --output_path data/ram_insertion2_20_demos_encoded.pkl \
        --feature_dim 256
"""
```

The script must:

1. **Load pretrained ResNet-10 weights** using the same mechanism as `load_resnet10_params()`. Weights are downloaded from GitHub releases to `~/.serl/resnet10_params.pkl`.

2. **Instantiate the frozen encoder**:
   ```python
   from serl_launcher.vision.resnet_v1 import resnetv1_configs

   frozen_encoder = resnetv1_configs["resnetv1-10-frozen"](
       pre_pooling=True,
       name="pretrained_encoder",
   )
   ```

3. **Encode all images** in the demo pickle. The demo data format (from `data/ram_insertion2_20_demos_*.pkl`) is:
   ```
   List of 1559 dicts, each with:
     observations:
       state:   (1, 19) float32
       wrist_1: (1, 128, 128, 3) uint8
       wrist_2: (1, 128, 128, 3) uint8
     next_observations: (same structure)
     actions: (6,) float64
     rewards: int (0 or 1)
     masks: float (1.0)
     dones: bool
   ```

4. **Apply dimensionality reduction** (PCA or the SpatialLearnedEmbeddings from a randomly initialized encoder) to bring the pre-pooling features down to `feature_dim` per camera.

5. **Save the encoded dataset** as a pickle with structure:
   ```python
   {
       "z_t": np.ndarray,         # (N, feature_dim * num_cameras)
       "s_t": np.ndarray,         # (N, 19)
       "a_t": np.ndarray,         # (N, 6)
       "z_next": np.ndarray,      # (N, feature_dim * num_cameras)
       "s_next": np.ndarray,      # (N, 19)
       "rewards": np.ndarray,     # (N,)
       "dones": np.ndarray,       # (N,)
       "episode_starts": list,    # indices where episodes begin
       "pca_model": object,       # fitted PCA (if used), for encoding future data
       "feature_dim": int,
       "num_cameras": int,
   }
   ```

6. **Compute and log dataset statistics**: mean/std of each feature dimension, action ranges, reward distribution, episode count/lengths.

#### M1.3: Validate the encoding

- Verify that nearby timesteps within an episode have nearby latent vectors (cosine similarity > 0.95)
- Verify that different episodes have distinguishable start states
- Plot t-SNE or PCA of the latent states colored by episode progress (timestep / episode_length) — should show a smooth trajectory structure
- Verify reward=1 states cluster together in latent space

### Deliverables

- [ ] `serl_launcher/serl_launcher/data/encode_demos.py` — encoding script
- [ ] Encoded dataset pickle file
- [ ] Validation notebook or script with visualizations
- [ ] Documented tensor shapes at each encoder stage

---

## Milestone 2: Dynamics Model Training

**Goal**: Train an MLP that predicts `(z_{t+1}, s_{t+1}, reward)` given `(z_t, s_t, a_t)`.

### Architecture

See [design doc Section 2.2](../learned_simulator_design_v2.md#22-dynamics-model) for the full architecture. Summary:

```
Input: concat(z_t, s_t, a_t)  →  (feature_dim*2 + 19 + 6) dims
  → Dense(512) → ReLU → LayerNorm
  → Dense(512) → ReLU → LayerNorm
  → Dense(512) → ReLU
  → Three output heads:
      dz = Dense(feature_dim*2)    → z_next = z_t + dz   (residual)
      ds = Dense(19)               → s_next = s_t + ds    (residual)
      r_logit = Dense(1)           → reward logit
```

Key design choice: **residual prediction**. The model predicts the *change* (delta) in state, not the absolute next state. This is easier to learn because consecutive states at 10-30Hz are very similar — the delta is small and smooth.

### Tasks

#### M2.1: Implement the dynamics model

Create `serl_launcher/serl_launcher/networks/dynamics_model.py`:

- Implement `LatentDynamicsModel(nn.Module)` in Flax, following the architecture above
- The model must use the same Flax conventions as existing networks in the codebase. Reference: `serl_launcher/serl_launcher/networks/actor_critic_nets.py` for style.
- Use `@nn.compact` (same pattern as existing codebase)
- Hyperparameters to expose: `hidden_dims` (list), `visual_feature_dim` (int), `proprio_dim` (int), `action_dim` (int)

#### M2.2: Implement the training loop

Create `serl_launcher/serl_launcher/training/train_dynamics.py`:

```python
"""
Train the latent dynamics model on encoded demo data.

Usage:
    python -m serl_launcher.training.train_dynamics \
        --encoded_data_path data/ram_insertion2_20_demos_encoded.pkl \
        --output_dir dynamics_ckpt/ \
        --num_epochs 500 \
        --batch_size 128 \
        --learning_rate 3e-4 \
        --val_split 0.2
"""
```

The training loop:

1. **Load encoded dataset** from M1.
2. **Normalize inputs/outputs**: Compute per-feature mean/std from training set. Normalize z, s, a to zero-mean unit-variance. Save the normalization stats with the checkpoint (needed at inference time).
3. **Split** into 80% train / 20% validation (split by episodes, not transitions, to avoid data leakage — consecutive transitions from the same episode should not appear in both splits).
4. **Training loop**:
   - Optimizer: Adam with learning rate 3e-4 (same as SAC uses)
   - Loss: `MSE(z_next_pred, z_next_true) + MSE(s_next_pred, s_next_true) + BCE(r_logit, r_true)`
   - Weight the BCE loss higher (e.g., 10x) since reward=1 is rare
   - Add small Gaussian noise to inputs during training (σ=0.01 for z, σ=0.001 for s) for regularization
   - Use `@jax.jit` on the training step for speed
5. **Validation**: Every 10 epochs, compute validation loss. Also compute:
   - Per-dimension MSE for z and s (identify which features are hardest to predict)
   - Reward classification accuracy (precision/recall, not just accuracy, since classes are imbalanced)
6. **Multi-step rollout validation**: Take 5 held-out episodes. From each episode's start state, roll out the dynamics model with the actual demo actions for the full episode. Measure the divergence (MSE) from the true latent trajectory at each timestep. This reveals how fast errors compound.
7. **Save**: Model params, normalization stats, training config, validation metrics.

#### M2.3: Evaluate and iterate

- If multi-step rollout diverges badly after 3-5 steps: this is expected and acceptable for Dyna-1 (single-step imagination). Proceed.
- If single-step prediction MSE is high: try increasing model capacity (wider/deeper MLP), adding more noise augmentation, or reducing feature dimensionality.
- If reward prediction is poor: separate it into its own classifier (see [design doc Section 3.2](../learned_simulator_design_v2.md#32-reward-prediction-accuracy)).

### Deliverables

- [ ] `serl_launcher/serl_launcher/networks/dynamics_model.py` — Flax model definition
- [ ] `serl_launcher/serl_launcher/training/train_dynamics.py` — training script
- [ ] Trained dynamics model checkpoint in `dynamics_ckpt/`
- [ ] Validation metrics: single-step MSE, multi-step rollout divergence plot, reward precision/recall

---

## Milestone 3: Simulated Environment

**Goal**: Wrap the dynamics model as a Gymnasium-compatible environment that SAC can interact with directly.

### Tasks

#### M3.1: Implement the sim env

Create `serl_launcher/serl_launcher/envs/latent_sim_env.py`:

See [design doc Section 2.4](../learned_simulator_design_v2.md#24-simulated-environment) for the full class. Key implementation details:

1. **Observation space**: Must match the format SAC expects after encoding. In the real pipeline, the observation is:
   ```python
   {
       'state': (obs_horizon, 19),      # stacked proprio
       'wrist_1': (obs_horizon, 128, 128, 3),  # stacked images
       'wrist_2': (obs_horizon, 128, 128, 3),
   }
   ```
   In the sim env, we need to output either:
   - **(Option A)** The same format with dummy images (zeros), and a flag telling the SAC encoder to use pre-computed features instead. This requires modifying the encoder.
   - **(Option B)** A latent-space observation format `{'state': (1, 19), 'wrist_1_features': (1, feat_dim), 'wrist_2_features': (1, feat_dim)}` and modify the SAC agent to accept pre-encoded features when available.

   **Choose Option B** — it's cleaner and avoids allocating dummy image arrays.

2. **Reset**: Sample a starting state from the demo data. Add small Gaussian noise for diversity:
   - z noise: `N(0, 0.01)` — small perturbation in visual feature space
   - s noise: only on tcp_pose dimensions (first 6 of 19), matching the real env's `RANDOM_XY_RANGE=0.02` and `RANDOM_RZ_RANGE=0.05` from the task config (`examples/experiments/ram_insertion/config.py:44-46`)

3. **Step**: Apply the dynamics model. Clip the action to [-1, 1] (same as real env). Check reward from the dynamics model's reward head. Episode ends on reward=1 or step count >= `MAX_EPISODE_LENGTH` (100, from `config.py:49`).

4. **Observation horizon**: The real env uses `ChunkingWrapper` with `obs_horizon=1` for RAM insertion (`config.py:114`). For the sim env, obs_horizon=1 means we just pass the current state — no stacking logic needed.

#### M3.2: Test standalone sim training

Write a test script that:
1. Creates a `LatentSimEnv` with the trained dynamics model
2. Creates a SAC agent (modified to accept pre-encoded observations)
3. Trains SAC purely in the sim env for 10K steps
4. Logs the imagined episode returns and success rate

**What to check**:
- SAC converges to *some* policy (returns increase over time)
- The policy exploits the dynamics model's inaccuracies if left unconstrained — this is expected and motivates the ensemble filtering in M5

### Deliverables

- [ ] `serl_launcher/serl_launcher/envs/latent_sim_env.py` — Gymnasium-wrapped sim env
- [ ] Modifications to SAC agent to accept pre-encoded features (minimal change)
- [ ] Standalone sim training test script
- [ ] Training curves from pure-sim SAC run

---

## Milestone 4: Dyna Integration

**Goal**: Add imagined transitions as a third data source in the HIL-SERL learner loop.

### Background: Current Learner Loop

The learner loop is in `examples/train_rlpd.py:314-338`. Currently:

```python
for step in range(max_steps):
    # CTA ratio: (cta_ratio - 1) critic-only updates, then 1 full update
    for critic_step in range(config.cta_ratio - 1):
        batch = next(replay_iterator)       # batch_size//2 from online buffer
        demo_batch = next(demo_iterator)     # batch_size//2 from demo buffer
        batch = concat_batches(batch, demo_batch, axis=0)  # full batch
        agent, critics_info = agent.update(batch, networks_to_update={"critic"})

    batch = next(replay_iterator)
    demo_batch = next(demo_iterator)
    batch = concat_batches(batch, demo_batch, axis=0)
    agent, update_info = agent.update(batch, networks_to_update={"critic", "actor", "temperature"})
```

The `concat_batches` function (`serl_launcher/serl_launcher/utils/train_utils.py:50-65`) recursively concatenates nested dicts of arrays along the batch axis.

### Tasks

#### M4.1: Create the imagined buffer and rollout generator

Add to the learner process:

1. **Imagined replay buffer**: Same class as the existing `ReplayBufferDataStore` (`serl_launcher/serl_launcher/data/data_store.py:14`), but initialized with the latent observation space (features instead of images). Capacity: 50K transitions (imagined data is cheap to generate and can be refreshed).

2. **Rollout generator**: A function that runs the current SAC policy in the `LatentSimEnv` and inserts transitions into the imagined buffer. Runs asynchronously or in a batch between learner updates.

```python
def generate_imagined_rollouts(agent, sim_env, imagined_buffer, num_episodes=10, max_steps=20):
    """Generate imagined episodes and insert into buffer.

    Args:
        max_steps: Keep short (1-20) to limit compounding model error.
                   Even max_steps=1 (Dyna-1) is valuable.
    """
    for _ in range(num_episodes):
        obs = sim_env.reset()
        for t in range(max_steps):
            action = agent.sample_actions(obs)
            next_obs, reward, done, truncated, info = sim_env.step(action)
            imagined_buffer.insert({
                'observations': obs,
                'actions': action,
                'next_observations': next_obs,
                'rewards': reward,
                'masks': 1.0 - done,
                'dones': done,
            })
            if done:
                break
            obs = next_obs
```

#### M4.2: Modify the learner loop

Modify `examples/train_rlpd.py` to add the imagined buffer. The change is small:

```python
# NEW: Create imagined buffer and iterator
imagined_buffer = ReplayBufferDataStore(
    observation_space=latent_observation_space,  # features, not images
    action_space=env.action_space,
    capacity=50000,
)
imagined_iterator = imagined_buffer.get_iterator(
    sample_args={"batch_size": config.batch_size // 3, "pack_obs_and_next_obs": True},
    device=sharding.replicate(),
)

# NEW: Adjust real and demo batch sizes to 1/3 each
replay_iterator = replay_buffer.get_iterator(
    sample_args={"batch_size": config.batch_size // 3, ...},
    ...
)
demo_iterator = demo_buffer.get_iterator(
    sample_args={"batch_size": config.batch_size // 3, ...},
    ...
)

# In the training loop:
for step in range(max_steps):
    # Periodically generate imagined rollouts
    if step % imagined_rollout_interval == 0:
        generate_imagined_rollouts(agent, sim_env, imagined_buffer, ...)

    # Training step (same structure, now 3-way concat)
    batch = next(replay_iterator)
    demo_batch = next(demo_iterator)
    imagined_batch = next(imagined_iterator)
    batch = concat_batches(concat_batches(batch, demo_batch, axis=0),
                           imagined_batch, axis=0)
    agent, info = agent.update(batch, ...)
```

**Important**: `concat_batches` currently takes exactly 2 arguments. Either:
- Chain two calls: `concat_batches(concat_batches(a, b), c)`
- Or extend `concat_batches` to accept a list (minor refactor of `train_utils.py:50-65`)

#### M4.3: Handle the observation format mismatch

Real/demo transitions have raw images in observations. Imagined transitions have pre-encoded features. They cannot be concatenated directly because the arrays have different shapes.

**Solution**: Before concatenation, encode the real/demo images through the frozen ResNet to produce features, so all three batches are in the same latent format. This means the SAC agent must be modified to accept pre-encoded features:

1. In the `EncodingWrapper` (used by SAC's actor/critic), add a check: if the observation already contains `*_features` keys instead of image keys, skip the ResNet encoder and use the features directly.
2. Alternatively, keep the SAC encoder unchanged and encode real/demo images on-the-fly during batch preparation (adds some compute but requires zero changes to SAC).

**Choose the on-the-fly approach** for M4 (simpler). Optimize later if it's a bottleneck.

#### M4.4: Test end-to-end

1. Run the full Dyna loop with a **fake real env** (using the existing `fake_env=True` path in `config.py:102-103`) to verify the plumbing works
2. Verify that training loss decreases and the learner doesn't crash
3. Compare learning curves: SAC with Dyna (real + demo + imagined) vs SAC without Dyna (real + demo only)

### Configuration

Add these to `DefaultTrainingConfig` (`examples/experiments/config.py`):

```python
# Dyna / latent simulator settings
use_dyna: bool = False                    # enable/disable imagined rollouts
dynamics_model_path: str = ""             # path to trained dynamics model checkpoint
imagined_batch_ratio: float = 0.33        # fraction of batch from imagined data
imagined_rollout_horizon: int = 5         # max steps per imagined episode
imagined_rollout_interval: int = 100      # generate new imagined data every N learner steps
imagined_buffer_capacity: int = 50000     # size of imagined replay buffer
```

### Deliverables

- [ ] Modified `examples/train_rlpd.py` with Dyna loop
- [ ] Imagined rollout generator function
- [ ] Observation format bridging (real images → features for concat)
- [ ] Config extensions in `examples/experiments/config.py`
- [ ] End-to-end test with fake env
- [ ] Learning curve comparison plot

---

## Milestone 5: Ensemble Uncertainty Filtering

**Goal**: Prevent the SAC agent from exploiting inaccuracies in the dynamics model by filtering out imagined transitions where the model is uncertain.

### Background

See [design doc Section 3.1](../learned_simulator_design_v2.md#31-distribution-shift-the-main-risk). When SAC explores in the sim, it visits states the dynamics model has never seen (out of the demo distribution). The model's predictions in these regions are unreliable and could teach the SAC critic incorrect value estimates, actively hurting real-world performance.

The solution: train K independent dynamics models (an **ensemble**) and measure their **disagreement**. High disagreement = high uncertainty = don't trust this prediction.

### Tasks

#### M5.1: Train an ensemble

Modify `train_dynamics.py` to train K=5 models:
- Each model uses a different random seed for weight initialization
- Each model is trained on a different **bootstrap sample** (sample N transitions with replacement from the full dataset — each model sees a slightly different dataset)
- All K models have the same architecture

Store all K sets of parameters in a single checkpoint.

#### M5.2: Implement uncertainty-filtered rollouts

Modify the rollout generator from M4.2:

```python
def generate_imagined_rollouts_with_uncertainty(
    agent, ensemble_dynamics, sim_env, imagined_buffer,
    num_episodes=10, max_steps=5, uncertainty_threshold=1.0
):
    for _ in range(num_episodes):
        obs = sim_env.reset()
        for t in range(max_steps):
            action = agent.sample_actions(obs)

            # Query all K models
            predictions = [model(obs.z, obs.s, action) for model in ensemble_dynamics]
            z_nexts = jnp.stack([p.z_next for p in predictions])

            # Measure disagreement
            uncertainty = jnp.std(z_nexts, axis=0).mean()

            if uncertainty > uncertainty_threshold:
                break  # Stop rollout — we've left the trustworthy region

            # Use the ensemble mean as the prediction
            z_next_mean = jnp.mean(z_nexts, axis=0)
            next_obs = sim_env.set_state(z_next_mean, ...)

            imagined_buffer.insert(...)
            obs = next_obs
```

**Note on `jax.vmap`**: Since all K models share the same architecture, use `jax.vmap` to run them in parallel on GPU rather than looping:

```python
# Stack all K param sets: params_stack[k] = params for model k
# vmap over the param axis:
batched_predict = jax.vmap(model.apply, in_axes=(0, None, None, None))
all_z_nexts = batched_predict(params_stack, z_t, s_t, a_t)  # (K, feature_dim)
```

This is one of JAX's key advantages over PyTorch — vectorizing across model instances is a single line.

#### M5.3: Tune the uncertainty threshold

- Start with a high threshold (accept everything) and gradually lower it
- Plot: number of accepted transitions vs threshold
- Plot: SAC learning curve for different threshold values
- The optimal threshold balances data quantity (more imagined transitions = faster learning) vs data quality (fewer bad transitions = more stable learning)

### Deliverables

- [ ] Modified `train_dynamics.py` supporting ensemble training
- [ ] Uncertainty-filtered rollout generator
- [ ] `jax.vmap`-based ensemble inference
- [ ] Threshold tuning analysis

---

## Milestone 6: Online Co-Learning

**Goal**: Retrain the dynamics model periodically as real-world data accumulates during training, improving the simulator's accuracy in regions the policy actually visits.

### Background

See [design doc Section 4](../learned_simulator_design_v2.md#4-online-co-learning-the-full-loop) for the full co-learning loop diagram.

At the start of training, the dynamics model only knows demo states. As the real actor collects new transitions (including failures and human corrections), these are added to the online buffer. Periodically retraining the dynamics model on demo + online data makes the simulator more accurate for the states the current policy visits, which in turn makes the imagined transitions more useful for SAC.

### Tasks

#### M6.1: Implement periodic retraining

Add a retraining hook to the learner loop:

```python
# In train_rlpd.py, inside the main training loop:
if step % dynamics_retrain_interval == 0 and len(replay_buffer) > min_retrain_data:
    # 1. Encode recent real transitions through frozen ResNet
    recent_transitions = replay_buffer.get_all()
    encoded_recent = encode_transitions(recent_transitions, frozen_encoder)

    # 2. Merge with encoded demo data
    full_dataset = merge(encoded_demos, encoded_recent)

    # 3. Retrain dynamics model (warm-start from current params)
    dynamics_params = retrain_dynamics(dynamics_model, full_dataset,
                                       init_params=current_dynamics_params,
                                       num_epochs=50)  # fewer epochs since warm-starting

    # 4. Update the sim env and ensemble
    sim_env.update_dynamics(dynamics_params)

    # 5. Clear the imagined buffer (old predictions are stale)
    imagined_buffer.clear()
```

**Encoding real transitions on-the-fly**: This requires running the frozen ResNet on the images in the online buffer. This is a GPU operation but is fast for a batch of images. Schedule it during a natural pause (e.g., while waiting for the actor to send new data).

#### M6.2: Handle the encoding cost

Encoding all images in the growing online buffer through ResNet every retraining cycle is wasteful. Instead:
- Maintain a **parallel encoded buffer** that stores latent features alongside the raw online buffer
- When a new transition arrives from the actor, encode its images immediately and store both raw and encoded versions
- The retraining step then reads directly from the encoded buffer

#### M6.3: Configure retraining frequency

Add to `DefaultTrainingConfig`:

```python
dynamics_retrain_interval: int = 5000    # retrain every N learner steps
dynamics_retrain_min_data: int = 500     # minimum online transitions before first retrain
dynamics_retrain_epochs: int = 50        # epochs per retrain (warm-start)
```

Retraining should be infrequent enough that it doesn't slow down the learner, but frequent enough to keep the dynamics model current. 5000 steps is a reasonable starting point (the full training typically runs for 20K-50K steps).

### Deliverables

- [ ] Periodic dynamics model retraining in the learner loop
- [ ] Parallel encoded buffer for efficient retraining
- [ ] Configurable retraining schedule
- [ ] Analysis: dynamics model validation loss over time (should decrease as more real data arrives)

---

## File Inventory

New files to create:

```
serl_launcher/serl_launcher/
├── data/
│   └── encode_demos.py           # M1: Demo encoding script
├── networks/
│   └── dynamics_model.py         # M2: Flax dynamics MLP
├── training/
│   └── train_dynamics.py         # M2: Dynamics model training
└── envs/
    └── latent_sim_env.py         # M3: Gymnasium sim env

examples/
└── train_rlpd.py                 # M4: Modified learner loop (edit existing)

examples/experiments/
└── config.py                     # M4: Extended config (edit existing)
```

Files to modify:

```
serl_launcher/serl_launcher/utils/train_utils.py    # M4: extend concat_batches (optional)
```

---

## Testing Strategy

| Milestone | Test | Pass Criteria |
|-----------|------|---------------|
| M1 | Cosine similarity of adjacent timestep features | > 0.95 |
| M1 | Reward=1 states cluster in feature space | Visual check via t-SNE |
| M2 | Single-step validation MSE | < 0.01 (normalized) |
| M2 | Multi-step (5-step) rollout MSE | < 0.1 (normalized) |
| M2 | Reward classification precision | > 0.8 |
| M3 | Pure-sim SAC training converges | Episode returns increase over 10K steps |
| M4 | Dyna SAC matches or beats baseline | Learning curve comparison on fake env |
| M5 | Ensemble uncertainty correlates with prediction error | Rank correlation > 0.5 |
| M6 | Dynamics model loss decreases after retraining | Val loss drops after each retrain cycle |

---

## Dependencies

All dependencies are managed through the `hilserl` conda environment defined in `environment.yaml` (see [Milestone 0](#milestone-0-environment-setup) for the full specification and setup instructions). Every script in this project must be run with `conda activate hilserl`.

Key packages and their roles:

| Package | Version | Used In | Role |
|---------|---------|---------|------|
| `jax[cuda12_pip]` | 0.4.35 | All milestones | GPU-accelerated array computation, `jit`, `vmap`, `grad` |
| `flax` | >=0.8.0 | M2, M3, M4 | Neural network definitions (`nn.Module`, `nn.Dense`, `@nn.compact`) |
| `optax` | >=0.1.5 | M2 | Optimizers (Adam) and loss functions (BCE) |
| `gymnasium` | 0.29.1 | M3 | Environment interface (`gym.Env`, `reset`, `step`) |
| `scikit-learn` | >=1.3.0 | M1 | PCA for latent feature dimensionality reduction |
| `numpy` | >=1.24.3 | All milestones | Data arrays |
| `matplotlib` | any | M1, M2, M5 | Validation plots (t-SNE, loss curves, rollout divergence) |
| `wandb` | >=0.12.14 | M4, M6 | Experiment tracking for Dyna training runs |
| `serl_launcher` | local editable | All milestones | SAC agent, ResNet encoder, replay buffer, reward classifier |
| `serl_robot_infra` | local editable | M4, M6 (real robot only) | Franka env, camera wrappers (not needed for sim-only work) |

---

## Risk Log

| Risk | Milestone | Mitigation | Status |
|------|-----------|------------|--------|
| Pre-pooling ResNet features too high-dimensional | M1 | Use PCA to reduce; or use randomly initialized pooling layers | Open |
| Dynamics model doesn't generalize beyond demos | M2, M5 | Ensemble uncertainty filtering; short rollout horizons (Dyna-1) | Open |
| Observation format mismatch (images vs features) in concat | M4 | On-the-fly encoding of real batches before concat | Open |
| Retraining dynamics model is too slow | M6 | Warm-start from current params; limit epochs; retrain infrequently | Open |
| Imagined transitions hurt SAC performance | M4, M5 | Tune imagined batch ratio; use uncertainty filtering; disable Dyna as fallback | Open |
