# Implementation Plan: Latent Dynamics Simulator v3

**Version**: 3.0
**Date**: 2026-03-25
**Design Reference**: [`docs/learned_simulator_design_v3.md`](../learned_simulator_design_v3.md)
**Previous Plan**: [`docs/implementation_plans/latent_dynamics_simulator_v1.md`](latent_dynamics_simulator_v1.md) (for v2 design)

---

## Overview

This plan implements a latent dynamics simulator that serves as a **drop-in simulated environment** for the HIL-SERL SAC training pipeline. The dynamics model predicts physics only — `(z_next, s_next)` from `(z_t, s_t, a_t)` — with no reward prediction. Reward comes from the existing pre-trained reward classifier, reused unchanged. An **Environment Router** handles seamless switching between sim and real environments.

**Two implementation plans** are developed in parallel:
- **Plan B (Image Lookup)**: Zero SAC changes. Sim env returns real demo images via nearest-neighbor lookup. Implement first.
- **Plan A (Latent Passthrough)**: Minimal SAC pipeline change (~5 lines). Sim env outputs pre-pool ResNet features directly. More efficient. Implement if Plan B is insufficient.

See the [design doc](../learned_simulator_design_v3.md) for the full rationale:
- Section 1.5 ("Feature Space Mismatch") — critical pitfall with PCA vs SAC encoder spaces
- Section 3 ("Architecture Details") — dynamics model, image lookup, sim env, router
- Section 5 ("Plan Comparison") — side-by-side comparison of both plans

---

## Status of Previous Implementation (v2)

The v1 implementation plan (based on v2 design) completed Milestones 0-2. Here is the status of all existing artifacts:

| Artifact | Path | Status | v3 Action |
|----------|------|--------|-----------|
| Environment (`hilserl` conda) | system | **Complete** | Keep |
| `encode_demos.py` | `serl_launcher/.../data/encode_demos.py` | **Complete** | Keep unchanged |
| `dynamics_model.py` | `serl_launcher/.../networks/dynamics_model.py` | **Complete** (v2: 3 output heads) | **Modify**: remove reward head |
| `train_dynamics.py` | `serl_launcher/.../training/train_dynamics.py` | **Complete** (v2: trains reward head) | **Modify**: remove reward loss |
| Encoded data (dim=256) | `data/ram_insertion2_20_demos_encoded.pkl` | **Complete** (40MB, 1559 transitions) | Keep |
| Encoded data (dim=32) | `data/ram_insertion2_20_demos_encoded_dim32.pkl` | **Complete** (5MB) | Keep |
| Raw demo data | `data/ram_insertion2_20_demos_2026-03-12_11-17-42.pkl` | **Complete** (308MB) | Keep — **DO NOT DELETE** |
| Dynamics checkpoint (dim=256) | `dynamics_ckpt/dynamics_best.pkl` | **Complete** (v2 model) | Keep as baseline; retrain for v3 |
| Dynamics checkpoint (dim=32) | `dynamics_ckpt_dim32/dynamics_best.pkl` | **Complete** (v2 model) | Keep as baseline |
| `environment.yaml` | project root | **Complete** | Keep |
| Sim env (`latent_sim_env.py`) | — | **Not started** | New in v3 |
| Dyna integration | — | **Not started** | New in v3 |
| Ensemble uncertainty | — | **Not started** | New in v3 |

**Key v2→v3 changes**:
1. Dynamics model no longer predicts reward (remove `r_logit` head and reward loss)
2. Reward comes from existing classifier (Plan B: unchanged wrapper; Plan A: adapted wrapper)
3. Sim env returns observations compatible with the full SAC pipeline
4. Environment Router for sim↔real switching

---

## Milestones

| # | Milestone | Description | Dependencies | Plan |
|---|-----------|-------------|--------------|------|
| M1 | Update Dynamics Model | Remove reward head from model and training script; retrain | Existing artifacts | Both |
| M2 | Image Lookup Table | Build NN lookup mapping latent features → demo images | Encoded + raw data | B |
| M3 | Sim Env (Plan B) | Gymnasium env using dynamics model + image lookup | M1, M2 | B |
| M4 | Environment Router | Wrapper that switches between sim and real envs | M3 | Both |
| M5 | Reward Integration | Wire existing reward classifier wrapper onto sim env | M3, M4 | B |
| M6 | End-to-End Test (Plan B) | SAC trains in sim via router; validate full pipeline | M1-M5 | B |
| M7 | Sim Env (Plan A) | Sim env outputting pre-pool features; encoder auto-detect | M1 | A |
| M8 | End-to-End Test (Plan A) | SAC trains in sim with latent passthrough; compare to Plan B | M7 | A |
| M9 | Dyna Integration | Add sim actor alongside real actor for co-training | M6 or M8 | Both |
| M10 | Ensemble Uncertainty | Train model ensemble; filter imagined rollouts by disagreement | M9 | Both |

---

## Milestone 1: Update Dynamics Model (Physics Only)

**Goal**: Modify the existing dynamics model and training script to predict `(z_next, s_next)` only — no reward head. Retrain and validate.

**Why**: See [design doc Section 2.1](../learned_simulator_design_v3.md#21-dynamics-model-physics-only). The dynamics model is a pure environment simulator. Reward prediction was unreliable (20/1559 positive examples) and is now handled by the existing reward classifier.

### M1.1: Modify `dynamics_model.py`

**File**: `serl_launcher/serl_launcher/networks/dynamics_model.py`

Current (v2) model returns 3 outputs:
```python
return z_next, s_next, r_logit
```

Change to 2 outputs:
```python
return z_next, s_next
```

Specific changes:
1. Remove `r_logit = nn.Dense(1, kernel_init=default_init())(x)` (line 80)
2. Update return to `return z_next, s_next` (line 86)
3. Update return type annotation from `Tuple[ndarray, ndarray, ndarray]` to `Tuple[ndarray, ndarray]`
4. Update docstring to remove reward references
5. Update module docstring at top of file

**Do NOT change**: hidden dims, residual prediction, dropout, LayerNorm — these are architecture choices validated in v2.

### M1.2: Modify `train_dynamics.py`

**File**: `serl_launcher/serl_launcher/training/train_dynamics.py`

Changes:
1. **Remove reward loss** from `train_step()` and `eval_step()`:
   - Remove `r_logit` from model output unpacking
   - Remove `optax.sigmoid_binary_cross_entropy` reward BCE loss
   - Remove `FLAGS.reward_loss_weight` (line 40)
   - Total loss = `z_loss + s_loss` (no `r_loss`)
2. **Remove reward metrics** from validation logging:
   - Remove `r_accuracy`, `r_precision`, `r_recall` computation
   - Remove reward-related entries from `val_metrics` dict in checkpoint
3. **Remove `rewards` column** from `normalize_batch()` (line 135) — no longer needed
4. **Update multi-step rollout validation**: model returns `(z_next, s_next)` not `(z_next, s_next, r_logit)`
5. **Update docstring** and usage comment at top of file

### M1.3: Retrain the dynamics model

Run the updated training script on the existing encoded data:

```bash
conda activate hilserl

# Retrain with dim=256 features (primary)
python -m serl_launcher.training.train_dynamics \
    --encoded_data_path data/ram_insertion2_20_demos_encoded.pkl \
    --output_dir dynamics_ckpt_v3/ \
    --num_epochs 500 --batch_size 128 --learning_rate 3e-4

# Optionally retrain with dim=32 (lighter variant)
python -m serl_launcher.training.train_dynamics \
    --encoded_data_path data/ram_insertion2_20_demos_encoded_dim32.pkl \
    --output_dir dynamics_ckpt_v3_dim32/ \
    --num_epochs 500 --batch_size 128 --learning_rate 3e-4
```

**Keep old checkpoints** in `dynamics_ckpt/` and `dynamics_ckpt_dim32/` as v2 baselines for comparison.

### M1.4: Validate the retrained model

- Single-step validation MSE should be **equal or better** than v2 (removing the reward head frees capacity for state prediction)
- Multi-step (5-step) rollout MSE on held-out episodes
- Compare v2 vs v3 validation metrics

### Deliverables

- [ ] Modified `dynamics_model.py` — 2-output model (no reward)
- [ ] Modified `train_dynamics.py` — no reward loss or metrics
- [ ] New checkpoint in `dynamics_ckpt_v3/`
- [ ] Validation comparison: v2 vs v3 state prediction accuracy

---

## Milestone 2: Image Lookup Table (Plan B)

**Goal**: Build a nearest-neighbor index mapping latent feature vectors to real demo images.

**Why**: See [design doc Section 4.3](../learned_simulator_design_v3.md#43-image-lookup-table). Plan B's sim env needs to return real images so SAC's full encoder pipeline works unchanged.

### M2.1: Implement `ImageLookup` class

**Create**: `serl_launcher/serl_launcher/data/image_lookup.py`

```python
class ImageLookup:
    """Maps latent feature vectors to nearest real demo images."""

    def __init__(self, demo_path, encoded_path):
        """
        Args:
            demo_path: Path to raw demo pickle (with images).
            encoded_path: Path to encoded demo pickle (with z_t, z_next).
        """
        ...

    def lookup(self, z_query):
        """Find the demo image whose encoding is closest to z_query.

        Args:
            z_query: (z_dim,) latent feature vector.

        Returns:
            (wrist_1_image, wrist_2_image): each (128, 128, 3) uint8.
        """
        ...
```

Implementation details:
1. Load raw demo images from `data/ram_insertion2_20_demos_2026-03-12_11-17-42.pkl`
2. Load encoded features from `data/ram_insertion2_20_demos_encoded.pkl`
3. Build lookup library with **both** `z_t` and `z_next` entries (~3118 entries total)
4. Store corresponding raw images for each entry
5. Pre-normalize feature vectors for fast cosine similarity
6. `lookup()` computes cosine similarity and returns the best-matching images

**Memory estimate**: 3118 entries × 2 cameras × 128×128×3 bytes ≈ 300MB. Acceptable.

**Performance**: For 3118 vectors of dim 512, a brute-force cosine similarity takes <1ms. No need for FAISS or KD-trees unless we scale up.

### M2.2: Validate the lookup quality

Write a validation script or test:
1. For each demo transition `i`, predict `z_next` using the dynamics model, look up the image, compare to the actual `next_observations` image
2. Measure: average cosine similarity between `z_query` and the retrieved `z_library[best_idx]`
3. Measure: average pixel-level difference between retrieved images and true images
4. Visual inspection: show 10 random (query, retrieved, true) image triplets side by side

**Pass criteria**: Retrieved images are visually plausible for the predicted state. Cosine similarity > 0.95 for in-distribution queries.

### Deliverables

- [ ] `serl_launcher/serl_launcher/data/image_lookup.py` — ImageLookup class
- [ ] Validation results: cosine similarity stats, visual comparison

---

## Milestone 3: Simulated Environment — Plan B (Image Lookup)

**Goal**: Build a Gymnasium-compatible environment that uses the dynamics model for physics and the image lookup for observations, returning observations in the exact same format as the real environment.

**Why**: See [design doc Section 4.4](../learned_simulator_design_v3.md#44-sim-env-plan-b).

### M3.1: Implement `LatentSimEnvPlanB`

**Create**: `serl_launcher/serl_launcher/envs/latent_sim_env.py`

The sim env must:

1. **`reset()`**: Sample a starting state from demo episode starts (with small noise perturbation). Return observation dict: `{state: (1,19), wrist_1: (1,128,128,3), wrist_2: (1,128,128,3)}`

2. **`step(action)`**: Run dynamics model → get `(z_next, s_next)` → look up images → return `(obs, reward=0, done, truncated=False, info)`. **Reward is NOT computed here** — it will be computed by the reward classifier wrapper applied on top (see M5).

3. **Observation/action spaces**: Match the real environment exactly:
   ```python
   action_space = Box(low=-1, high=1, shape=(6,), dtype=float32)
   observation_space = Dict({
       'state': Box(shape=(1, 19), dtype=float32),
       'wrist_1': Box(low=0, high=255, shape=(1, 128, 128, 3), dtype=uint8),
       'wrist_2': Box(low=0, high=255, shape=(1, 128, 128, 3), dtype=uint8),
   })
   ```

4. **Episode termination**: `done = step_count >= max_steps`. Reward-based termination is handled by the reward classifier wrapper.

5. **Reset noise**: Match the real env's reset perturbation ranges. From `examples/experiments/ram_insertion/config.py`:
   - `RANDOM_XY_RANGE = 0.02` → apply noise to tcp_pose x,y dims (indices 0,1 in state)
   - `RANDOM_RZ_RANGE = 0.05` → apply noise to tcp_pose rotation (indices 3,4,5 in state)
   - Visual features: small Gaussian noise `N(0, 0.01)` in z-space

6. **Normalization**: The dynamics model expects normalized inputs and produces normalized outputs (see `dynamics_ckpt_v3/` checkpoint for `norm_stats`). The sim env must normalize before calling the model and denormalize after.

### M3.2: Unit test the sim env

Test script that:
1. Creates a `LatentSimEnvPlanB`
2. Calls `reset()` and verifies observation shapes and types
3. Calls `step(action)` with random actions for 50 steps
4. Verifies observations remain in valid ranges (state values reasonable, images are uint8 0-255)
5. Verifies dynamics model output doesn't diverge (z_t stays within demo distribution range)

### Deliverables

- [ ] `serl_launcher/serl_launcher/envs/latent_sim_env.py` — Plan B sim env
- [ ] `serl_launcher/serl_launcher/envs/__init__.py`
- [ ] Unit test passing

---

## Milestone 4: Environment Router

**Goal**: Build a Gymnasium wrapper that switches between sim and real environments, providing a single interface to the actor loop.

**Why**: See [design doc Section 3.4-3.5](../learned_simulator_design_v3.md#34-environment-router). SAC should never know whether it's interacting with sim or real. The router enables the pre-train→fine-tune lifecycle.

### M4.1: Implement `EnvironmentRouter`

**Create**: `serl_launcher/serl_launcher/envs/environment_router.py`

```python
class EnvironmentRouter(gym.Env):
    def __init__(self, sim_env, real_env=None, mode="sim"):
        ...
    def switch_to_real(self): ...
    def switch_to_sim(self): ...
    def reset(self, **kwargs): ...
    def step(self, action): ...
```

Key properties:
- `observation_space` and `action_space` delegate to the active env
- `switch_to_real()` / `switch_to_sim()` change mode
- When both envs have the same observation format (Plan B), switching is trivial
- For Plan A (different observation shapes), the router must handle the format difference — addressed in M7

### M4.2: Test the router

1. Create a sim env and a fake real env (using `config.get_environment(fake_env=True)` if available, or a simple mock)
2. Verify: `router.reset()` routes to the active env
3. Verify: `router.step()` routes to the active env
4. Verify: `router.switch_to_real()` / `switch_to_sim()` changes routing
5. Verify: observation format is consistent across switches (Plan B)

### Deliverables

- [ ] `serl_launcher/serl_launcher/envs/environment_router.py`
- [ ] Router test passing

---

## Milestone 5: Reward Integration (Plan B)

**Goal**: Wire the existing `MultiCameraBinaryRewardClassifierWrapper` onto the sim env so that reward is computed from the NN-lookup images — exactly as it's computed for the real env.

**Why**: See [design doc Section 6](../learned_simulator_design_v3.md#6-data-flow-comparison). The reward classifier receives real images from the NN lookup and works unchanged.

### M5.1: Apply the reward wrapper to the sim env

In the setup code (which will eventually live in a training script), apply the same wrapper chain:

```python
from serl_launcher.networks.reward_classifier import load_classifier_func
from franka_env.envs.wrappers import MultiCameraBinaryRewardClassifierWrapper

# Build sim env
sim_base = LatentSimEnvPlanB(dynamics_model, dynamics_params, image_lookup, encoded_data)

# Load existing reward classifier (same one used for real env)
classifier = load_classifier_func(
    key=jax.random.PRNGKey(0),
    sample=sim_base.observation_space.sample(),
    image_keys=["wrist_1", "wrist_2"],
    checkpoint_path="classifier_ckpt/",
)

def reward_func(obs):
    sigmoid = lambda x: 1 / (1 + jnp.exp(-x))
    return int(sigmoid(classifier(obs)) > 0.85 and obs['state'][0, 6] > 0.04)

# Wrap with reward classifier — SAME wrapper as real env
sim_env = MultiCameraBinaryRewardClassifierWrapper(sim_base, reward_func)
```

**The reward classifier wrapper is NOT modified.** It receives observations from the sim env (which contain real images from NN lookup) and computes reward normally.

### M5.2: Validate reward accuracy

1. For each demo transition where `reward=1`, look up the corresponding image via NN lookup, run the reward classifier on it, verify it also predicts `reward=1`
2. For transitions where `reward=0`, verify the classifier also predicts `reward=0`
3. Report: accuracy, precision, recall of the reward classifier on NN-lookup images vs ground truth

**Note**: If the reward classifier doesn't work on the NN-lookup images (e.g., the images are too different from the true state), this is a signal to consider Plan A instead.

### Deliverables

- [ ] Reward wrapper integration code (in a test script or notebook)
- [ ] Reward accuracy report on NN-lookup images

---

## Milestone 6: End-to-End Test — Plan B

**Goal**: Run the full SAC actor loop against the sim env via the router. Verify that SAC can train in sim without errors and with the correct data format.

### M6.1: Create a sim-only training script

**Create**: `examples/train_sim.py` (or a section in `train_rlpd.py` gated by a flag)

This script:
1. Builds the sim env (dynamics model + image lookup + reward wrapper)
2. Wraps it with the `EnvironmentRouter`
3. Creates a SAC agent (same as real training — `SACAgent.create_pixels(...)`)
4. Runs the actor loop: `agent.sample_actions(obs)` → `env.step(action)` → store transition → repeat
5. Runs the learner loop: sample from buffer → `agent.update(batch)`
6. Logs episode returns and success rate

**SAC creation**: Use the exact same `SACAgent.create_pixels()` call as in `train_rlpd.py`. The sim env returns observations in the same format, so no changes needed.

### M6.2: Validate

1. **Format check**: Transitions in the replay buffer have correct shapes (wrist_1: `(128,128,3)`, state: `(1,19)`, actions: `(6,)`, rewards: scalar, masks: scalar)
2. **SAC trains without errors**: The learner loop runs for 5K steps without crashes
3. **Learning signal**: Episode returns increase over training (even slowly — the sim is approximate)
4. **Sim→Real switch**: Switch the router to real mode mid-run (with fake env), verify training continues without errors

### M6.3: Performance baseline

- Measure: wall-clock time per sim step (dynamics model + NN lookup)
- Measure: wall-clock time per SAC update step
- Compare sim step time vs real robot step time (~30-100ms) — sim should be much faster

### Deliverables

- [ ] Sim-only training script
- [ ] Validation report: format correctness, training stability, learning curves
- [ ] Performance measurements

---

## Milestone 7: Sim Env — Plan A (Latent Passthrough)

**Goal**: Build an alternative sim env that outputs pre-pool ResNet features directly, bypassing the need for image lookup. Add auto-detection to `EncodingWrapper` so it skips ResNet for pre-encoded observations.

**Why**: See [design doc Section 3](../learned_simulator_design_v3.md#3-plan-a-latent-passthrough). Plan A is more efficient (no NN lookup, no redundant ResNet encoding) and eliminates the NN lookup approximation error.

**Implement only if**: Plan B (M6) shows that NN lookup approximation is insufficient (reward classifier fails, SAC doesn't learn, or sim step is too slow).

### M7.1: Re-encode demo data in pre-pool feature space

The existing `encode_demos.py` already extracts pre-pool features `(4,4,512)` before applying PCA. We need to **also save** the un-PCA'd features for Plan A.

**Modify**: `serl_launcher/serl_launcher/data/encode_demos.py`
- Add a flag `--save_pre_pool` that saves the raw pre-pool features (before PCA) alongside the PCA features
- Or: create a new encoding script that saves pre-pool features as `(N, 4, 4, 512)` per camera

The dynamics model for Plan A must predict in pre-pool space. Two options:
- **Option 1**: Train on flattened pre-pool features (8192 per camera, 16384 total) — expensive
- **Option 2**: Train on PCA features, then use inverse PCA to reconstruct `(4,4,512)` for output — introduces PCA reconstruction error in the discarded 4.2% variance
- **Option 3**: Train on PCA features, and pass PCA features (not pre-pool) through the `encode=False` path — requires the post-encoder layers (SpatialLearnedEmbeddings + Dense) to accept PCA features instead of pre-pool features. **This doesn't work** because the dimensions differ.

**Recommended**: Option 2 (PCA + inverse). The 95.8% explained variance is high enough, and the dynamics model already trains on PCA features.

### M7.2: Implement `LatentSimEnvPlanA`

**Add to**: `serl_launcher/serl_launcher/envs/latent_sim_env.py`

```python
class LatentSimEnvPlanA(gym.Env):
    """Sim env that returns pre-pool ResNet features instead of images."""

    def _make_obs(self):
        # Inverse PCA: z_t (512,) → pre-pool features (16384,) → reshape per camera
        z_full = self.pca_model.inverse_transform(self.z_t.reshape(1, -1))[0]
        z_cam1 = z_full[:8192].reshape(4, 4, 512)
        z_cam2 = z_full[8192:].reshape(4, 4, 512)
        return {
            'state': self.s_t.reshape(1, 19),
            'wrist_1': z_cam1.reshape(1, 4, 4, 512),  # float32, NOT uint8 images
            'wrist_2': z_cam2.reshape(1, 4, 4, 512),
        }
```

### M7.3: Add auto-detection to `EncodingWrapper`

**Modify**: `serl_launcher/serl_launcher/common/encoding.py`

Add shape-based auto-detection so the encoder skips ResNet for pre-encoded inputs:

```python
# In EncodingWrapper.__call__(), around line 38:
for image_key in self.image_keys:
    image = observations[image_key]

    # Auto-detect: if input is not a raw image (H,W,3), skip ResNet encoding
    is_raw_image = (image.shape[-1] == 3 and len(image.shape) >= 4)
    if not is_raw_image:
        # Pre-encoded features — skip ResNet, go straight to pooling/bottleneck
        is_encoded = True
    else:
        is_encoded = False

    if not is_encoded:
        if self.enable_stacking:
            ...  # existing stacking logic
    image = self.encoder[image_key](image, train=train, encode=not is_encoded)
    ...
```

**This is ~5 lines added.** The existing `encode` parameter in `PreTrainedResNetEncoder` already supports this — when `encode=False`, it skips the frozen ResNet and goes straight to SpatialLearnedEmbeddings + Dense bottleneck.

### M7.4: Adapt reward classifier for latent input

**Create**: `serl_launcher/serl_launcher/envs/latent_reward_wrapper.py`

A modified reward wrapper that passes `classify_encoded=True` to the classifier when observations contain pre-pool features. The existing `BinaryClassifier` in `classifier.py` already supports this parameter.

```python
class LatentRewardClassifierWrapper(gym.Wrapper):
    """Reward wrapper for Plan A sim env (pre-encoded observations)."""

    def __init__(self, env, reward_classifier_func):
        super().__init__(env)
        self.reward_classifier_func = reward_classifier_func

    def step(self, action):
        obs, rew, done, truncated, info = self.env.step(action)
        reward = self.reward_classifier_func(obs, classify_encoded=True)
        done = done or reward == 1
        info["succeed"] = bool(reward)
        return obs, reward, done, truncated, info
```

**Note**: This requires that the reward classifier loaded via `load_classifier_func` supports passing `classify_encoded=True`. The existing `BinaryClassifier` class already accepts it (line 12 of `classifier.py`). The wrapper function from `load_classifier_func` may need a small adjustment to pass it through.

### M7.5: Update router for dual-format support

Modify `EnvironmentRouter` to handle the observation format difference when switching between Plan A sim (pre-pool features) and real env (images). With auto-detection in `EncodingWrapper` (M7.3), SAC handles both formats automatically — the router just needs to note that observation spaces differ between modes.

### Deliverables

- [ ] Pre-pool feature encoding (or inverse PCA reconstruction)
- [ ] `LatentSimEnvPlanA` in `latent_sim_env.py`
- [ ] `EncodingWrapper` auto-detection (~5 lines)
- [ ] `LatentRewardClassifierWrapper`
- [ ] Updated router for dual-format

---

## Milestone 8: End-to-End Test — Plan A

**Goal**: Run SAC against the Plan A sim env. Compare accuracy and performance against Plan B.

### M8.1: Run Plan A sim training

Same test as M6.1 but using `LatentSimEnvPlanA` + `LatentRewardClassifierWrapper`.

### M8.2: Compare Plan A vs Plan B

| Metric | How to measure | Expected |
|--------|---------------|----------|
| Reward accuracy | Classifier output on sim obs vs ground truth | Plan A ≥ Plan B |
| SAC training stability | Q-value divergence over 5K steps | Plan A ≥ Plan B |
| Sim step wall-clock time | Time per `env.step()` | Plan A < Plan B (no NN lookup, no ResNet) |
| Learning curve quality | Episode returns over training | Plan A ≥ Plan B |

### M8.3: Decide which plan to proceed with

Based on M8.2 results:
- If Plan B is sufficient: continue with Plan B for simplicity
- If Plan A is significantly better: switch to Plan A for remaining milestones
- Record decision and reasoning

### Deliverables

- [ ] Plan A training results
- [ ] Comparison table: Plan A vs Plan B
- [ ] Decision document: which plan for production use

---

## Milestone 9: Dyna Integration

**Goal**: Add sim-generated transitions as a training data source alongside demo and real data.

**Why**: See [design doc Section 3.5](../learned_simulator_design_v3.md#35-how-it-integrates-with-the-training-loop) and [v2 design doc Section 7.2](../learned_simulator_design_v2.md#72-what-is-dyna-and-why-do-we-need-it) for Dyna background.

This milestone uses whichever plan (A or B) was chosen in M8.3.

### M9.1: Pre-training in sim, then fine-tuning on real

The simplest integration: run SAC in sim for N steps, then switch to real via the router.

**Modify**: `examples/train_rlpd.py` (or create `examples/train_rlpd_dyna.py`)

```python
# Phase 1: Pre-train in sim
env = EnvironmentRouter(sim_env=sim_env, real_env=real_env, mode="sim")
for step in range(sim_pretrain_steps):
    # Standard actor loop (unchanged)
    ...

# Phase 2: Switch to real
env.switch_to_real()
for step in range(real_train_steps):
    # Standard actor loop (unchanged) — same code, just different env
    ...
```

**SAC code changes**: None. The actor loop code is identical. Only the env reference changes.

### M9.2: Dyna co-training (sim + real simultaneously)

Run two actors — one in sim, one on real robot — both feeding transitions to the same learner. The existing actor-learner architecture (agentlace `TrainerServer`/`TrainerClient`) already supports multiple actors.

**Implementation options**:

**Option A: Separate processes** (simplest, uses existing architecture)
```bash
# Terminal 1: Real actor
python train_rlpd.py --actor --env real ...

# Terminal 2: Sim actor
python train_rlpd.py --actor --env sim ...

# Terminal 3: Learner (unchanged)
python train_rlpd.py --learner ...
```

**Option B: In-process sim rollouts** (no separate process)
Add imagined rollout generation directly in the learner loop:
```python
# In learner loop:
if step % imagined_rollout_interval == 0:
    generate_imagined_rollouts(agent, sim_env, imagined_buffer, ...)

batch = concat_batches(real_batch, demo_batch)
# Optionally add imagined batch (if Plan B: same format, can concat directly)
```

**Recommended**: Start with Option A (separate sim actor process). It requires zero changes to the learner and reuses the existing actor-learner communication. The sim actor runs the same actor code with the sim env.

### M9.3: Dyna configuration

Add to `DefaultTrainingConfig` (`examples/experiments/config.py`):

```python
# Dyna settings
use_sim_pretraining: bool = False
sim_pretrain_steps: int = 10000
dynamics_model_path: str = ""
encoded_data_path: str = ""
raw_demo_path: str = ""  # for Plan B image lookup
```

### M9.4: Evaluate

1. **Pre-training benefit**: Compare learning curves: sim pre-trained vs random init, both fine-tuned on real
2. **Dyna benefit**: Compare learning curves: Dyna (real + sim actors) vs standard (real actor only)
3. **Measure**: Number of real-world steps to reach X% success rate

### Deliverables

- [ ] Pre-training workflow (sim → real switch via router)
- [ ] Dyna co-training workflow (separate sim actor process)
- [ ] Config extensions
- [ ] Learning curve comparisons

---

## Milestone 10: Ensemble Uncertainty Filtering

**Goal**: Train an ensemble of K dynamics models and filter imagined rollouts by prediction disagreement to prevent SAC from exploiting model inaccuracies.

**Why**: See [design doc Section 8.1](../learned_simulator_design_v3.md#81-distribution-shift) and [v2 design doc Section 3.1](../learned_simulator_design_v2.md#31-distribution-shift-the-main-risk).

### M10.1: Train an ensemble

Modify `train_dynamics.py` to support ensemble training:
- Add `--ensemble_size K` flag (default 5)
- Train K models with different random seeds and bootstrap samples
- Save all K parameter sets in a single checkpoint

Use `jax.vmap` for efficient parallel inference:
```python
# Stack K param sets → vmap over param axis
batched_predict = jax.vmap(model.apply, in_axes=(0, None, None, None))
all_predictions = batched_predict(params_stack, z_t, s_t, a_t)  # (K, ...)
```

### M10.2: Implement uncertainty-filtered rollouts

In the sim actor (or imagined rollout generator):
```python
for t in range(max_steps):
    predictions = ensemble_predict(z_t, s_t, action)  # (K, z_dim), (K, s_dim)
    uncertainty = jnp.std(predictions[0], axis=0).mean()  # disagreement

    if uncertainty > threshold:
        break  # OOD — stop rollout

    z_next = jnp.mean(predictions[0], axis=0)  # ensemble mean
    s_next = jnp.mean(predictions[1], axis=0)
    ...
```

### M10.3: Tune the threshold

- Sweep threshold values
- Plot: accepted transitions vs threshold
- Plot: SAC learning curve for different thresholds
- Find the sweet spot between data quantity and data quality

### Deliverables

- [ ] Ensemble training support in `train_dynamics.py`
- [ ] `jax.vmap`-based ensemble inference
- [ ] Uncertainty-filtered rollout logic
- [ ] Threshold tuning analysis

---

## File Inventory

### New files to create

```
serl_launcher/serl_launcher/
├── data/
│   └── image_lookup.py              # M2: NN image lookup (Plan B)
├── envs/
│   ├── __init__.py                  # M3: Package init
│   ├── latent_sim_env.py            # M3/M7: LatentSimEnvPlanB + LatentSimEnvPlanA
│   ├── environment_router.py        # M4: EnvironmentRouter
│   └── latent_reward_wrapper.py     # M7: Plan A reward wrapper
```

### Files to modify

```
serl_launcher/serl_launcher/
├── networks/
│   └── dynamics_model.py            # M1: Remove reward head
├── training/
│   └── train_dynamics.py            # M1: Remove reward loss; M10: Add ensemble support
├── common/
│   └── encoding.py                  # M7: Add shape auto-detection (~5 lines)

examples/
├── train_rlpd.py                    # M9: Add Dyna config / sim pre-training
└── experiments/
    └── config.py                    # M9: Add Dyna config fields
```

### Files to keep unchanged

```
serl_launcher/serl_launcher/
├── data/
│   └── encode_demos.py              # Already complete, reusable
├── agents/continuous/
│   └── sac.py                       # UNCHANGED in Plan B; Plan A auto-detection is in encoding.py
├── networks/
│   ├── actor_critic_nets.py         # UNCHANGED
│   └── reward_classifier.py         # UNCHANGED
├── vision/
│   └── resnet_v1.py                 # UNCHANGED (encode param already exists)
├── wrappers/
│   └── *.py                         # UNCHANGED
```

### Existing artifacts to preserve

```
data/
├── ram_insertion2_20_demos_2026-03-12_11-17-42.pkl   # Raw demos — DO NOT DELETE
├── ram_insertion2_20_demos_encoded.pkl                 # Encoded (dim=256)
└── ram_insertion2_20_demos_encoded_dim32.pkl           # Encoded (dim=32)

dynamics_ckpt/                  # v2 baseline checkpoints — KEEP
dynamics_ckpt_dim32/            # v2 baseline (dim=32) — KEEP
```

---

## Testing Strategy

| Milestone | Test | Pass Criteria |
|-----------|------|---------------|
| M1 | v3 model single-step MSE | ≤ v2 model MSE (removing reward head shouldn't hurt) |
| M1 | v3 model 5-step rollout MSE | ≤ v2 rollout MSE |
| M2 | NN lookup cosine similarity (in-distribution) | > 0.95 |
| M2 | Visual inspection of retrieved images | Plausible match to query state |
| M3 | Sim env obs format matches real env | Shape and dtype checks pass |
| M3 | Sim env runs 100 steps without NaN/Inf | No divergence |
| M4 | Router switches between sim and mock env | Observations flow correctly |
| M5 | Reward classifier on NN-lookup images matches ground truth | Accuracy > 90% |
| M6 | SAC trains in sim for 5K steps without errors | No crashes, loss decreases |
| M6 | Sim→real switch continues training | No errors after switch |
| M7 | Plan A encoder auto-detect works | Pre-pool features bypass ResNet |
| M8 | Plan A vs Plan B comparison | Documented metrics |
| M9 | Pre-trained SAC converges faster on real | Fewer real steps to X% success |
| M10 | Ensemble disagreement correlates with prediction error | Rank correlation > 0.5 |

---

## Risk Log

| Risk | Milestone | Impact | Mitigation | Status |
|------|-----------|--------|------------|--------|
| NN lookup images too different from true state | M2, M5, M6 | Reward classifier gives wrong rewards; SAC learns bad policy | Switch to Plan A; or increase demo coverage | Open |
| Feature space mismatch (PCA vs SAC encoder) | M2 | NN lookup finds wrong neighbors | See [design doc Section 1.5](../learned_simulator_design_v3.md#15-feature-space-mismatch-critical-pitfall); mitigated by SAC re-encoding images | Open |
| Dynamics model doesn't generalize beyond demos | M1, M9 | Imagined transitions are unreliable OOD | Ensemble filtering (M10); short rollouts; rely more on real data | Open |
| Pre-pool feature space too large for dynamics model (Plan A) | M7 | Model underfits; slow training | Use PCA + inverse PCA (Option 2 in M7.1) | Open |
| Inverse PCA reconstruction error (Plan A) | M7 | Pre-pool features don't match real ResNet output | Measure reconstruction error; if >5% increase noise, consider Option 1 | Open |
| `MultiCameraBinaryRewardClassifierWrapper` incompatible with sim env obs | M5 | Wrapper crashes or gives wrong rewards | Verify obs format before wrapping; create adapted wrapper if needed | Open |
| Imagined transitions hurt SAC performance | M9 | Worse than no sim | Tune real:sim ratio; use only for pre-training; disable Dyna as fallback | Open |
| `agentlace` doesn't support mixed-format actors | M9 | Can't run sim and real actors simultaneously | Use in-process sim rollouts (M9.2 Option B) instead | Open |

---

## Summary: Implementation Order

```
M1  Update Dynamics Model ─────────────────────────────────────────┐
    (modify existing code, retrain)                                │
                                                                   │
M2  Image Lookup Table ────────┐                                   │
    (new code, Plan B)         │                                   │
                               ▼                                   ▼
M3  Sim Env Plan B ───────► M4  Router ───────► M5  Reward ───► M6  E2E Test Plan B
    (new code)                (new code)         Integration       (validate)
                                                 (wiring)              │
                                                                       │
                              M7  Sim Env Plan A ──────────────► M8  E2E Test Plan A
                              (if Plan B insufficient)              (compare A vs B)
                                                                       │
                                                                       ▼
                                                               M9  Dyna Integration
                                                               (pre-train + co-train)
                                                                       │
                                                                       ▼
                                                               M10 Ensemble Uncertainty
                                                               (filtering)
```

**Critical path**: M1 → M2 → M3 → M4 → M5 → M6 (Plan B end-to-end test)
**Estimated effort**: M1-M6 (~1 week), M7-M8 (~3 days), M9-M10 (~1 week)
