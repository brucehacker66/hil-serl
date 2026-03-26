# Learned Simulator v3: Two-Plan Strategy for HIL-SERL

> **Core idea**: Build a simulated environment using a dynamics model that predicts physics only (no reward). The reward comes from the existing pre-trained reward classifier. An Environment Router handles seamless switching between sim and real environments during training.

> **Two implementation plans**:
> - **Plan A (Latent Passthrough)**: Sim env outputs latent features directly. Requires modifying the pipeline to accept pre-encoded observations. More efficient — skips redundant ResNet encoding.
> - **Plan B (Image Lookup)**: Sim env outputs real demo images via nearest-neighbor lookup. Zero changes to SAC or any existing code. Simpler but approximate.

> **Key changes from v2**:
> 1. Dynamics model predicts physics only — no reward prediction
> 2. Reward comes from the existing reward classifier, reused as-is (Plan B) or with minimal adaptation (Plan A)
> 3. Environment Router enables seamless sim↔real switching during training

---

## 1. What the Real Environment Provides (Reference)

### 1.1 The Wrapper Chain

```
FrankaEnv (raw robot)
  → Quat2EulerWrapper      (tcp_pose: 7-dim quat → 6-dim euler)
  → SERLObsWrapper          (flatten proprio keys → 19-dim state vector)
  → ChunkingWrapper         (add obs_horizon=1 batch dim)
  → MultiCameraBinaryRewardClassifierWrapper  (compute reward from camera images)
```

### 1.2 What `env.step(action)` Returns

```python
obs = {
    "state":   np.array, shape (1, 19),           # float32 proprio
    "wrist_1": np.array, shape (1, 128, 128, 3),  # uint8 camera image
    "wrist_2": np.array, shape (1, 128, 128, 3),  # uint8 camera image
}
reward = 0 or 1      # from reward classifier wrapper
done = True/False     # True if reward==1 or max steps
truncated = False
info = {"succeed": bool, ...}
```

### 1.3 How Reward Is Computed

```python
# Inside MultiCameraBinaryRewardClassifierWrapper
def reward_func(obs):
    sigmoid = lambda x: 1 / (1 + jnp.exp(-x))
    return int(sigmoid(classifier(obs)) > 0.85 and obs['state'][0, 6] > 0.04)
```

### 1.4 SAC's Internal Encoding Pipeline

SAC's `Policy` and `Critic` both use `EncodingWrapper`, which processes observations:

```
For each image key (wrist_1, wrist_2):
  raw image (B, 1, 128, 128, 3) uint8
    → rearrange to (B, 128, 128, 3)           [ChunkingWrapper stacking dim]
    → PreTrainedResNetEncoder:
        → frozen ResNet-10 (pre_pooling=True)  → (B, 4, 4, 512) stop_gradient
        → SpatialLearnedEmbeddings(8 features) → (B, 4096)
        → Dropout(0.1)
        → Dense(256) → LayerNorm → tanh        → (B, 256)

For state:
  state (B, 1, 19) → rearrange to (B, 19)
    → Dense(64) → LayerNorm → tanh             → (B, 64)

Final: concat → (B, 256 + 256 + 64) = (B, 576) → fed to actor/critic MLPs
```

**Key observation**: The `EncodingWrapper` already has an `is_encoded` parameter (line 32 of `encoding.py`) and `PreTrainedResNetEncoder` has an `encode` parameter (line 339 of `resnet_v1.py`). When `is_encoded=True`, the ResNet is skipped and only the post-ResNet layers (SpatialLearnedEmbeddings + bottleneck) are applied.

### 1.5 Feature Space Mismatch (Critical Pitfall)

The current encoded demo data (`encoded.pkl`) and SAC's encoder both start from the same frozen ResNet-10 pre-pool output `(4, 4, 512)`, but then diverge into **two different projections**:

```
Frozen ResNet-10 pre-pool: (4, 4, 512) per camera = (8192,) flattened
                    │
        ┌───────────┴───────────────┐
        │                           │
   PCA (fixed linear)         SpatialLearnedEmbed + Dense + tanh (learned, nonlinear)
   16384 → 512                16384 → 256 per camera
        │                           │
   dynamics model               SAC actor/critic
   trained HERE                 operates HERE
```

The encoded demo data uses PCA:
```
ResNet-10 pre-pool (4,4,512) → flatten (8192) → concat 2 cameras (16384) → PCA → (512)
```

SAC's encoder uses learned spatial pooling + bottleneck:
```
ResNet-10 pre-pool (4,4,512) → SpatialLearnedEmbeddings(8) → Dense(256) → LN → tanh → (256) per camera
```

**These produce different feature vectors from the same image.** A PCA vector of `[0.3, -0.1, ...]` and SAC's bottleneck vector of `[0.7, 0.2, ...]` may come from the same image but live in completely different spaces. The dynamics model trained on PCA features predicts in a space that SAC never sees.

#### Empirical Analysis: How Bad Is It?

We measured nearest-neighbor (NN) agreement between PCA space and the full pre-pool space on the demo data:

| Metric | Value |
|--------|-------|
| PCA explained variance | **95.8%** of total pre-pool variance |
| NN agreement (PCA vs full pre-pool) | **100%** (200/200 test queries) |
| PCA-NN rank in full space | median=0, mean=0.0, max=0 |

PCA perfectly preserves nearest-neighbor relationships from the full 16384-dim pre-pool space. So PCA distance is an excellent proxy for pre-pool distance.

#### The Remaining Question: Pre-Pool Distance → SAC-Encoder Distance?

PCA and pre-pool space agree, but does pre-pool proximity imply proximity in SAC's encoder space? The reasoning chain is:

```
PCA-close  →  pre-pool-close  →  visually similar  →  SAC-encoder-close
  (proven       (proven           (by design of       (reasonable but
   100%)         100%)             frozen ResNet)       not guaranteed)
```

The last step is not mathematically guaranteed because SpatialLearnedEmbeddings could learn to weight spatial locations very differently from PCA's variance-based directions. However:

- Both are projections of the same underlying features
- If two images have nearby pre-pool features, they depict very similar scenes (the frozen ResNet maps similar visuals to similar features)
- A well-trained encoder should map visually similar inputs to similar outputs — that's what it's optimized for

#### When the Mismatch Becomes a Problem

The mismatch is **low-risk within the demo distribution** (where images are dense and NN lookup returns visually near-identical images) but **high-risk out-of-distribution**:

- **In-distribution**: PCA-NN returns a visually similar image → SAC re-encodes it through its own pipeline → features land in SAC's native space. The NN lookup is just a translation layer.
- **Out-of-distribution**: Predicted `z_next` is far from any demo. The "least bad" NN in PCA space might not be the "least bad" in SAC space. The mismatch between projections can cause the wrong image to be selected.

#### Impact Per Plan

- **Plan A (Latent Passthrough)**: **No mismatch.** If the dynamics model operates in pre-pool `(4,4,512)` space, that's the shared representation before the divergence. SAC's learned layers run on top and produce features in their own space naturally.

- **Plan B (Image Lookup)**: **Manageable mismatch.** The dynamics model predicts in PCA space, NN lookup finds a visually similar image, and SAC re-encodes it through its own encoder. Within the demo distribution this works well. Ensemble uncertainty filtering catches OOD states where the mismatch would be worst.

#### Mitigations

1. **Ensemble uncertainty filtering** (both plans): Don't use sim transitions where the dynamics model is uncertain — these are exactly the OOD states where the mismatch matters most.
2. **Re-encode with SAC's encoder** (Plan B optimization): After initial SAC training, re-encode the demo library using SAC's actual trained encoder. Then the NN lookup operates directly in SAC's native feature space.
3. **Use pre-pool features** (Plan A): Sidestep the issue entirely by operating at the shared `(4,4,512)` level before the projections diverge.

---

## 2. Shared Components (Both Plans)

### 2.1 Dynamics Model (Physics Only)

Both plans use the same dynamics model. It predicts next state only — **no reward**:

```python
class LatentDynamicsModel(nn.Module):
    """Predicts (z_{t+1}, s_{t+1}) given (z_t, s_t, a_t).
    Pure environment physics. Does NOT predict reward.
    """
    hidden_dim: int = 512
    z_dim: int = 512      # feature dim (depends on encoding — see Section 4)
    s_dim: int = 19       # proprioception

    @nn.compact
    def __call__(self, z_t, s_t, a_t):
        x = jnp.concatenate([z_t, s_t, a_t], axis=-1)

        # Dynamics trunk
        x = nn.Dense(self.hidden_dim)(x)
        x = nn.relu(x)
        x = nn.LayerNorm()(x)
        x = nn.Dense(self.hidden_dim)(x)
        x = nn.relu(x)
        x = nn.LayerNorm()(x)
        x = nn.Dense(self.hidden_dim)(x)
        x = nn.relu(x)

        # Visual feature residual
        dz = nn.Dense(self.z_dim)(x)
        z_next = z_t + dz

        # Proprioception residual
        ds = nn.Dense(self.s_dim)(x)
        s_next = s_t + ds

        return z_next, s_next
```

Training loss — pure state prediction:

```python
def dynamics_loss(params, batch):
    z_t, s_t, a_t, z_next_true, s_next_true = batch
    z_next_pred, s_next_pred = model.apply(params, z_t, s_t, a_t)
    z_loss = jnp.mean((z_next_pred - z_next_true) ** 2)
    s_loss = jnp.mean((s_next_pred - s_next_true) ** 2)
    return z_loss + s_loss
```

### 2.2 Environment Router

Both plans use the same router for sim↔real switching:

```python
class EnvironmentRouter(gym.Env):
    """
    Routes between simulated and real environments.
    SAC interacts with this — never directly with sim or real envs.
    """

    def __init__(self, sim_env, real_env=None, mode="sim"):
        self.sim_env = sim_env
        self.real_env = real_env
        self.mode = mode

    @property
    def active_env(self):
        return self.sim_env if self.mode == "sim" else self.real_env

    @property
    def observation_space(self):
        return self.active_env.observation_space

    @property
    def action_space(self):
        return self.active_env.action_space

    def switch_to_real(self):
        assert self.real_env is not None
        self.mode = "real"

    def switch_to_sim(self):
        self.mode = "sim"

    def reset(self, **kwargs):
        return self.active_env.reset(**kwargs)

    def step(self, action):
        return self.active_env.step(action)
```

### 2.3 Training Lifecycle (Both Plans)

```
Phase 1: Pre-train in sim    →  Router mode: "sim"
Phase 2: Fine-tune on real   →  Router mode: "real"  (or Dyna with both)
```

---

## 3. Plan A: Latent Passthrough

### 3.1 Core Idea

The sim env outputs latent features directly (shape `(1, 4, 4, 512)` per camera — the frozen ResNet-10 pre-pool output). The pipeline is modified so that when receiving pre-encoded observations, it skips the frozen ResNet-10 but still runs the post-ResNet layers (SpatialLearnedEmbeddings + Dense bottleneck). This way:

- The dynamics model operates in ResNet pre-pool feature space
- SAC's learned post-encoder layers (SpatialLearnedEmbeddings, Dense bottleneck) still run and train normally
- The final representation fed to actor/critic MLPs is identical to what they'd get from real images

### 3.2 Why Pre-Pool Features (4,4,512) Not Post-Bottleneck (256)?

SAC's encoder has two parts:

```
[Part 1: Frozen ResNet-10]  →  (4,4,512) pre-pool features  →  [Part 2: Learned layers]  →  (256,)
 ~~~~~ fixed, pretrained ~~~~~                                    ~~~ trained with SAC ~~~
```

- **Part 1 (frozen)**: Deterministic. Same image always produces same features. This is what we want to skip — it's expensive and we can predict its output with the dynamics model.
- **Part 2 (learned)**: Has trainable parameters (SpatialLearnedEmbeddings kernel, Dense weights). These weights are updated during SAC training. We want these to still run so SAC can learn its own visual representation on top of the frozen features.

If we bypassed Part 2 (outputting 256-dim directly), SAC's learned visual layers would never train on sim data, and the representation would be inconsistent between sim and real.

### 3.3 What the Sim Env Returns

```python
obs = {
    "state":   np.array, shape (1, 19),           # float32, from dynamics model
    "wrist_1": np.array, shape (1, 4, 4, 512),    # float32, pre-pool ResNet features
    "wrist_2": np.array, shape (1, 4, 4, 512),    # float32, pre-pool ResNet features
}
```

### 3.4 Architecture Diagram

```
              ┌──────────────────────────────────────────────┐
              │            Simulated Environment (Plan A)     │
              │                                              │
              │  action ──→ ┌─────────────────┐              │
              │             │ Dynamics Model   │              │
              │             │ predicts in pre- │              │
              │             │ pool space       │              │
              │             └────────┬────────┘              │
              │                      │                       │
              │               z_next (pre-pool), s_next      │
              │                      │                       │
              │   obs = {state: s_next,                      │
              │          wrist_1: z_next[:4,4,512],          │
              │          wrist_2: z_next[4,4,512:]}          │
              └──────────────────┬───────────────────────────┘
                                 │
              ┌──────────────────▼───────────────────────────┐
              │  Reward Classifier (adapted for latent)      │
              │  Uses is_encoded=True to skip ResNet          │
              │  Runs post-encoder on pre-pool features      │
              └──────────────────┬───────────────────────────┘
                                 │
              ┌──────────────────▼───────────────────────────┐
              │  Environment Router                          │
              │  sim mode: passes pre-pool obs               │
              │  real mode: passes raw image obs             │
              │  (SAC handles both via is_encoded flag)      │
              └──────────────────┬───────────────────────────┘
                                 │
              ┌──────────────────▼───────────────────────────┐
              │  SAC Pipeline                                │
              │                                              │
              │  EncodingWrapper:                            │
              │    sim:  is_encoded=True  → skip ResNet,     │
              │          run SpatialLearnedEmbed + Dense     │
              │    real: is_encoded=False → full pipeline    │
              │                                              │
              │  Actor/Critic MLPs: UNCHANGED                │
              └──────────────────────────────────────────────┘
```

### 3.5 What Needs to Change (Plan A)

#### Change 1: Dynamics model trained on pre-pool features

Re-encode demo data using only the frozen ResNet-10 (no PCA, no SpatialLearnedEmbeddings). Store `(4,4,512)` features per camera, flattened to `(8192,)`:

```python
# z_dim = 8192 * 2 = 16384 (both cameras)
# Or keep per-camera: z_dim = 8192 per camera
```

**Note**: 16384-dim is large. Options:
- Use PCA to reduce to a manageable size (e.g., 512 total), then the sim env maps PCA features back to `(4,4,512)` via inverse PCA transform before returning
- Train the dynamics model directly on the flattened `(16384,)` features (larger model needed)
- Train on PCA-reduced features and use inverse PCA to reconstruct pre-pool shape for output

#### Change 2: EncodingWrapper needs `is_encoded` flag at call time

The `is_encoded` parameter already exists in `EncodingWrapper.__call__()` (line 32 of `encoding.py`) and `PreTrainedResNetEncoder.__call__()` (line 339 of `resnet_v1.py`). However, the flag is not currently passed from the actor/critic call chain.

**Where to plumb `is_encoded`:**

| File | Class/Function | Change |
|------|---------------|--------|
| `encoding.py:27` | `EncodingWrapper.__call__()` | Already has `is_encoded` param ✓ |
| `resnet_v1.py:336` | `PreTrainedResNetEncoder.__call__()` | Already has `encode` param ✓ |
| `actor_critic_nets.py:57` | `Critic.__call__()` | Pass `is_encoded` when calling `self.encoder(observations)` |
| `actor_critic_nets.py:135` | `Policy.__call__()` | Pass `is_encoded` when calling `self.encoder(observations, ...)` |
| `sac.py:48` | `forward_critic()` | Pass `is_encoded` through to the module |
| `sac.py:88` | `forward_policy()` | Pass `is_encoded` through to the module |

**The key question**: How does `is_encoded` get set? Options:

**Option A-i**: Detect automatically from observation shape. If `wrist_1.shape[-1] != 3` (not an RGB image), set `is_encoded=True`. This requires a shape check in `EncodingWrapper` or `Critic`/`Policy`.

```python
# In EncodingWrapper.__call__:
image = observations[image_key]
is_img = (image.shape[-1] == 3 and image.ndim >= 4)  # (B, H, W, 3)
image = self.encoder[image_key](image, train=train, encode=is_img)
```

**Option A-ii**: Pass `is_encoded` as a field in the observation dict itself (e.g., `observations['_is_encoded'] = True`). Critic/Policy read it before encoding.

**Option A-iii**: Set `is_encoded` at the batch level in the training loop. When the batch comes from the sim buffer, set `is_encoded=True`; when from real buffer, `False`.

**Recommendation**: Option A-i (auto-detect from shape) is cleanest. It requires changing one place (`EncodingWrapper.__call__`) and nothing else in the pipeline needs to know about sim vs real.

#### Change 3: Reward classifier adapted for latent input

The reward classifier (used inside `MultiCameraBinaryRewardClassifierWrapper`) also uses `EncodingWrapper` with `is_encoded` support, and the `BinaryClassifier` in `classifier.py` already has a `classify_encoded` parameter.

**What to change**: The reward function must detect observation format and pass `classify_encoded=True` when observations contain pre-pool features instead of images. Or: wrap the sim env with a modified reward wrapper that calls the classifier with `classify_encoded=True`.

```python
# For sim env, use a reward wrapper that knows observations are pre-encoded:
class LatentRewardClassifierWrapper(gym.Wrapper):
    def step(self, action):
        obs, rew, done, truncated, info = self.env.step(action)
        # Call classifier with classify_encoded=True
        reward = self.reward_func(obs, is_encoded=True)
        done = done or reward == 1
        info["succeed"] = bool(reward)
        return obs, reward, done, truncated, info
```

#### Change 4: Router handles the observation format difference

When switching from sim to real, the router must also signal that the observation format changes. With auto-detect (Option A-i), this happens automatically — SAC detects the shape and behaves accordingly.

#### Change 5: Replay buffer stores different observation shapes

Sim transitions have `wrist_1: (1, 4, 4, 512)` while real transitions have `wrist_1: (1, 128, 128, 3)`. These can't go in the same buffer.

**Solution**: Use separate buffers for sim and real data. The learner samples from each and concatenates:

```python
real_batch = next(real_iterator)      # images (1,128,128,3)
sim_batch = next(sim_iterator)        # pre-pool features (1,4,4,512)
# Can't concat — different shapes. Process separately:
agent, info1 = agent.update(real_batch)   # is_encoded auto-detected as False
agent, info2 = agent.update(sim_batch)    # is_encoded auto-detected as True
```

Or: pre-encode real data through the frozen ResNet-10 before storing, so both buffers store pre-pool features. But this changes the real data pipeline.

### 3.6 Summary of Changes (Plan A)

| Component | Change | Difficulty |
|-----------|--------|------------|
| **Dynamics model** | Train on pre-pool features `(4,4,512)` instead of PCA features | Re-encode data |
| **`EncodingWrapper`** | Auto-detect shape to decide whether to run ResNet | ~5 lines changed |
| **`Critic.__call__` / `Policy.__call__`** | Pass `is_encoded` or rely on auto-detect in EncodingWrapper | ~2 lines each, or 0 if auto-detect |
| **Reward classifier wrapper** | New `LatentRewardClassifierWrapper` for sim env that passes `classify_encoded=True` | New wrapper, ~20 lines |
| **Sim env** | Returns pre-pool features `(1,4,4,512)` per camera | New class |
| **Router** | Manages sim/real switching; auto-detect handles format | New class |
| **Replay buffer** | Separate buffers for sim and real (different observation shapes) | Config change |
| **Learner loop** | Sample from sim buffer + real buffer separately, or alternate | ~10 lines |
| **SAC agent (actor, critic, update)** | **UNCHANGED** | None |
| **SAC networks (MLP layers)** | **UNCHANGED** | None |

---

## 4. Plan B: Nearest-Neighbor Image Lookup

### 4.1 Core Idea

The sim env predicts latent state with the dynamics model, then looks up the closest real demo image for that latent state. The returned observation contains real images, so the entire SAC pipeline works unchanged.

### 4.2 Architecture Diagram

```
              ┌──────────────────────────────────────────────┐
              │            Simulated Environment (Plan B)     │
              │                                              │
              │  action ──→ ┌─────────────────┐              │
              │             │ Dynamics Model   │              │
              │             │ predicts in PCA  │              │
              │             │ latent space     │              │
              │             └────────┬────────┘              │
              │                      │                       │
              │               z_next (PCA), s_next           │
              │                      │                       │
              │             ┌────────▼────────┐              │
              │             │ NN Image Lookup  │              │
              │             │ find closest     │              │
              │             │ demo image       │              │
              │             └────────┬────────┘              │
              │                      │                       │
              │   obs = {state: s_next,                      │
              │          wrist_1: real_image (128,128,3),    │
              │          wrist_2: real_image (128,128,3)}    │
              └──────────────────┬───────────────────────────┘
                                 │
              ┌──────────────────▼───────────────────────────┐
              │  Reward Classifier Wrapper (UNCHANGED)       │
              │  Receives real images → works as-is          │
              └──────────────────┬───────────────────────────┘
                                 │
              ┌──────────────────▼───────────────────────────┐
              │  Environment Router                          │
              │  Both sim and real return same obs format    │
              └──────────────────┬───────────────────────────┘
                                 │
              ┌──────────────────▼───────────────────────────┐
              │  SAC Pipeline (COMPLETELY UNCHANGED)         │
              │                                              │
              │  EncodingWrapper → full ResNet pipeline      │
              │  Actor/Critic MLPs                           │
              │  Replay buffer                               │
              │  Learner loop                                │
              └──────────────────────────────────────────────┘
```

### 4.3 Image Lookup Table

```python
class ImageLookup:
    """Maps latent features back to real demo images via nearest-neighbor."""

    def __init__(self, demo_path, encoded_path):
        with open(demo_path, 'rb') as f:
            raw_demos = pickle.load(f)
        with open(encoded_path, 'rb') as f:
            encoded = pickle.load(f)

        # Build lookup: latent vector → raw images
        # Include both obs and next_obs for broader coverage (~3118 entries)
        z_obs = encoded['z_t']          # (1559, 512)
        z_next = encoded['z_next']      # (1559, 512)
        self.z_library = np.concatenate([z_obs, z_next], axis=0)  # (3118, 512)

        imgs_w1_obs = np.array([t['observations']['wrist_1'].squeeze(0) for t in raw_demos])
        imgs_w1_next = np.array([t['next_observations']['wrist_1'].squeeze(0) for t in raw_demos])
        self.images_wrist_1 = np.concatenate([imgs_w1_obs, imgs_w1_next], axis=0)

        imgs_w2_obs = np.array([t['observations']['wrist_2'].squeeze(0) for t in raw_demos])
        imgs_w2_next = np.array([t['next_observations']['wrist_2'].squeeze(0) for t in raw_demos])
        self.images_wrist_2 = np.concatenate([imgs_w2_obs, imgs_w2_next], axis=0)

        # Normalize for fast cosine distance
        self.z_norms = self.z_library / (
            np.linalg.norm(self.z_library, axis=1, keepdims=True) + 1e-8
        )

    def lookup(self, z_query):
        """Find closest demo image by cosine similarity in latent space."""
        z_q_norm = z_query / (np.linalg.norm(z_query) + 1e-8)
        similarities = self.z_norms @ z_q_norm
        best_idx = np.argmax(similarities)
        return self.images_wrist_1[best_idx], self.images_wrist_2[best_idx]
```

### 4.4 Sim Env (Plan B)

```python
class LatentSimEnv(gym.Env):
    """
    Simulated environment returning real images via nearest-neighbor lookup.
    Observations are in the EXACT same format as the real environment.
    """

    def __init__(self, dynamics_model, dynamics_params,
                 image_lookup, demo_data, max_steps=100):
        self.dynamics_model = dynamics_model
        self.dynamics_params = dynamics_params
        self.image_lookup = image_lookup
        self.max_steps = max_steps

        self.demo_starts = []
        for ep_start_idx in demo_data['episode_starts']:
            self.demo_starts.append((
                demo_data['z_t'][ep_start_idx],
                demo_data['s_t'][ep_start_idx],
            ))

        self.action_space = gym.spaces.Box(low=-1, high=1, shape=(6,), dtype=np.float32)
        self.observation_space = gym.spaces.Dict({
            'state': gym.spaces.Box(low=-np.inf, high=np.inf, shape=(1, 19)),
            'wrist_1': gym.spaces.Box(low=0, high=255, shape=(1, 128, 128, 3), dtype=np.uint8),
            'wrist_2': gym.spaces.Box(low=0, high=255, shape=(1, 128, 128, 3), dtype=np.uint8),
        })

    def reset(self, seed=None, options=None):
        idx = np.random.randint(len(self.demo_starts))
        z_start, s_start = self.demo_starts[idx]
        self.z_t = z_start + np.random.normal(0, 0.01, size=z_start.shape).astype(np.float32)
        self.s_t = s_start + np.random.normal(0, 0.001, size=s_start.shape).astype(np.float32)
        self.step_count = 0
        return self._make_obs(), {}

    def step(self, action):
        # Dynamics model predicts next latent state
        z_next, s_next = self.dynamics_model.apply(
            {'params': self.dynamics_params}, self.z_t, self.s_t, action
        )
        self.z_t = np.array(z_next)
        self.s_t = np.array(s_next)
        self.step_count += 1

        obs = self._make_obs()
        # Reward: NOT computed here. The reward classifier wrapper
        # wraps this env and computes reward from the images, unchanged.
        reward = 0
        done = self.step_count >= self.max_steps
        return obs, reward, done, False, {"succeed": False}

    def _make_obs(self):
        img_w1, img_w2 = self.image_lookup.lookup(self.z_t)
        return {
            'state': self.s_t.reshape(1, 19),
            'wrist_1': img_w1.reshape(1, 128, 128, 3),
            'wrist_2': img_w2.reshape(1, 128, 128, 3),
        }
```

### 4.5 Summary of Changes (Plan B)

| Component | Change | Difficulty |
|-----------|--------|------------|
| **Dynamics model** | Train on PCA-encoded features (existing data works) | New model |
| **Image lookup table** | New class mapping latent → demo images | ~50 lines |
| **Sim env** | Returns real demo images from NN lookup | New class |
| **Router** | Manages sim/real switching | New class |
| **Reward classifier wrapper** | **UNCHANGED** — receives real images | None |
| **`EncodingWrapper`** | **UNCHANGED** | None |
| **`Critic` / `Policy`** | **UNCHANGED** | None |
| **SAC agent** | **UNCHANGED** | None |
| **Replay buffer** | **UNCHANGED** — same observation format | None |
| **Learner loop** | **UNCHANGED** — or add sim buffer as third source | 0–3 lines |
| **Actor loop** | **UNCHANGED** — just points to router instead of real env | 1 line |

---

## 5. Plan Comparison

### 5.1 Side-by-Side

| Aspect | Plan A (Latent Passthrough) | Plan B (Image Lookup) |
|--------|---------------------------|----------------------|
| **Sim env output format** | `wrist_*: (1, 4, 4, 512)` float32 | `wrist_*: (1, 128, 128, 3)` uint8 |
| **SAC code changes** | ~5 lines in `EncodingWrapper` (auto-detect shape) | **Zero** |
| **Reward classifier** | New wrapper with `classify_encoded=True` | **Unchanged** |
| **Replay buffer** | Separate sim/real buffers (different shapes) | Single shared buffer |
| **Learner loop** | Modified to sample from 2 buffers | Unchanged (or minimal for Dyna) |
| **ResNet redundancy** | Skipped for sim data (faster) | Runs on every transition (slower) |
| **Feature accuracy** | Exact — dynamics model predicts the actual pre-pool features | Approximate — NN lookup returns *similar* image |
| **Reward accuracy** | Exact — same classifier, same features | Approximate — classifier sees NN-lookup images, not "true" images |
| **Sim speed** | Fast — no ResNet, no image storage | Slower — NN lookup + ResNet encoding on retrieved images |
| **Memory** | Lower — no raw images stored | ~300MB for image library (3118 × 128×128×3 × 2 cameras) |
| **Dyna integration** | Separate sim batch processed with `is_encoded` | Sim and real batches can be mixed freely |
| **Sim→Real switching** | Auto-detect handles format change transparently | Fully transparent — same format |
| **Risk** | Pre-pool feature space is high-dim (16384); dynamics model may struggle | NN lookup error compounds; reward classifier sees "wrong" images |

### 5.2 Recommendation

**Start with Plan B** (simpler, zero SAC changes, faster to implement and validate). If the NN lookup approximation is insufficient (which we can measure), **switch to Plan A** for better accuracy.

Plan B gives us a working end-to-end system quickly. Plan A is the performance optimization.

### 5.3 What to Measure to Decide

| Metric | How to measure | If bad → |
|--------|---------------|----------|
| NN lookup error | For each demo transition, predict z_next with dynamics model, look up image, re-encode through ResNet, compare to actual z_next | Switch to Plan A |
| Reward accuracy | Compare reward classifier output on NN-lookup images vs original images for same transitions | Switch to Plan A |
| SAC training stability | Train SAC in sim, monitor Q-value divergence | Tune rollout length; switch to Plan A |
| Sim pre-training benefit | Compare learning curves: sim pre-trained vs random init, both fine-tuned on real | If no benefit, investigate both plans |

---

## 6. Handling the Limitations

### 6.1 Distribution Shift (Both Plans)

Same mitigations:
1. **Ensemble uncertainty**: K=5 dynamics models. Stop rollout when predictions disagree.
2. **Short rollout horizons**: 1-5 steps. Even 1-step imagination helps.
3. **Continuous model improvement**: Retrain dynamics on demo + online data periodically.

### 6.2 Force/Torque Prediction (Both Plans)

Forces/torques (6 of 19 proprio dims) are hard without physics. The dynamics model learns patterns from demo data. Real-world fine-tuning corrects value errors.

### 6.3 Plan A Specific: High-Dim Feature Space

Pre-pool features are 8192 per camera (16384 total). Options:
- PCA to reduce dimensionality, inverse PCA to reconstruct `(4,4,512)` for output
- Train dynamics on full 16384-dim (need larger model)
- Use a lightweight autoencoder on the pre-pool features

### 6.4 Plan B Specific: NN Lookup Approximation

The retrieved image's encoding differs from predicted z_next.
- Demo coverage provides ~3118 reference points — dense within task workspace
- SAC handles observation noise natively
- Reward classifier sees real images (valid, just not "true" for this state)

---

## 7. Implementation Plan

### Phase 1: Shared Infrastructure

1. **Train dynamics model** on existing PCA-encoded data (works for Plan B; Plan A may need re-encoding later)
2. **Build Environment Router** (shared by both plans)
3. **Validate dynamics model**: roll out demo trajectories, compare predicted vs actual states

### Phase 2: Plan B (Image Lookup — implement first)

4. **Build ImageLookup** table from demo data
5. **Build LatentSimEnv** (Plan B version — returns real images)
6. **Wrap sim env** with existing `MultiCameraBinaryRewardClassifierWrapper` (zero changes)
7. **Integration test**: SAC actor loop against sim env via router
8. **Measure**: NN lookup error, reward accuracy, training stability

### Phase 3: Plan A (Latent Passthrough — implement if needed)

9. **Re-encode demo data** in pre-pool feature space `(4,4,512)` (or PCA-reduced with inverse mapping)
10. **Retrain dynamics model** in pre-pool space
11. **Add shape auto-detect** to `EncodingWrapper` (~5 lines)
12. **Build LatentRewardClassifierWrapper** (calls classifier with `classify_encoded=True`)
13. **Build LatentSimEnv** (Plan A version — returns pre-pool features)
14. **Test**: separate sim/real buffers, SAC trains on both
15. **Compare** Plan A vs Plan B on sim pre-training benefit

### Phase 4: End-to-End Evaluation

16. Pre-train in sim, fine-tune on real
17. Compare learning curves: Plan A vs Plan B vs no sim
18. Measure real-world steps to reach X% success rate

---

## 8. What Changed from v2

| Aspect | v2 | v3 | Why |
|--------|----|----|-----|
| Dynamics output | `(z_next, s_next, reward)` | `(z_next, s_next)` | Reward prediction unreliable. Not the dynamics model's job. |
| Reward source | Learned reward head | Existing classifier (Plan B: unchanged; Plan A: adapted with `classify_encoded`) | Battle-tested, already trained on 200+ examples. |
| Observation format | Encoded features only | Two options: pre-pool features (Plan A) or real images via NN lookup (Plan B) | Flexibility based on accuracy needs. |
| SAC modifications | Required encoder bypass | Plan A: ~5 lines auto-detect. Plan B: **zero**. | Minimal or no invasion. |
| Sim↔Real switching | Not addressed | Environment Router | Enables training lifecycle management. |
| Implementation strategy | Single plan | Two plans, implement B first, A if needed | De-risks the project. |

---

## Appendix: Observation Shapes

| Stage | `state` | `wrist_1` | `wrist_2` |
|-------|---------|-----------|-----------|
| Real env output | `(1,19)` f32 | `(1,128,128,3)` u8 | `(1,128,128,3)` u8 |
| **Sim env Plan A** | `(1,19)` f32 | `(1,4,4,512)` f32 | `(1,4,4,512)` f32 |
| **Sim env Plan B** | `(1,19)` f32 | `(1,128,128,3)` u8 | `(1,128,128,3)` u8 |
| Replay buffer (real) | `(1,19)` | `(128,128,3)` u8 | `(128,128,3)` u8 |
| Replay buffer (Plan A sim) | `(1,19)` | `(4,4,512)` f32 | `(4,4,512)` f32 |
| Replay buffer (Plan B sim) | `(1,19)` | `(128,128,3)` u8 | `(128,128,3)` u8 |
| Inside SAC (after encoder) | `(B,256)` f32 | `(B,256)` f32 | — (concatenated) |

Plan B: sim and real observations are **indistinguishable** at every stage.
Plan A: sim and real observations differ in shape but produce **identical features** after the encoder.
