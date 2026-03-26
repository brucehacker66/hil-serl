# Learned Simulator v2: Lightweight Latent Dynamics for HIL-SERL

> **Core idea**: The SAC agent in HIL-SERL never sees raw pixels — it sees 256-dim ResNet-10 feature vectors per camera + a flat proprioception vector. We can learn a simple MLP that predicts the next (features, proprio, reward) given the current (features, proprio, action). This MLP *is* the simulator. No rendering, no world model, no physics engine.

---

## 1. Why This Works

### What SAC Actually Operates On

After the observation pipeline processes raw data, the SAC actor and critic receive:

```
Encoded observation (per timestep):
  resnet_features_wrist_1:  (256,)  float  ← frozen pretrained ResNet-10
  resnet_features_wrist_2:  (256,)  float  ← frozen pretrained ResNet-10
  proprio_state:            (19,)   float  ← [tcp_pose(6), tcp_vel(6), tcp_force(3), tcp_torque(3), gripper_pose(1)]
                                              (after Quat2Euler + RelativeFrame + SERLObsWrapper)

Total input to actor/critic MLP: 256 + 256 + 19 = 531 dimensions
```

The ResNet-10 is **frozen** (pretrained on ImageNet, weights never updated by SAC). This means the visual encoding is a fixed, deterministic function. Two similar-looking frames produce nearby 256-dim vectors. The SAC agent learns entirely in this representation space.

### The Key Insight

If we can predict how this 531-dim vector changes when we apply an action, we don't need to render any images. We just need:

```
f(z_t, s_t, a_t) → (z_{t+1}, s_{t+1}, r_{t+1})

where:
  z_t = concat(resnet(wrist_1_t), resnet(wrist_2_t))  — 512-dim visual features
  s_t = proprio_state_t                                 — 19-dim proprioception
  a_t = action_t                                         — 6-dim (xyz + rotation deltas)
  r_t = reward (0 or 1)                                 — binary sparse
```

This is a standard regression problem: 537 inputs → 532 outputs (512 + 19 + 1). An MLP can learn this from the ~1559 transitions we already have in the demo data.

### Why the Latent Space Is Smooth Enough

The frozen ResNet-10 was pretrained on ImageNet — it produces smooth, continuous feature vectors. Small changes in the scene (gripper moves 1mm) produce small changes in the feature vector. This means:
- The dynamics function `f` is smooth and well-behaved
- An MLP can approximate it without needing massive capacity
- Interpolation between demo states is meaningful (unlike raw pixel space)

---

## 2. Architecture

### 2.1 Data Preparation

From the existing demo pickle file, extract the representation-space transitions:

```python
# Offline: run once before training
encoder = load_pretrained_resnet10()  # frozen, same weights as SAC uses

transitions = []
for demo_transition in demo_data:
    obs = demo_transition['observations']
    next_obs = demo_transition['next_observations']

    # Encode images through the SAME frozen ResNet the SAC agent uses
    z_t = concat(encoder(obs['wrist_1']), encoder(obs['wrist_2']))          # (512,)
    z_next = concat(encoder(next_obs['wrist_1']), encoder(next_obs['wrist_2']))  # (512,)

    s_t = obs['state']           # (19,) — already processed by SERLObsWrapper
    s_next = next_obs['state']   # (19,)

    a_t = demo_transition['actions']    # (6,)
    r_t = demo_transition['rewards']    # scalar

    transitions.append((z_t, s_t, a_t, z_next, s_next, r_t))
```

### 2.2 Dynamics Model

A small MLP that predicts residuals (delta) rather than absolute next states, since consecutive states are very similar:

```python
class LatentDynamicsModel(nn.Module):
    """Predicts: (z_{t+1}, s_{t+1}, reward) given (z_t, s_t, a_t)"""

    @nn.compact
    def __call__(self, z_t, s_t, a_t):
        x = jnp.concatenate([z_t, s_t, a_t], axis=-1)  # (537,)

        # Dynamics trunk
        x = nn.Dense(512)(x)
        x = nn.relu(x)
        x = nn.LayerNorm()(x)
        x = nn.Dense(512)(x)
        x = nn.relu(x)
        x = nn.LayerNorm()(x)
        x = nn.Dense(512)(x)
        x = nn.relu(x)

        # Visual feature delta (residual prediction)
        dz = nn.Dense(512)(x)          # predict change in visual features
        z_next = z_t + dz              # residual connection

        # Proprioception prediction
        # For tcp_pose, tcp_vel: predict delta. For force/torque: predict absolute.
        ds = nn.Dense(19)(x)           # predict change in proprio
        s_next = s_t + ds              # residual connection

        # Reward head (binary classification)
        r_logit = nn.Dense(1)(x)       # single logit for sigmoid

        return z_next, s_next, r_logit
```

**Why residual prediction?** Between two consecutive timesteps at 10-30Hz, the visual features and proprio state change very little. Predicting the small delta is much easier than predicting the absolute next state. The model only needs to learn "what changes" — and most of the 512-dim visual vector stays nearly constant.

### 2.3 Training the Dynamics Model

```python
def dynamics_loss(params, batch):
    z_t, s_t, a_t, z_next_true, s_next_true, r_true = batch

    z_next_pred, s_next_pred, r_logit = model.apply(params, z_t, s_t, a_t)

    # State prediction loss (MSE)
    z_loss = jnp.mean((z_next_pred - z_next_true) ** 2)
    s_loss = jnp.mean((s_next_pred - s_next_true) ** 2)

    # Reward prediction loss (binary cross-entropy)
    r_loss = optax.sigmoid_binary_cross_entropy(r_logit, r_true).mean()

    return z_loss + s_loss + r_loss
```

With ~1559 transitions, this model trains in minutes on a single GPU. Use 80/20 train/val split. Standard augmentation: add small Gaussian noise to inputs to improve generalization beyond demo distribution.

### 2.4 Simulated Environment

Wrap the dynamics model as a Gymnasium-compatible environment so it's a drop-in replacement:

```python
class LatentSimEnv(gym.Env):
    """Simulated environment operating in latent/representation space."""

    def __init__(self, dynamics_model, demo_data, encoder, max_steps=100):
        self.dynamics = dynamics_model
        self.demo_starts = [encode(d[0]) for d in demo_episodes]  # starting states from demos
        self.encoder = encoder  # frozen ResNet-10
        self.max_steps = max_steps

    def reset(self):
        # Sample a starting state from demo data (with small perturbation)
        idx = np.random.randint(len(self.demo_starts))
        self.z_t, self.s_t = self.demo_starts[idx]
        self.z_t += np.random.normal(0, 0.01, size=self.z_t.shape)  # small noise
        self.s_t += np.random.normal(0, 0.001, size=self.s_t.shape)
        self.step_count = 0

        return self._make_obs()

    def step(self, action):
        # Run dynamics model
        z_next, s_next, r_logit = self.dynamics(self.z_t, self.s_t, action)

        reward = int(jax.nn.sigmoid(r_logit) > 0.5)
        self.z_t, self.s_t = z_next, s_next
        self.step_count += 1
        done = reward == 1 or self.step_count >= self.max_steps

        return self._make_obs(), reward, done, False, {}

    def _make_obs(self):
        # Return observation in the same format SAC expects,
        # but with encoded features instead of raw images.
        # The SAC agent's encoder will be bypassed (identity) in sim mode.
        return {
            'state': self.s_t.reshape(1, 19),
            'wrist_1_encoded': self.z_t[:256].reshape(1, 256),
            'wrist_2_encoded': self.z_t[256:].reshape(1, 256),
        }
```

### 2.5 Integration Options with SAC

**Option A: Dyna-style buffer augmentation (simplest)**

Keep the existing SAC code unchanged. Run the sim env in a loop, collect transitions into an `imagined_buffer`, and mix them into the learner's training batches alongside demo and online buffers:

```python
# In learner loop:
real_batch = next(replay_iterator)          # 33% real online data
demo_batch = next(demo_iterator)            # 33% demo data
imagined_batch = next(imagined_iterator)    # 33% simulated data
batch = concat_batches(real_batch, demo_batch, imagined_batch)
agent, info = agent.update(batch)
```

This requires encoding the imagined transitions back into the observation format SAC expects. Since the sim already works in encoded space, we skip the ResNet encoder for imagined data.

**Option B: Pre-training in sim, then fine-tuning on real (also simple)**

1. Train the dynamics model on demos
2. Pre-train SAC entirely in the sim env for N steps (fast, no robot needed)
3. Switch to real robot + HIL-SERL for fine-tuning

The pre-trained SAC already has a reasonable policy and value function, so the real-world training converges much faster with fewer random exploratory actions.

---

## 3. Handling the Limitations

### 3.1 Distribution Shift (The Main Risk)

The dynamics model is trained on demo data — it only knows what states and actions look like during successful demonstrations. When the SAC policy explores, it will visit states the model has never seen, and predictions will be unreliable.

**Mitigations:**

1. **Uncertainty estimation**: Train an ensemble of K dynamics models (e.g., K=5). When their predictions disagree, the state is out-of-distribution → stop the imagined rollout and don't add that transition to the buffer.

```python
class EnsembleDynamics:
    def __init__(self, models):  # K models, each trained on different bootstrap sample
        self.models = models

    def predict_with_uncertainty(self, z_t, s_t, a_t):
        predictions = [m(z_t, s_t, a_t) for m in self.models]
        z_nexts = jnp.stack([p[0] for p in predictions])
        uncertainty = jnp.std(z_nexts, axis=0).mean()  # disagreement
        z_next_mean = jnp.mean(z_nexts, axis=0)
        return z_next_mean, uncertainty
```

2. **Short rollout horizons**: Only imagine 1-5 steps ahead. The model is most accurate for single-step predictions; errors compound over longer rollouts. Even 1-step imagination (Dyna-1) helps the critic learn value faster.

3. **Continuous model improvement**: As real-world training collects new transitions (including failures and human corrections), retrain the dynamics model periodically. The model improves as the real data distribution grows.

```python
# Every N real-world steps:
dynamics_training_data = demo_buffer + online_buffer  # growing pool
dynamics_model = retrain(dynamics_training_data)
```

### 3.2 Reward Prediction Accuracy

The reward is sparse and binary (0 almost always, 1 only at task completion). The dynamics model's reward head will see very few positive examples in 20 demos (~20 transitions with reward=1 out of 1559).

**Mitigations:**

1. **Use the existing reward classifier directly**: Instead of learning reward in latent space, decode the latent features to check whether they match the success condition. Since the reward classifier also uses ResNet features, we can train a small "latent reward classifier" that maps z → reward, trained on the same positive/negative examples used for the original classifier.

2. **Class-balanced sampling**: Oversample the rare reward=1 transitions during dynamics model training.

3. **Separate reward model**: Don't make the dynamics model predict reward at all. Instead, train a separate classifier: `reward_model(z_t) → {0, 1}`. This can be trained on the reward classifier training data (the positive/negative examples collected via `record_success_fail.py`), encoded through ResNet.

### 3.3 Force/Torque Prediction

Forces and torques are inherently hard to predict without physics simulation. But they are only 6 of the 19 proprio dimensions, and for the approach phase, they're near-zero.

**Pragmatic approach**: Predict force/torque as zero during imagined rollouts, or use the average force profile from demos. The SAC agent can learn the value function primarily from visual features and position — then the real-world fine-tuning phase corrects any value errors related to force feedback.

---

## 4. Online Co-Learning: The Full Loop

The most powerful use of this simulator is **synchronous co-learning**: the dynamics model improves alongside the policy, creating a virtuous cycle.

```
┌──────────────────────────────────────────────────────────────────┐
│                     TRAINING LOOP                                │
│                                                                  │
│  ┌─────────────┐     ┌──────────────┐     ┌──────────────────┐  │
│  │ Real Actor   │────>│ Online Buffer │────>│                  │  │
│  │ (Franka)     │     └──────────────┘     │   SAC Learner    │  │
│  └─────────────┘                           │                  │  │
│                                            │  Trains on:      │  │
│  ┌─────────────┐     ┌──────────────┐     │  - demo batch     │  │
│  │ Demo Data    │────>│ Demo Buffer  │────>│  - online batch   │  │
│  │ (20 demos)   │     └──────────────┘     │  - imagined batch │  │
│  └─────────────┘                           │                  │  │
│                                            └────────┬─────────┘  │
│  ┌─────────────┐     ┌──────────────┐              │             │
│  │ Sim Actor    │────>│ Imagined Buf │──────────────┘             │
│  │ (MLP dynamics│     └──────────────┘                           │
│  │  model)      │              ▲                                 │
│  └──────┬──────┘              │                                  │
│         │            ┌────────┴───────┐                          │
│         └───────────>│ Dynamics Model  │<── retrain periodically  │
│                      │ (trained on     │    from demo + online    │
│                      │  all real data) │    buffers               │
│                      └────────────────┘                          │
└──────────────────────────────────────────────────────────────────┘
```

**Timeline during a training session:**

1. **t=0**: Dynamics model trained on 20 demos (1559 transitions). SAC pre-trained in sim for ~10K imagined steps.
2. **t=early**: Real actor starts. Policy is already decent from pre-training, so fewer random actions. Human intervenes less. New real transitions flow to online buffer.
3. **t=periodic**: Dynamics model retrained on demo + online data. Sim accuracy improves for states the policy actually visits. More imagined transitions become trustworthy.
4. **t=later**: Policy converges. Imagined transitions from well-modeled regions accelerate critic learning. Real transitions from novel regions (failures, edge cases) fill in the dynamics model's gaps.

---

## 5. Implementation Plan

### Step 1: Extract Latent Dataset (~1 day)

- Load demo pickle, pass all images through the frozen ResNet-10
- Save the encoded dataset: `[(z_t, s_t, a_t, z_{t+1}, s_{t+1}, r_t), ...]`
- Verify encoding matches what SAC would produce (use the same ResNet checkpoint and preprocessing)

### Step 2: Train Dynamics Model (~1-2 days)

- Implement the MLP dynamics model in Flax (consistent with the rest of the codebase)
- Train on encoded demo data
- Validate: given a demo trajectory's start state, roll out with demo actions, compare predicted vs actual latent trajectories
- Metric: MSE on held-out transitions, multi-step rollout divergence

### Step 3: Build Sim Env + Dyna Integration (~2-3 days)

- Wrap dynamics model as LatentSimEnv (Gymnasium-compatible)
- Add imagined rollout loop to the SAC learner
- Implement the observation bypass so SAC skips the ResNet encoder for imagined data
- Test: SAC trains in pure sim, verify it learns *something* (doesn't need to be perfect)

### Step 4: End-to-End Test (~1-2 days)

- Run the full co-learning loop: real actor + sim actor + learner
- Compare learning curves: with sim vs without sim
- Measure: number of real-world steps to reach X% success rate

**Total estimated engineering effort: ~1-2 weeks**

---

## 6. What Could Go Wrong (and Fallbacks)

| Risk | Likelihood | Fallback |
|------|-----------|----------|
| Dynamics model doesn't generalize beyond demo states | Medium | Use ensemble uncertainty to filter; limit to 1-step imagination; rely more on real data |
| ResNet features are too high-dimensional for MLP to predict well | Low | Reduce feature dim with PCA (512→128); predict in PCA space |
| Reward prediction is unreliable | Medium | Use separate latent reward classifier trained on reward classifier data |
| Imagined transitions hurt SAC (worse than no sim) | Low | Tune the real:imagined ratio; use only for pre-training, not co-learning |
| 1559 transitions not enough to train dynamics model | Medium | Collect 5-10 more demos (~500 more transitions); augment with noise |

---

## 7. Background: Flax and Dyna

### 7.1 What is Flax?

**Flax** is a neural network library for JAX, developed by Google. It plays the same role as PyTorch's `torch.nn` — it provides building blocks (`nn.Dense`, `nn.Conv`, `nn.Module`) for defining neural networks — but it's built on JAX instead of PyTorch.

The HIL-SERL codebase uses **JAX + Flax** for all neural networks (SAC actor, critic, ResNet encoder, reward classifier). This is why the dynamics model in this design also uses Flax — it keeps everything in the same framework.

**Key differences from PyTorch:**

| Concept | PyTorch | Flax/JAX |
|---------|---------|----------|
| Parameters | Stored inside the model object (`model.weight`) | Stored externally as a dict (`params`), passed to `model.apply(params, x)` |
| Forward pass | `model(x)` | `model.apply(params, x)` |
| Gradients | `loss.backward()` + `optimizer.step()` | `jax.grad(loss_fn)(params)` + `optax.update()` |
| Random numbers | `torch.randn()` (global state) | `jax.random.normal(key)` (explicit key, no global state) |
| GPU acceleration | Eager by default, `torch.compile` optional | JIT-compiled by default via `@jax.jit` |
| Mutability | Models are mutable objects | Everything is immutable (functional style) |

**The `nn.compact` pattern** (used in our dynamics model):

```python
class LatentDynamicsModel(nn.Module):
    @nn.compact
    def __call__(self, z_t, s_t, a_t):
        x = nn.Dense(512)(x)  # Flax creates the weight matrix lazily on first call
        ...
```

In Flax, `@nn.compact` lets you define layers inline (like PyTorch's `nn.Sequential`) rather than declaring them in `__init__` and using them in `forward`. The layers are created automatically on the first forward pass. This is just syntactic convenience — the model works the same either way.

**Why JAX/Flax instead of PyTorch?** JAX has two advantages for RL:
1. **`jax.jit`** compiles entire training steps (loss + gradient + optimizer update) into a single fused GPU kernel, making SAC updates very fast.
2. **`jax.vmap`** vectorizes operations across batch dimensions automatically, which is useful for ensemble models (run K dynamics models in parallel with one line of code).

Since HIL-SERL already uses JAX/Flax, our dynamics model must also use Flax to share the same parameter handling, optimizers, and JIT compilation pipeline.

### 7.2 What is Dyna, and Why Do We Need It?

**Dyna** is a model-based RL framework introduced by Richard Sutton in 1991. The core idea is simple: **use a learned model to generate synthetic experience, and train the RL agent on a mix of real and synthetic data**.

#### The Problem Dyna Solves

In standard model-free RL (what HIL-SERL does now), the agent can only learn from transitions it physically collects:

```
Real robot step → one transition (s, a, s', r) → one gradient update
```

This is slow because:
- Each real step takes ~30-100ms (robot control loop)
- The agent needs thousands of transitions to converge
- Most early transitions are "wasted" on random exploration

**Dyna says**: after collecting a real transition, *also* generate K synthetic transitions from the learned model, and train on all of them:

```
Real robot step → one real transition
                  + K imagined transitions (from dynamics model)
                  → (1 + K) gradient updates per real step
```

This multiplies the learning speed by (1 + K) without requiring more real-world interaction.

#### Dyna in Pictures

```
                    Standard RL (current HIL-SERL)
                    ─────────────────────────────

    ┌─────────┐   real transition   ┌──────────────┐
    │  Real    │ ─────────────────> │              │
    │  Robot   │                    │  SAC Learner │
    │          │ <───────────────── │              │
    └─────────┘   updated policy   └──────────────┘

    Learning rate: 1 gradient update per real step


                    Dyna RL (proposed)
                    ──────────────────

    ┌─────────┐   real transition   ┌──────────────┐
    │  Real    │ ─────────────────> │              │
    │  Robot   │                    │  SAC Learner │
    │          │ <───────────────── │              │
    └─────────┘   updated policy   └──────┬───────┘
                                          │ also trains on
    ┌─────────┐   K imagined transitions  │
    │ Dynamics │ ─────────────────────────>│
    │ Model    │                           │
    │ (MLP)    │ <── gets better as more ──┘
    └─────────┘     real data arrives

    Learning rate: (1 + K) gradient updates per real step
```

#### Why Dyna Specifically Fits Our Design

Our dynamics model operates in the same latent space as the SAC agent. This makes Dyna integration trivial — imagined transitions have exactly the same format as real transitions, so they can be mixed directly into the SAC training batch.

The connection to HIL-SERL's existing architecture is clean:

```python
# CURRENT HIL-SERL learner loop (from train_rlpd.py):
batch = concat_batches(
    next(replay_iterator),    # 50% online data
    next(demo_iterator),      # 50% demo data
)
agent, info = agent.update(batch)

# PROPOSED Dyna extension:
batch = concat_batches(
    next(replay_iterator),    # 33% online data
    next(demo_iterator),      # 33% demo data
    next(imagined_iterator),  # 33% imagined data  ← NEW
)
agent, info = agent.update(batch)
```

That's it. The SAC update function doesn't change at all. It sees a batch of transitions and computes gradients — it doesn't know or care whether those transitions came from the real robot, human demos, or the dynamics model.

#### Historical Context

Dyna was originally proposed for tabular RL (small discrete state/action spaces). The modern version we're using — applying it to continuous control with neural network function approximators and learned dynamics models — is sometimes called **MBPO** (Model-Based Policy Optimization, Janner et al., 2019). MBPO showed that even imperfect dynamics models help, as long as you:
1. Keep imagined rollouts short (1-5 steps) to limit compounding errors
2. Use uncertainty estimation to filter out unreliable predictions
3. Mix real data to ground the learning in reality

These are exactly the mitigations described in Section 3 of this document.

#### Dyna vs. Pre-Training vs. Planning

| Approach | When model is used | How it helps |
|----------|-------------------|-------------|
| **Pre-training** (Option B in Section 2.5) | Before real training starts | Gives SAC a warm start; reduces early random exploration |
| **Dyna** (Option A in Section 2.5) | During real training, continuously | Multiplies learning speed throughout training |
| **Planning** (e.g., MPC/MPPI) | At action selection time | Uses model to look ahead and pick the best action sequence |

We focus on Dyna because it's the simplest to integrate (just add a buffer) and directly reduces the number of real-world steps needed. Pre-training can be layered on top. Planning (MPPI) would require changing the SAC actor, which is more invasive.

---

## 8. Extensions (Future Work, Not Required Now)

- **GS-augmented training data**: Reconstruct the workspace with 3DGS, render the demos from perturbed viewpoints, encode through ResNet, and add to the dynamics training set. This multiplies data without collecting more demos.
- **Latent imagination for the reward classifier**: Train the reward classifier directly on ResNet features (it already uses ResNet internally), enabling reward evaluation in latent space without any decoding.
- **Action-conditioned feature prediction with attention**: Replace the MLP with a small Transformer that attends over the last K latent states, capturing temporal patterns better.
- **Transfer across tasks**: If the dynamics model learns general Franka kinematics in feature space, parts of it (the proprio prediction) transfer to new tasks. Only the visual dynamics head needs retraining.
