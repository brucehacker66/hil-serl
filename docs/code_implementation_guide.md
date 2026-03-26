# HIL-SERL: Code Implementation Guide

A detailed walkthrough of how the HIL-SERL paper's methods are implemented in code. This guide assumes limited RL background and explains every component from first principles.

---

## Table of Contents

1. [High-Level Overview](#1-high-level-overview)
2. [Background: What is Reinforcement Learning?](#2-background-what-is-reinforcement-learning)
3. [The SAC Algorithm (Core RL Method)](#3-the-sac-algorithm-core-rl-method)
4. [RLPD: Mixing Demonstrations with Online Data](#4-rlpd-mixing-demonstrations-with-online-data)
5. [Human-in-the-Loop Interventions](#5-human-in-the-loop-interventions)
6. [Reward Classifier (Learned Reward Function)](#6-reward-classifier-learned-reward-function)
7. [Network Architectures](#7-network-architectures)
8. [The Environment: Observation and Action Spaces](#8-the-environment-observation-and-action-spaces)
9. [Data Pipeline (End-to-End)](#9-data-pipeline-end-to-end)
10. [Inference Pipeline (End-to-End)](#10-inference-pipeline-end-to-end)
11. [The Async Actor-Learner Architecture](#11-the-async-actor-learner-architecture)
12. [Safety: Impedance Control and Reference Limiting](#12-safety-impedance-control-and-reference-limiting)
13. [Hybrid Action Spaces (Learned Gripper)](#13-hybrid-action-spaces-learned-gripper)
14. [Data Augmentation](#14-data-augmentation)
15. [Putting It All Together](#15-putting-it-all-together)

---

## 1. High-Level Overview

HIL-SERL trains a robot to perform manipulation tasks (e.g., inserting a RAM stick into a motherboard) using three ingredients:

1. **A small set of human demonstrations** (~20 episodes) recorded via a spacemouse
2. **Online reinforcement learning** (the robot practices the task and learns from rewards)
3. **Human-in-the-loop corrections** (a human can intervene with the spacemouse during training to correct the robot)

The core algorithm is **SAC (Soft Actor-Critic)** enhanced with **RLPD (Reinforcement Learning with Prior Data)**, which mixes demonstration data with the robot's own experience. Rewards come from a **learned binary classifier** that looks at camera images to determine task success.

The system runs as two separate processes:
- **Actor** (on the robot): rolls out the policy, collects data, accepts human interventions
- **Learner** (on a GPU machine): trains the neural networks from the collected data

These communicate over the network using the `agentlace` library.

---

## 2. Background: What is Reinforcement Learning?

In RL, an **agent** (the robot) interacts with an **environment** (the physical world) in a loop:

```
Agent observes state s → picks action a → Environment returns next state s', reward r
```

The goal is to learn a **policy** π(a|s) — a function that maps observations to actions — that maximizes cumulative discounted reward:

```
J = E[r_0 + γ*r_1 + γ²*r_2 + ...]
```

where γ (gamma) is the **discount factor** (0.97 in this codebase), which makes the agent care slightly less about rewards far in the future.

Key concepts you'll see in the code:
- **Transition**: A single (s, a, s', r, done) tuple — one step of interaction
- **Replay buffer**: A large array storing past transitions for training
- **Batch**: A random sample of transitions from the replay buffer, used for one gradient update
- **Episode**: A complete attempt at the task, from reset to termination

---

## 3. The SAC Algorithm (Core RL Method)

SAC is the core RL algorithm. It maintains three neural networks:

| Network | Purpose | Code Location |
|---------|---------|---------------|
| **Actor (Policy)** | Given an observation, outputs which action to take | `serl_launcher/agents/continuous/sac.py` |
| **Critic (Q-function)** | Given an observation + action, estimates how good that action is | Same file |
| **Temperature (α)** | A learnable scalar that balances exploration vs exploitation | Same file |

### 3.1 The Critic: "How good is this action?"

The critic network Q(s, a) estimates the expected future reward if you take action `a` in state `s` and then follow the current policy. It's trained via the **Bellman equation**:

```
Q_target(s, a) = r + γ * (1 - done) * min(Q_target_1(s', a'), Q_target_2(s', a'))
```

In plain English: "The value of taking action `a` in state `s` equals the immediate reward `r` plus the discounted value of the best action in the next state."

**Code** (`sac.py:149-207`):

```python
def critic_loss_fn(self, batch, params, rng):
    # 1. Sample what action the current policy would take in the NEXT state
    next_actions, next_actions_log_probs = self._compute_next_actions(batch, rng)

    # 2. Ask the TARGET critic "how good are those next actions?"
    target_next_qs = self.forward_target_critic(
        batch["next_observations"], next_actions, rng=rng
    )  # shape: (2, batch_size) — two critic networks

    # 3. Take the MINIMUM of the two critics (pessimistic estimate, prevents overestimation)
    target_next_min_q = target_next_qs.min(axis=0)

    # 4. Compute the Bellman target
    target_q = batch["rewards"] + self.config["discount"] * batch["masks"] * target_next_min_q
    # "masks" = 1 - done. If done=True, mask=0, so future rewards are ignored.

    # 5. Ask the CURRENT critic "how good do you think the taken actions were?"
    predicted_qs = self.forward_critic(
        batch["observations"], batch["actions"], rng=rng, grad_params=params
    )

    # 6. Loss = how wrong was the critic? (mean squared error)
    critic_loss = jnp.mean((predicted_qs - target_q) ** 2)
```

**Why two critics?** This is called "clipped double Q-learning." Q-learning tends to overestimate values. By maintaining two independent critics and taking the minimum, we get a more conservative (and more stable) estimate.

**What are "target" critics?** Target networks are slow-moving copies of the critics, updated via exponential moving average (EMA). This prevents the critic from chasing a moving target:

```python
# sac.py:311 — soft target update after each critic update
target_params = τ * current_params + (1 - τ) * target_params
# τ = 0.005 (soft_target_update_rate), so target changes very slowly
```

### 3.2 The Actor (Policy): "What action should I take?"

The actor is a neural network that outputs a **probability distribution** over actions (a Gaussian), not a single action. This is key for exploration — early in training, the distribution is wide (exploring many actions); later, it narrows to the best actions.

The actor's objective: pick actions that the critic thinks are good, while maintaining randomness (entropy) for exploration:

```
Actor loss = -E[ Q(s, a) - α * log π(a|s) ]
```

**Code** (`sac.py:209-237`):

```python
def policy_loss_fn(self, batch, params, rng):
    temperature = self.forward_temperature()  # α — the entropy weight

    # 1. Sample actions from the current policy
    action_distributions = self.forward_policy(
        batch["observations"], rng=policy_rng, grad_params=params
    )
    actions, log_probs = action_distributions.sample_and_log_prob(seed=sample_rng)

    # 2. Ask the critic: "how good are these sampled actions?"
    predicted_qs = self.forward_critic(batch["observations"], actions, rng=critic_rng)
    predicted_q = predicted_qs.mean(axis=0)  # average over the 2 critics

    # 3. Actor objective: maximize Q-value while maintaining entropy
    actor_objective = predicted_q - temperature * log_probs
    # log_probs is negative for wide distributions → subtracting it encourages exploration

    actor_loss = -jnp.mean(actor_objective)  # negate because we minimize losses
```

### 3.3 The Temperature (α): "How much should I explore?"

The temperature α automatically tunes itself to maintain a target entropy level. If the policy becomes too deterministic (low entropy), α increases to encourage more exploration. If the policy is too random, α decreases.

**Code** (`sac.py:239-250`):

```python
def temperature_loss_fn(self, batch, params, rng):
    next_actions, next_actions_log_probs = self._compute_next_actions(batch, rng)
    entropy = -next_actions_log_probs.mean()

    # Lagrange penalty: push entropy toward target
    temperature_loss = self.temperature_lagrange_penalty(entropy, grad_params=params)
```

The target entropy is set to `-action_dim / 2` by default (e.g., -3 for 6D actions). This is implemented as a **Lagrange multiplier** in `networks/lagrange.py` — a constrained optimization technique that keeps α non-negative via softplus parameterization.

### 3.4 The Full Update Step

Every training step, the learner:
1. Samples a batch of transitions from the replay buffer
2. Computes critic loss, actor loss, and temperature loss
3. Updates all three networks via gradient descent
4. Soft-updates the target critic

**Code** (`sac.py:259-325`):

```python
def update(self, batch, networks_to_update={"actor", "critic", "temperature"}):
    # Apply data augmentation (random crops) to images
    batch = self.config["augmentation_function"](batch, aug_rng)

    # Add reward bias (default 0.0, unused in most experiments)
    batch["rewards"] = batch["rewards"] + self.config["reward_bias"]

    # Compute all loss functions
    loss_fns = {
        "critic": critic_loss_fn,
        "actor": policy_loss_fn,
        "temperature": temperature_loss_fn,
    }

    # Apply gradients for requested networks
    new_state, info = self.state.apply_loss_fns(loss_fns, has_aux=True)

    # Soft target update
    if "critic" in networks_to_update:
        new_state = new_state.target_update(self.config["soft_target_update_rate"])
```

---

## 4. RLPD: Mixing Demonstrations with Online Data

RLPD (Reinforcement Learning with Prior Data) is the key technique that makes HIL-SERL sample-efficient. The idea is simple: **every training batch is 50% demonstration data and 50% online (robot-collected) data**.

This is implemented in the learner loop (`train_rlpd.py:288-338`):

```python
# Create two separate iterators, each sampling half the batch size
replay_iterator = replay_buffer.get_iterator(
    sample_args={"batch_size": config.batch_size // 2, ...}  # online data
)
demo_iterator = demo_buffer.get_iterator(
    sample_args={"batch_size": config.batch_size // 2, ...}  # demo data
)

# In the training loop:
batch = next(replay_iterator)       # 128 online transitions
demo_batch = next(demo_iterator)    # 128 demo transitions
batch = concat_batches(batch, demo_batch, axis=0)  # 256 combined
agent, update_info = agent.update(batch)
```

The `concat_batches` function (`utils/train_utils.py:50-65`) recursively concatenates all arrays (observations, actions, rewards, etc.) along the batch dimension.

**Why this works**: Demonstrations provide a "curriculum" — the critic learns what good behavior looks like from demos, and the actor gets gradient signal toward demonstrated actions. As the policy improves, the online data becomes more useful and the demos prevent catastrophic forgetting.

### CTA Ratio: Extra Critic Updates

The **Critic-to-Actor (CTA) ratio** (default 2) controls how many times the critic is updated per actor update. The learner runs `(cta_ratio - 1)` critic-only updates, then 1 full update of all networks:

```python
# train_rlpd.py:317-338
for critic_step in range(config.cta_ratio - 1):
    batch = concat_batches(next(replay_iterator), next(demo_iterator))
    agent, critics_info = agent.update(
        batch, networks_to_update=frozenset({"critic"})  # critic ONLY
    )

# Then one full update
batch = concat_batches(next(replay_iterator), next(demo_iterator))
agent, update_info = agent.update(
    batch, networks_to_update=frozenset({"critic", "actor", "temperature"})
)
```

**Why?** The critic needs to be accurate before the actor can learn from it. Extra critic updates stabilize training without the overhead of full backprop through the actor.

---

## 5. Human-in-the-Loop Interventions

The key innovation of HIL-SERL is that a human operator can **correct the robot in real-time** during training using a spacemouse. These corrections serve two purposes:
1. They prevent the robot from getting stuck or doing dangerous things
2. They generate additional demonstration data that goes into the demo buffer

### Why This Is NOT Imitation Learning (DAgger)

This distinction is critical. In standard Interactive Imitation Learning (like DAgger), if the robot makes a mistake, the human takes over and the algorithm uses **supervised learning** to force the policy to copy the human's action. This leads to compounding errors because the policy never learns *why* the mistake was bad — it only learns "in this state, output this action."

HIL-SERL uses **Q-learning (dynamic programming)** instead. When a human intervenes:
- The **critic** learns that the states the robot got itself into have **low Q-value** (the robot was heading toward failure)
- The human's corrective actions from those bad states lead to **high Q-value** (task success)
- This creates a "value funnel" — the robot learns to **autonomously recover** from similar bad states in the future, even without human help

This is fundamentally more powerful than behavioral cloning because the robot learns the *value landscape* of the task, not just a mapping from states to actions.

### 5.1 How Interventions Are Captured

The `SpacemouseIntervention` wrapper (`serl_robot_infra/franka_env/envs/wrappers.py:207-263`) wraps the environment and intercepts actions:

```python
class SpacemouseIntervention(gym.ActionWrapper):
    def step(self, action):
        # 1. Read the spacemouse
        new_action, replaced = self.action(action)

        # 2. Execute in environment
        obs, rew, done, truncated, info = self.env.step(new_action)

        # 3. If human intervened, store the human's action in info
        if replaced:
            info["intervene_action"] = new_action
        return obs, rew, done, truncated, info

    def action(self, action):
        expert_action, buttons = self.expert.get_action()

        # Intervention detected if spacemouse moved significantly
        if np.linalg.norm(expert_action) > 0.001:
            replaced = True

        # Handle gripper buttons
        if buttons["left"]:   # close gripper
            expert_action[-1] = -1
        if buttons["right"]:  # open gripper
            expert_action[-1] = 1

        return expert_action if replaced else action, replaced
```

### 5.2 How Interventions Flow into Training

In the actor loop (`train_rlpd.py:177-202`):

```python
next_obs, reward, done, truncated, info = env.step(actions)

# If the human intervened, replace the policy's action with the human's action
if "intervene_action" in info:
    actions = info.pop("intervene_action")  # OVERRIDE the stored action
    intervention_steps += 1

# Build transition with the action that was ACTUALLY executed
transition = dict(
    observations=obs,
    actions=actions,          # human's action if intervened, policy's action otherwise
    next_observations=next_obs,
    rewards=reward,
    masks=1.0 - done,
    dones=done,
)

# ALL transitions go to the online replay buffer
data_store.insert(transition)

# INTERVENED transitions ALSO go to the demo buffer
if already_intervened:
    intvn_data_store.insert(transition)
```

**The Buffer Routing Logic (Crucial Detail):**

This asymmetric routing is the key to why interventions work so well:

- **Robot's flawed transitions** (policy's action, no intervention): go ONLY to the **RL buffer** (`data_store`). The critic learns these states have low value.
- **Human's corrective transitions** (intervention action): go to BOTH the **RL buffer** AND the **demo buffer** (`intvn_data_store`). The critic learns these actions lead to high value.

When a human intervenes, the **human's action** is stored in the transition (not the policy's intended action). Because every batch is 50% demo data, the human's corrections are heavily weighted in training. The critic learns: "the states the robot got into were bad (low Q), but the human's actions from those states were good (high Q)." Through Q-learning's dynamic programming, this value signal propagates backward — the robot learns not just to mimic the correction, but to avoid getting into the bad state in the first place.

Over time, as the policy improves, the human intervenes less, and the demo buffer accumulates a curriculum of corrections from progressively harder failure modes.

---

## 6. Reward Classifier (Learned Reward Function)

Rather than hand-coding a reward function (which is extremely difficult for real-world manipulation), HIL-SERL trains a **binary classifier** on camera images to determine task success.

### 6.1 Data Collection

The operator collects positive (success) and negative (failure) examples using `record_success_fail.py`:

```python
# record_success_fail.py — simplified
while successes < successes_needed:
    obs, _, done, _, info = env.step(zero_action)  # human teleoperates

    if spacebar_pressed:
        success_transitions.append(obs)   # labeled positive
    else:
        failure_transitions.append(obs)   # labeled negative
```

Positive examples: the task is completed (e.g., RAM fully inserted). Negative examples: various failure modes (RAM not inserted, partially inserted, held in wrong position).

### 6.2 Classifier Architecture

The classifier (`networks/reward_classifier.py:17-29`) is a simple binary classifier on top of a frozen pretrained ResNet-10:

```python
class BinaryClassifier(nn.Module):
    encoder_def: nn.Module    # Frozen pretrained ResNet-10

    def __call__(self, x, train=False):
        x = self.encoder_def(x)                    # ResNet-10 features
        x = nn.Dense(256)(x)                        # FC layer
        x = nn.Dropout(rate=0.1)(x, deterministic=not train)
        x = nn.LayerNorm()(x)
        x = nn.relu(x)
        logit = nn.Dense(1)(x)                      # Single logit output
        return logit
```

### 6.3 Classifier Training

Trained with binary cross-entropy (`train_reward_classifier.py:112-127`):

```python
def loss_fn(params, rng):
    logits = classifier.apply(params, batch["observations"], train=True)
    loss = optax.sigmoid_binary_cross_entropy(logits, batch["labels"]).mean()
    accuracy = ((jax.nn.sigmoid(logits) >= 0.5) == batch["labels"]).mean()
    return loss, {"accuracy": accuracy}
```

Data augmentation (random crop) is applied during classifier training to improve robustness.

### 6.4 How the Classifier Provides Rewards During Training

The `MultiCameraBinaryRewardClassifierWrapper` (`franka_env/envs/wrappers.py:36-66`) wraps the environment and replaces its reward with the classifier's prediction:

```python
class MultiCameraBinaryRewardClassifierWrapper(gym.Wrapper):
    def __init__(self, env, reward_classifier_func):
        self.reward_classifier_func = reward_classifier_func

    def compute_reward(self, obs):
        logit = self.reward_classifier_func(obs)
        return int(jax.nn.sigmoid(logit) >= 0.5)  # Binary: 0 or 1

    def step(self, action):
        obs, _, done, truncated, info = self.env.step(action)
        reward = self.compute_reward(obs)
        done = done or (reward == 1)  # Episode ends on success
        return obs, reward, done, truncated, info
```

So during RL training, every step returns reward=0 (task not done) or reward=1 (classifier says success). This **sparse binary reward** is the only learning signal the SAC algorithm receives.

**Why sparse reward + discount works**: With γ=0.97 and a maximum episode length of 100 steps, the discounted return for completing the task at step `t` is `γ^t`. Completing at step 10 gives `0.97^10 ≈ 0.74`, while completing at step 90 gives `0.97^90 ≈ 0.06`. This naturally incentivizes the robot to complete the task **as fast as possible** — no hand-crafted shaping reward needed.

For multi-stage tasks (e.g., USB pickup then insertion), `MultiStageBinaryRewardClassifierWrapper` uses a list of classifiers, triggering each stage's reward sequentially.

---

## 7. Network Architectures

### 7.1 Vision Encoder: ResNet-10

All image observations pass through a ResNet-10 encoder before reaching the policy or critic. The codebase uses a **pretrained** ResNet-10 (trained on ImageNet) with **frozen weights** by default (`encoder_type="resnet-pretrained"`).

**Architecture** (`vision/resnet_v1.py:189-324`):

```
Input: (128, 128, 3) uint8 image
  ↓
Normalize: (pixel / 255 - ImageNet_mean) / ImageNet_std
  ↓
Conv7x7(64, stride=2) → GroupNorm → ReLU → MaxPool3x3(stride=2)
  ↓ (32x32x64)
ResNet Stage 1: 1 block of [Conv3x3(64) → GN → ReLU → Conv3x3(64) → GN + skip]
  ↓ (16x16x128, stride=2)
ResNet Stage 2: 1 block (same pattern, 128 filters)
  ↓ (8x8x256, stride=2)
ResNet Stage 3: 1 block (256 filters)
  ↓ (4x4x512, stride=2)
ResNet Stage 4: 1 block (512 filters)
  ↓ (2x2x512)
SpatialLearnedEmbeddings: Compress spatial dims → (num_features * channels,)
  ↓
Dense(256) → LayerNorm → tanh   (bottleneck)
  ↓
Output: 256-dimensional feature vector
```

**SpatialLearnedEmbeddings** (`resnet_v1.py:81-116`) replaces global average pooling with a learned spatial attention mechanism. It learns a weight kernel of shape (H, W, C, num_features), multiplies element-wise with the feature map, and sums over spatial dimensions. This preserves spatial information better than average pooling.

**Why frozen?** With only ~20 demonstrations and sparse rewards, there isn't enough data to train a vision encoder from scratch without overfitting. The pretrained ResNet-10 provides good general image features. The downstream MLP layers (in actor/critic) fine-tune these features for the specific task.

### 7.2 Actor (Policy) Network

**Architecture** (`networks/actor_critic_nets.py:117-226`):

```
Input: {image_features (256 per camera), proprio_state (flattened)}
  ↓
Concatenate all inputs
  ↓
MLP: Dense(256) → tanh → LayerNorm → Dense(256) → tanh → LayerNorm
  ↓
Two output heads:
  means: Dense(action_dim)   → μ
  log_stds: Dense(action_dim) → log σ, clipped to [log(1e-5), log(5)]
  ↓
TanhSquashedGaussian(μ, σ)  → actions in [-1, 1]
```

The policy outputs a **tanh-squashed Gaussian distribution** (`actor_critic_nets.py:166-175`). This means:
1. Sample z ~ Normal(μ, σ)
2. Apply a = tanh(z) to squash into [-1, 1]
3. The log-probability is adjusted for the tanh transform (needed for the entropy term)

**Encoder stop_gradient** (`actor_critic_nets.py:135`): The policy's encoder has `stop_gradient=True`, meaning image encoder weights are NOT updated by the actor loss. Only the MLP layers after the encoder are updated. This prevents the actor from corrupting the learned visual features.

### 7.3 Critic (Q-function) Network

**Architecture** (`networks/actor_critic_nets.py:44-68`):

```
Input: {image_features, proprio_state, action}
  ↓
Concatenate [encoded_observations, action]
  ↓
MLP: Dense(256) → tanh → LayerNorm → Dense(256) → tanh → LayerNorm
  ↓
Dense(1) → scalar Q-value
```

The system uses an **ensemble of 2 critics** (configurable). Both critics share the same architecture but have different random initializations, so they learn different Q-value estimates. The minimum of the two is used for computing targets (pessimistic estimate).

### 7.4 How Multi-Camera Observations Are Encoded

When there are multiple cameras (e.g., two wrist cameras), each camera image is processed by its own ResNet encoder, producing one 256-dim feature vector per camera. These are concatenated with the proprioceptive state before being fed to the actor/critic MLPs.

The encoder is defined in the `create_pixels` classmethod of each agent (e.g., `sac.py:348-431`), which creates a `MultiImageObsEncoder` that wraps one ResNet per image key.

---

## 8. The Environment: Observation and Action Spaces

### 8.1 Action Space

The robot is controlled in **Cartesian space** (end-effector pose), not joint space. Actions are 7-dimensional:

| Dimension | Meaning | Range | Scale |
|-----------|---------|-------|-------|
| 0-2 | XYZ position delta (meters) | [-1, 1] | × `ACTION_SCALE[0]` (e.g., 0.01) |
| 3-5 | Rotation delta (Rodrigues vector, radians) | [-1, 1] | × `ACTION_SCALE[1]` (e.g., 0.06) |
| 6 | Gripper command | [-1, 1] | Binary: <0 close, >0 open |

The policy outputs actions in [-1, 1] (due to tanh squashing). The environment scales these by `ACTION_SCALE` before applying (`franka_env.py:213-222`):

```python
def step(self, action):
    action = np.clip(action, -1, 1)
    xyz_delta = action[:3]

    # Apply to current position
    nextpos[:3] = currpos[:3] + xyz_delta * self.action_scale[0]

    # Apply rotation via Rodrigues formula
    rotation_delta = action[3:6] * self.action_scale[1]
    nextpos[3:6] = (R.from_rotvec(rotation_delta) * R.from_euler("xyz", currpos[3:6])).as_euler("xyz")
```

For tasks where the gripper is always closed (e.g., RAM insertion), the `GripperCloseEnv` wrapper removes the gripper dimension, reducing actions to 6D.

### 8.2 Observation Space

Observations are a dictionary with two parts:

**Proprioceptive state** (from robot sensors):
```python
"state": {
    "tcp_pose":    (7,)  # [x, y, z, qx, qy, qz, qw] — end-effector pose
    "tcp_vel":     (6,)  # [vx, vy, vz, wx, wy, wz] — velocity
    "gripper_pose": (1,)  # gripper width
    "tcp_force":   (3,)  # force on end-effector [Fx, Fy, Fz]
    "tcp_torque":  (3,)  # torque on end-effector [Tx, Ty, Tz]
}
```

**Images** (from RealSense cameras):
```python
"images": {
    "wrist_1": (128, 128, 3) uint8,  # RGB image, cropped and resized
    "wrist_2": (128, 128, 3) uint8,
}
```

### 8.3 Observation Processing Pipeline

Raw observations pass through several wrappers before reaching the policy:

```
FrankaEnv (raw obs)
  ↓
Quat2EulerWrapper: tcp_pose (7D quat) → (6D euler)
  ↓
RelativeFrame: transforms pose/velocity to end-effector frame
  ↓
SpacemouseIntervention: intercepts actions for human corrections
  ↓
MultiCameraBinaryRewardClassifierWrapper: replaces reward with classifier output
  ↓
SERLObsWrapper: flattens "state" dict → single 1D array, keeps images separate
  ↓
ChunkingWrapper: stacks last N observations (obs_horizon)
  ↓
RecordEpisodeStatistics: tracks episode returns and lengths

Output to policy: {
    "state": (obs_horizon, proprio_dim),  # stacked proprioceptive features
    "wrist_1": (obs_horizon, 128, 128, 3),
    "wrist_2": (obs_horizon, 128, 128, 3),
}
```

The `SERLObsWrapper` (`wrappers/serl_obs_wrappers.py:5-50`) selects which proprioceptive keys to use (configurable via `proprio_keys` in the task config) and concatenates them into a single flat vector.

The `ChunkingWrapper` (`wrappers/chunking.py:34-78`) maintains a sliding window of the last `obs_horizon` observations. This gives the policy temporal context — it can see how the scene has changed over recent timesteps.

### 8.4 The Ego-Centric Relative Action Space

The `RelativeFrame` wrapper (`franka_env/envs/relative_env.py:12-107`) transforms observations and actions from the **robot base frame** to the **end-effector's initial frame at episode start**. This is a critical design choice for **spatial generalization**: because the policy sees and outputs everything relative to where it started, it can succeed even if you move the task setup slightly (e.g., shift the motherboard a few centimeters). The policy is invariant to absolute world coordinates.

On reset, it computes a 4x4 homogeneous transformation matrix from the reset pose. All subsequent observations are expressed relative to this reset pose:

```python
# relative_env.py — on reset:
T_r_o = construct_homogeneous_matrix(reset_pose)  # 4x4 transform
T_r_o_inv = np.linalg.inv(T_r_o)

# On each step — transform observation:
T_b_o = construct_homogeneous_matrix(current_pose)
T_relative = T_r_o_inv @ T_b_o   # pose relative to reset
tcp_vel_relative = transform_matrix_inv @ tcp_vel_base  # velocity in EE frame
```

Actions from the policy (in EE frame) are converted back to base frame before execution:

```python
# relative_env.py — transform action:
action[:6] = transform_matrix @ action[:6]  # EE frame → base frame
```

---

## 9. Data Pipeline (End-to-End)

This section traces a single transition from the robot through the entire system.

### 9.1 Phase 1: Demo Collection (Offline, Before Training)

```
Human teleoperates via spacemouse
  ↓
FrankaEnv captures images from RealSense cameras + robot state
  ↓
record_demos.py stores each transition: {obs, action, next_obs, reward, done}
  ↓
Saved to pickle file: experiments/<task>/demo_data/<task>_20_demos_<timestamp>.pkl
```

### 9.2 Phase 2: Online Data Collection (During Training — Actor Process)

```
1. Actor process starts, loads latest policy weights from learner
   (train_rlpd.py:133-137)

2. Policy selects action:
   obs → ResNet encoder → MLP → Gaussian distribution → sample action
   (sac.py:327-345)

3. SpacemouseIntervention wrapper checks for human input:
   - If human moving spacemouse: override action with human's action
   - If not: use policy's action
   (wrappers.py:219-252)

4. Environment executes action:
   - Sends pose command to Flask server → ROS → robot controller
   - Reads new state from robot sensors
   - Captures camera images, crops, resizes to 128x128
   (franka_env.py:209-237, 254-284)

5. Reward classifier evaluates success:
   - Passes camera images through frozen ResNet + FC classifier
   - Returns 0 (failure) or 1 (success)
   (wrappers.py:47-56)

6. Transition is constructed and inserted:
   transition = {obs, action_executed, next_obs, reward, done, mask}
   → data_store (QueuedDataStore, for ALL transitions)
   → intvn_data_store (only if human intervened)
   (train_rlpd.py:188-202)

7. At episode boundary, actor calls client.update():
   - Queued transitions are serialized and sent to learner via agentlace/ZMQ
   (train_rlpd.py:215)

8. Periodically, transitions are also saved to disk as pickle files
   for checkpointing/resumption
   (train_rlpd.py:218-233)
```

### 9.3 Phase 3: Training (Learner Process)

```
1. Learner receives transitions from actor:
   - Online transitions → replay_buffer (MemoryEfficientReplayBufferDataStore)
   - Intervention transitions → demo_buffer
   (train_rlpd.py:264-268)

2. Demo buffer is pre-loaded with offline demonstrations:
   for path in demo_paths:
       transitions = pickle.load(path)
       demo_buffer.insert(transition)
   (train_rlpd.py:458-466)

3. Sampling: Two iterators draw half-batches:
   replay_batch = replay_buffer.sample(batch_size=128)   # online data
   demo_batch = demo_buffer.sample(batch_size=128)       # demo + intervention data
   full_batch = concat(replay_batch, demo_batch)          # 256 total
   (train_rlpd.py:288-302, 321-323)

4. Memory-efficient sampling reconstructs frame stacks:
   - Buffer stores single frames, not stacked
   - On sample, uses numpy stride_tricks to reconstruct stacked history
   - pack_obs_and_next_obs=True: stores obs[:, :-1] and next_obs[:, 1:]
     in a single contiguous array to save memory
   (memory_efficient_replay_buffer.py:95-167)

5. Batch is placed on GPU via jax.device_put:
   (replay_buffer.py:86-99)

6. Data augmentation (random crop with padding=4):
   - Both observations and next_observations are randomly cropped
   - Different random crops for obs vs next_obs
   (launcher.py:205-230)

7. Agent update:
   - Critic loss → gradient → update critic params
   - Actor loss → gradient → update actor params
   - Temperature loss → gradient → update α
   - Target critic soft update (EMA, τ=0.005)
   (sac.py:259-325)
```

### 9.4 The Replay Buffer in Detail

The `MemoryEfficientReplayBuffer` (`data/memory_efficient_replay_buffer.py`) saves memory by **not duplicating image data** between `observations` and `next_observations`:

Instead of storing:
```
transition_i: {obs_image: [frame_t], next_obs_image: [frame_t+1]}
transition_j: {obs_image: [frame_t+1], next_obs_image: [frame_t+2]}
```

It stores only one copy of each frame and reconstructs stacked observations on-the-fly using numpy stride tricks during sampling. For a buffer with 200,000 transitions and two 128x128x3 cameras, this roughly halves memory usage.

The `_is_correct_index` boolean array tracks which indices are safe to sample from. Indices near episode boundaries or buffer wraparound points are marked invalid to prevent creating transitions that span across episodes.

---

## 10. Inference Pipeline (End-to-End)

When the trained policy is deployed (evaluation mode), the pipeline is simpler:

```
1. Load checkpoint:
   ckpt = checkpoints.restore_checkpoint(path, agent.state, step=eval_step)
   agent = agent.replace(state=ckpt)
   (train_rlpd.py:75-80)

2. Reset environment:
   obs, _ = env.reset()
   - Robot moves to reset pose (with optional random perturbation)
   - Cameras capture initial images
   - Observation wrappers initialize (ChunkingWrapper fills history with initial obs)

3. Action loop (until done):
   a. Preprocess observation:
      obs passes through wrapper chain:
      Quat2Euler → RelativeFrame → SERLObs → Chunking

   b. Move to GPU:
      obs_gpu = jax.device_put(obs)

   c. Forward pass through policy:
      dist = agent.forward_policy(obs_gpu)   # Gaussian distribution
      action = dist.sample(seed=rng)         # stochastic (or dist.mode() for deterministic)
      (sac.py:327-345)

      Under the hood:
      - Each image key → ResNet-10 → 256-dim features (frozen encoder)
      - Concat [image_features, proprio_state]
      - MLP(256, 256) with tanh + LayerNorm
      - Output: means μ and log_stds log σ
      - Sample: z ~ N(μ, exp(log σ)), a = tanh(z)

   d. Move to CPU:
      action = np.asarray(jax.device_get(action))

   e. Execute:
      next_obs, reward, done, truncated, info = env.step(action)
      - RelativeFrame converts EE-frame action → base-frame
      - FrankaEnv scales action, sends to robot, reads new state
      - Reward classifier checks for success

   f. Update observation:
      obs = next_obs  (ChunkingWrapper auto-appends to history)

4. Episode terminates when:
   - Reward classifier returns 1 (success)
   - Max episode length reached (e.g., 100 steps)
   - User presses ESC
```

### Inference Timing

At 128x128 resolution with 2 cameras, a single forward pass takes ~5-10ms on a modern GPU. The bottleneck is usually the robot control loop (10-20Hz for Franka), so inference is not the limiting factor.

---

## 11. The Async Actor-Learner Architecture

The actor and learner run as **separate Python processes**, potentially on different machines. They communicate via [agentlace](https://github.com/youliangtan/agentlace), which uses ZMQ for network transport.

### 11.1 Actor Side

```python
# train_rlpd.py:118-130
# Actor registers two data stores with the TrainerClient
client = TrainerClient(
    "actor_env",
    FLAGS.ip,                        # learner's IP address
    make_trainer_config(),           # port 5588, broadcast port 5589
    data_stores={
        "actor_env": data_store,           # online experience
        "actor_env_intvn": intvn_data_store,  # intervention data
    },
)

# Actor receives updated network params via callback
def update_params(params):
    agent = agent.replace(state=agent.state.replace(params=params))
client.recv_network_callback(update_params)

# After each episode, actor pushes queued data to learner
client.update()
```

### 11.2 Learner Side

```python
# train_rlpd.py:264-268
# Learner registers matching data stores with the TrainerServer
server = TrainerServer(make_trainer_config(), request_callback=stats_callback)
server.register_data_store("actor_env", replay_buffer)
server.register_data_store("actor_env_intvn", demo_buffer)
server.start(threaded=True)

# After training steps, learner publishes new params
server.publish_network(agent.state.params)
```

The flow:
1. Actor collects transitions → queues them locally
2. At episode end, `client.update()` sends queued transitions to the learner's server
3. Server routes `"actor_env"` data to `replay_buffer`, `"actor_env_intvn"` data to `demo_buffer`
4. Every `steps_per_update` training steps, learner publishes new network parameters
5. Actor's callback receives new params and hot-swaps the policy

This design means the actor never blocks on training, and the learner never blocks on data collection. The learner waits initially until `config.training_starts` transitions are in the replay buffer (default 100), then begins training.

---

## 12. Safety: Impedance Control and Reference Limiting

Doing RL on a real robot is dangerous — the policy outputs random or bad actions early in training, which could damage the robot or the environment. HIL-SERL addresses this at the low-level controller layer.

### 12.1 The Two-Layer Control Architecture

The system operates at two frequencies:
- **RL Policy (Actor)**: Runs at ~**10 Hz** — outputs a desired end-effector pose delta every ~100ms
- **Impedance Controller**: Runs at **1000 Hz** on the Franka — smoothly tracks the desired pose using a virtual spring-damper system

The RL policy never directly commands joint torques. Instead, it outputs a desired Cartesian pose, and the impedance controller generates the torques needed to reach that pose compliantly. This means:
- If the robot pushes against a surface, the impedance controller naturally limits the force (like a spring)
- If the policy outputs a wild action, the robot moves slowly toward it rather than jerking

### 12.2 Reference Limiting (Workspace Bounding Box)

The environment enforces hard safety limits via `clip_safety_box()` (`franka_env.py:185-207`). Every commanded pose is clipped to a bounding box defined by `ABS_POSE_LIMIT_LOW` and `ABS_POSE_LIMIT_HIGH` in the task config:

```python
def clip_safety_box(self, pose):
    pose[:3] = np.clip(pose[:3], self.config.ABS_POSE_LIMIT_LOW[:3], self.config.ABS_POSE_LIMIT_HIGH[:3])
    # Euler angles also clipped per axis
```

This ensures the robot cannot explore outside a safe region, even with random actions. The bounding box is set per-task (e.g., for RAM insertion, a small box around the motherboard).

### 12.3 Compliance Parameters

The impedance controller's stiffness and damping are configurable per-task via `COMPLIANCE_PARAM` in the env config. Lower stiffness = more compliant (safer for contact-rich tasks like insertion), higher stiffness = more precise tracking. These parameters are sent to the controller via HTTP at the start of each episode.

---

## 13. Hybrid Action Spaces (Learned Gripper)

For tasks requiring gripper control (e.g., USB pickup), the action space is split:
- **Continuous**: 6D end-effector pose (learned via SAC)
- **Discrete**: gripper command {close, stay, open} (learned via DQN)

This is implemented in `SACAgentHybridSingleArm` (`agents/continuous/sac_hybrid_single.py`).

### 13.1 Why Hybrid?

Gripper commands are inherently discrete (open/close), but SAC works with continuous actions. Rather than forcing a continuous distribution to learn sharp binary decisions, the hybrid approach uses a **separate DQN-style critic** for the gripper.

### 13.2 The Grasp Critic

The grasp critic (`networks/actor_critic_nets.py:71-96`) takes only observations (no actions) and outputs Q-values for 3 discrete gripper actions:

```
GraspCritic(obs) → [Q(close), Q(stay), Q(open)]  # 3 outputs
```

It's trained with **Double DQN** (`sac_hybrid_single.py:233-289`):

```python
def grasp_critic_loss_fn(self, batch, params, rng):
    # Convert continuous gripper action [-1, 1] to discrete {0, 1, 2}
    grasp_action = jnp.round(batch["actions"][..., -1]).astype(jnp.int16) + 1

    # Double DQN: select action with ONLINE network, evaluate with TARGET
    next_grasp_qs_online = self.forward_grasp_critic(batch["next_observations"])
    best_action = next_grasp_qs_online.argmax(axis=-1)

    target_next_grasp_qs = self.forward_target_grasp_critic(batch["next_observations"])
    target_q = target_next_grasp_qs[range(batch_size), best_action]

    # Grasp rewards include a penalty for unnecessary gripper movements
    grasp_rewards = batch["rewards"] + batch["grasp_penalty"]
    target = grasp_rewards + discount * batch["masks"] * target_q

    # MSE loss on the Q-value of the taken action
    predicted_q = self.forward_grasp_critic(batch["observations"])[range(batch_size), grasp_action]
    loss = jnp.mean((predicted_q - target) ** 2)
```

### 13.3 Gripper Action Selection at Inference

During action sampling (`sac_hybrid_single.py:412-439`):

```python
def sample_actions(self, observations, seed, argmax=False):
    # Continuous: sample from Gaussian policy (6D)
    dist = self.forward_policy(observations)
    ee_actions = dist.sample(seed=seed)  # or dist.mode() if argmax

    # Discrete: always greedy (argmax of Q-values)
    grasp_q_values = self.forward_grasp_critic(observations)
    grasp_action = grasp_q_values.argmax(axis=-1) - 1  # {0,1,2} → {-1,0,1}

    return jnp.concatenate([ee_actions, grasp_action], axis=-1)  # 7D total
```

### 13.4 Dual-Arm Extension

For dual-arm tasks (`sac_hybrid_dual.py`), the grasp critic outputs 9 values (3 × 3 combinations of two grippers). Joint actions are encoded as `action1 * 3 + action2` and decoded via integer division/modulo.

---

## 14. Data Augmentation

The primary augmentation is **random crop** (`vision/data_augmentations.py:7-36`), applied to all image observations during training:

```python
# launcher.py:205-230
def make_batch_augmentation_func(image_keys):
    def augment_batch(batch, rng):
        # Separate RNGs for obs and next_obs (different random crops)
        rng, obs_rng, next_obs_rng = jax.random.split(rng, 3)

        for pixel_key in image_keys:
            # Pad image by 4 pixels on each side, then randomly crop back to original size
            obs[pixel_key] = batched_random_crop(obs[pixel_key], obs_rng, padding=4)
            next_obs[pixel_key] = batched_random_crop(next_obs[pixel_key], next_obs_rng, padding=4)

        return batch_with_augmented_images
```

The random crop works by:
1. Padding the 128x128 image to 136x136 (4 pixels on each side, edge-padded)
2. Randomly selecting a 128x128 crop from the padded image
3. This creates small translational invariance in the visual features

The codebase also includes (but doesn't use by default in RL training) additional augmentations in `data_augmentations.py`:
- Color jittering (brightness, contrast, saturation, hue)
- Gaussian blur
- Random horizontal flip
- Solarization

These are available for reward classifier training or BC training if needed.

---

## 15. Putting It All Together

Here's the complete training procedure, step by step:

### Step 1: Setup
```bash
# Start robot server
bash serl_robot_infra/robot_servers/launch_right_server.sh

# Edit experiments/<task>/config.py:
# - Set SERVER_URL, camera serial numbers, image crops
# - Set TARGET_POSE, RESET_POSE, workspace bounds
# - Set image_keys, classifier_keys, setup_mode
```

### Step 2: Train Reward Classifier
```bash
cd examples
python record_success_fail.py --exp_name ram_insertion --successes_needed 200
python train_reward_classifier.py --exp_name ram_insertion
```

### Step 3: Record Demonstrations
```bash
python record_demos.py --exp_name ram_insertion --successes_needed 20
```

### Step 4: Train Policy (Two Terminals)
```bash
# Terminal 1: Actor (on robot machine)
bash experiments/ram_insertion/run_actor.sh

# Terminal 2: Learner (on GPU machine)
bash experiments/ram_insertion/run_learner.sh
```

### What Happens During Training:

```
Time 0:
  - Learner loads 20 demos into demo_buffer
  - Actor starts collecting data with random policy
  - Learner waits for replay_buffer to fill to training_starts (100 transitions)

Time ~5 min:
  - Learner begins training: each step samples 128 online + 128 demo transitions
  - CTA ratio 2: 1 critic-only update, then 1 full update per step
  - Every steps_per_update steps, publishes new weights to actor
  - Human intervenes frequently with spacemouse, corrections go to demo_buffer

Time ~30 min:
  - Policy starts succeeding occasionally
  - Human intervenes less frequently
  - Demo buffer grows with intervention data

Time ~90 min:
  - Policy converges to ~100% success rate
  - Human rarely needs to intervene
  - Training complete
```

### Key Hyperparameters (from `experiments/config.py`):

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `batch_size` | 256 | Total batch size (128 online + 128 demo) |
| `discount` | 0.97 | Future reward discount γ |
| `cta_ratio` | 2 | Critic updates per actor update |
| `max_traj_length` | 100 | Maximum episode length |
| `replay_buffer_capacity` | 200,000 | How many transitions to store |
| `training_starts` | 100 | Wait for this many transitions before training |
| `steps_per_update` | 50 | Publish new weights every N training steps |
| `encoder_type` | "resnet-pretrained" | Frozen pretrained ResNet-10 |
| `random_steps` | 0 | How many random actions before using policy |
