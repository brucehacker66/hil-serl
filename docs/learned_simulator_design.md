# Learned Simulator for HIL-SERL: Design Document

> **Goal**: Replace real-world RL exploration with a learned "simulator" that predicts outcomes of actions, enabling the SAC agent to explore in imagination before acting on the real Franka robot.

> **Constraint**: ~20 human demonstrations, 2 wrist cameras (128x128 RGB), proprioception (tcp_pose, tcp_vel, gripper_pose, tcp_force, tcp_torque), 6D actions (xyz + rotation deltas), sparse binary reward from a learned classifier.

---

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [Approach A: Gaussian Splatting Renderer + Analytical Kinematics](#2-approach-a-gaussian-splatting-renderer--analytical-kinematics)
3. [Approach B: Latent World Model (Learned Dynamics in Representation Space)](#3-approach-b-latent-world-model-learned-dynamics-in-representation-space)
4. [Approach C: Hybrid — GS Rendering + Latent Dynamics](#4-approach-c-hybrid--gs-rendering--latent-dynamics)
5. [Integration with HIL-SERL](#5-integration-with-hil-serl)
6. [Literature Survey](#6-literature-survey)
7. [Recommendation and Roadmap](#7-recommendation-and-roadmap)

---

## 1. Problem Statement

In the current HIL-SERL pipeline, the SAC actor rolls out a policy on the real Franka robot. Each transition requires:
- A physical robot step (~10-30 Hz control loop)
- Human supervision for safety
- Risk of damaging hardware during random exploration

For a task like RAM insertion, the robot might need 1000+ real-world transitions to converge. We want a system where the SAC learner can generate **imagined transitions** — predicting what the cameras would see and what proprioceptive state would result from a candidate action — so that most exploration happens computationally rather than physically.

### What the Simulator Must Provide

Given current observation `o_t = {images, proprio}` and action `a_t`, predict:
1. **Next images** `img_{t+1}`: what the wrist cameras would see (for the critic/actor encoders and reward classifier)
2. **Next proprioception** `s_{t+1}`: tcp_pose, tcp_vel, gripper_pose (for the state input)
3. **Reward** `r_t`: can reuse the existing trained reward classifier on predicted images

### Key Challenge: Contact Physics

Vision-only models cannot predict contact forces (tcp_force, tcp_torque) or the precise visual consequences of insertion/contact. This is the fundamental bottleneck for precision manipulation tasks. All approaches below must address this limitation.

---

## 2. Approach A: Gaussian Splatting Renderer + Analytical Kinematics

### Core Idea

Use 3D Gaussian Splatting (3DGS) to reconstruct the static workspace scene, then use the Franka's known forward kinematics to move the virtual camera and re-render what the wrist cameras would see from any gripper pose.

```
                                ┌─────────────────────┐
  Action a_t ──────────────────>│  Forward Kinematics  │
  (xyz + rot delta)             │  (Franka URDF)       │
                                └──────────┬──────────┘
                                           │ new TCP pose
                                           v
                          ┌────────────────────────────────┐
  Scene (3DGS) ─────────>│  Differentiable Rasterizer     │
  (static Gaussians)      │  Render from new camera pose   │
                          └──────────┬─────────────────────┘
                                     │ predicted img_{t+1}
                                     v
                          ┌────────────────────────────────┐
                          │  Reward Classifier (existing)  │──> r_t
                          └────────────────────────────────┘
```

### How It Works

**Step 1: Scene Reconstruction**

Collect a set of RGB images of the workspace from multiple viewpoints (can use the wrist camera by moving the Franka through a scanning trajectory, or use the iPhone recordings in `recordings/`). Run 3DGS optimization to produce a set of 3D Gaussians representing the scene.

- The workspace (motherboard, RAM slot, table) is static — ideal for GS
- The gripper itself should be masked out or reconstructed separately
- Modern GS implementations train in minutes on a single GPU

**Step 2: Gripper Handling**

Two options:
- **Mesh overlay**: Render the Franka gripper as a mesh (from URDF) and composite it onto the GS-rendered background. This gives pixel-perfect gripper appearance.
- **Gaussian gripper**: Reconstruct the gripper as its own set of Gaussians from multiple views, transform them with the known FK, and render jointly with the scene Gaussians.

**Step 3: Novel View Rendering**

Given a candidate action `a_t` (6D delta in the ego-centric frame), compute the new TCP pose via forward kinematics, derive the new wrist camera extrinsics, and render 128x128 images from both wrist cameras.

**Step 4: Proprioception Prediction**

- `tcp_pose`: computed analytically from FK (exact)
- `tcp_vel`: finite difference of poses (exact)
- `gripper_pose`: commanded directly (exact)
- `tcp_force`, `tcp_torque`: **cannot be predicted** — must be zeroed or modeled separately

### Key References

| Paper | Key Contribution | Relevance |
|-------|-----------------|-----------|
| **GSWorld** (Jiang et al., 2025) | Full GS + physics sim pipeline with GSDF format, URDF integration | Direct template — zero-shot sim2real RL demonstrated |
| **GaussTwin** (Cai et al., ICRA 2026) | Binds Gaussians to Franka kinematic chain with SE(3) updates | Validated on Franka Research 3, real-time |
| **RoboSimGS** (Zhao et al., 2025) | Multi-view → interactive GS sim with auto physics inference | Automated scene creation pipeline |
| **D-REX** (Lou et al., ICLR 2026) | Differentiable GS engine, force-aware grasping | Differentiable, handles force estimation |
| **SplaTAM** (Keetha et al., CVPR 2024) | GS for dense SLAM, real-time updates | Foundation for incremental scene updates |

### Strengths

- **Photorealistic rendering**: GS produces high-quality images that match the real camera distribution, minimizing the sim-to-real gap for vision
- **Exact kinematics**: No learned dynamics needed for the robot itself — FK is perfect
- **Reward classifier reuse**: The existing trained reward classifier can score GS-rendered images directly
- **Fast rendering**: Real-time at 128x128 resolution, enabling thousands of imagined rollouts per second
- **Interpretable**: You can visually inspect what the simulator is producing

### Weaknesses

- **Static scene assumption**: Objects cannot move. If the RAM stick moves during insertion, the GS scene is wrong. Requires segmenting and transforming object Gaussians, which introduces error.
- **No contact prediction**: Cannot predict what happens at the moment of insertion — does the RAM click in? Does it bounce off? Force/torque feedback is unavailable.
- **Setup overhead**: Requires a scanning procedure to capture multi-view images of the workspace. Must redo this if the workspace layout changes.
- **Occlusion/contact rendering artifacts**: When the gripper overlaps with the motherboard in the GS scene, the rendering may produce artifacts at the contact boundary.

### When This Approach Works Best

- **Pre-contact phases**: Planning approach trajectories, aligning the gripper above the insertion point — anything before physical contact occurs
- **Visual reward evaluation**: Checking "does this gripper pose look like a success state?" via the reward classifier
- **Data augmentation**: Rendering the 20 demonstrations from perturbed viewpoints/poses to multiply the dataset

---

## 3. Approach B: Latent World Model (Learned Dynamics in Representation Space)

### Core Idea

Learn a compressed representation of the observation space and a dynamics model that predicts transitions in this latent space. The SAC agent explores in latent imagination rather than in pixel space or the real world.

```
  o_t ──> Encoder ──> z_t ──┐
                             │
  a_t ───────────────────────┤
                             v
                    ┌─────────────────┐
                    │ Dynamics Model  │──> z_{t+1} (predicted latent)
                    │ f(z_t, a_t)     │──> r_{t+1} (predicted reward)
                    └─────────────────┘
                             │
                             v
              ┌──────────────────────────┐
              │ (Optional) Decoder       │──> predicted img_{t+1}
              │ Only needed for reward   │    (feed to reward classifier)
              │ classifier or debugging  │
              └──────────────────────────┘
```

### Architecture Options

#### Option B1: RSSM-Based (DreamerV3-Style)

The Recurrent State-Space Model combines a deterministic GRU with stochastic categorical latents:

```
h_t = GRU(h_{t-1}, z_{t-1}, a_{t-1})          # deterministic path
z_t ~ Categorical(encoder(h_t, o_t))           # posterior (with observation)
ẑ_t ~ Categorical(dynamics_predictor(h_t))     # prior (imagination only)
r̂_t = reward_predictor(h_t, z_t)
ô_t = decoder(h_t, z_t)                        # optional reconstruction
```

During imagination, the encoder is not used — the dynamics predictor generates latent rollouts from the prior alone. The actor-critic trains on these imagined latent trajectories.

**Pros**: State-of-the-art on 150+ tasks (DreamerV3). Handles images + proprioception natively. Stochastic latents capture multimodal outcomes.
**Cons**: Requires ~100K+ env steps to train the world model. Reconstruction objective wastes capacity on task-irrelevant visual details. 16-step imagination horizon may be limiting.

#### Option B2: Decoder-Free Latent Model (TD-MPC2-Style)

Instead of reconstructing observations, train the latent space purely via temporal-difference objectives:

```
z_t = encoder(o_t)
z_{t+1} = dynamics(z_t, a_t)
r̂_t = reward_head(z_t, a_t)
v̂_t = value_head(z_t)

Loss = TD_error(v̂) + reward_prediction_error + latent_consistency
```

The encoder learns to keep only task-relevant information. No decoder means no wasted capacity on visual details.

At inference, use Model Predictive Path Integral (MPPI) control: sample N action sequences, roll out in latent space, score by predicted reward + terminal value, take the best.

**Pros**: More sample-efficient than RSSM. No reconstruction artifacts. Latent space is task-relevant by construction. TD-MPC2 demonstrated 80 tasks with one set of hyperparameters.
**Cons**: Cannot directly reuse the existing image-based reward classifier (no decoded images). Must learn reward in latent space. Harder to interpret/debug.

#### Option B3: Action-Conditioned Video Prediction (Diffusion-Based)

Train a diffusion model to predict the next frame(s) given current frame(s) + action:

```
img_{t+1} = DenoisingDiffusion(img_t, a_t, noise)
```

This directly generates images, allowing the existing reward classifier to score them.

**Key papers**:
- **IRASim**: Diffusion Transformer with frame-level action conditioning. Shown to correlate with ground-truth simulation.
- **PlayWorld**: World model from autonomous play data. +65% real-robot success via RL in imagination.
- **WoVR**: Manages hallucination via keyframe-initialized rollouts. Real success: 61.7% → 91.7%.

**Pros**: Generates actual images — reward classifier works directly. Visual fidelity can be high.
**Cons**: Slow (diffusion inference per frame). Hallucination compounds over long rollouts. Requires significant compute. Contact/insertion dynamics are hard to learn from ~20 demos.

### Data Efficiency Concern

With only ~20 demos (~1559 transitions based on the data file), training a world model from scratch is risky. Mitigations:

1. **Pretrained visual backbone**: Use the existing frozen ResNet-10 as the encoder (already pretrained on ImageNet). Only train the dynamics head.
2. **Data augmentation**: Random crops, color jitter, and GS-based view augmentation to multiply effective dataset size.
3. **Collect more data during early real-world training**: The world model improves as more real transitions arrive. This is the Dyna approach — interleave real rollouts with imagined rollouts.
4. **Pretrained video foundation model**: Fine-tune a model like Stable Video Diffusion on your task-specific data, leveraging internet-scale pretraining.

### Key References

| Paper | Key Contribution | Relevance |
|-------|-----------------|-----------|
| **DreamerV3** (Hafner et al., 2023) | RSSM + symlog + categorical latents, 150+ tasks | Gold standard for visual world models |
| **TD-MPC2** (Hansen et al., 2024) | Decoder-free latent WM, 317M params, 80 tasks | Most sample-efficient latent approach |
| **DayDreamer** (Hafner et al., 2023) | Dreamer on real robots — quadruped + manipulation in ~1hr | Proof that latent WMs work on real hardware |
| **PlayWorld** (Yin et al., 2026) | RL in video world model, +65% real success | Demonstrated video-model RL transfer |
| **WoVR** (Jiang et al., 2026) | Hallucination management for video WMs | Solves the key failure mode |
| **SimDist** (Levy et al., 2026) | Distill sim priors into latent WM, few-shot real adapt | Bridges rough sim + real data |
| **Finetuning Offline WMs** (Rafailov et al., CoRL 2023) | Pretrain WM offline, finetune online with uncertainty | Directly targets low-data real robots |

---

## 4. Approach C: Hybrid — GS Rendering + Latent Dynamics

### Core Idea

Combine the strengths of both approaches: use GS for photorealistic rendering of the workspace, but learn a lightweight dynamics model only for the parts that GS cannot handle (object motion, contact outcomes).

```
                    ┌───────────────────────────┐
  a_t ─────────────>│  Franka FK (exact)         │──> new TCP pose (exact)
                    └──────────┬────────────────┘
                               │
          ┌────────────────────┼────────────────────┐
          │                    │                     │
          v                    v                     v
  ┌──────────────┐   ┌─────────────────┐   ┌──────────────────┐
  │ GS Renderer  │   │ Object Dynamics │   │ Contact/Force    │
  │ (wrist view) │   │ (learned)       │   │ Model (learned)  │
  │              │   │ Predicts object  │   │ Predicts force/  │
  │ Background + │   │ Gaussian        │   │ torque from      │
  │ gripper mesh │   │ transforms      │   │ TCP-slot distance│
  └──────┬───────┘   └────────┬────────┘   └────────┬─────────┘
         │                    │                      │
         v                    v                      v
  ┌──────────────────────────────────────────────────────────┐
  │              Compose Full Observation                     │
  │  images = render(scene_GS + transformed_object_GS +      │
  │                  gripper_mesh, camera_pose)                │
  │  proprio = {tcp_pose(FK), tcp_vel(FD), force(model)}     │
  └──────────────────────────┬───────────────────────────────┘
                             │
                             v
                    Reward Classifier(images) ──> r_t
```

### The Object Dynamics Model

For RAM insertion, the object dynamics are relatively simple:
- **Before grasp**: RAM stick is static (in gripper or on table)
- **During insertion**: RAM moves rigidly with the gripper (it's grasped)
- **Contact with slot**: Constrained motion along the slot axis

This can be modeled as a simple state machine rather than a learned neural network:

```python
class RAMInsertionDynamics:
    def __init__(self, slot_position, slot_normal):
        self.slot_pos = slot_position      # from GS reconstruction
        self.slot_normal = slot_normal      # from manual annotation or detection

    def step(self, tcp_pose, action):
        new_tcp = forward_kinematics(tcp_pose, action)

        # RAM moves rigidly with gripper (it's grasped)
        ram_pose = new_tcp @ T_tcp_to_ram   # fixed grasp offset

        # Simple contact: if RAM tip enters slot bounding box,
        # constrain motion along slot axis
        if point_in_box(ram_pose[:3], self.slot_bbox):
            ram_pose = project_to_slot_axis(ram_pose, self.slot_pos, self.slot_normal)
            contact_force = spring_damper(ram_pose, self.slot_pos)
        else:
            contact_force = np.zeros(3)

        return new_tcp, ram_pose, contact_force
```

### The Force/Torque Model

For the force/torque channels (tcp_force, tcp_torque), train a small MLP on the demonstration data:

```
force_model: (tcp_pose, tcp_vel, action) → (tcp_force, tcp_torque)
```

This is a 19-input → 6-output regression problem with ~1559 training samples — very feasible. The model learns the typical force profile during approach and insertion from the demonstrations.

### Strengths of the Hybrid

- **Photorealistic images** from GS → minimal sim-to-real gap for vision
- **Exact kinematics** → no drift in robot state
- **Existing reward classifier** works directly on rendered images
- **Contact model** is interpretable and tunable
- **Computationally cheap** — all components are fast

### Weaknesses

- **Engineering complexity**: Many components to build and integrate
- **Rigid scene assumption**: If the workspace changes, must re-scan
- **Contact model accuracy**: The simple spring-damper may not capture the nuances of real insertion (compliance, friction, jamming)
- **Object segmentation**: Must segment the RAM stick from the scene GS to transform it independently

---

## 5. Integration with HIL-SERL

### 5.1 Dyna-Style Integration (Recommended)

The most natural integration is the **Dyna architecture**: the learner trains on a mix of real transitions, demonstration transitions, and imagined transitions.

```
Current HIL-SERL training batch:
  50% demo buffer  +  50% online buffer

Proposed training batch:
  33% demo buffer  +  33% online buffer  +  33% imagined buffer
  (or configurable ratio)
```

The imagined buffer is populated by rolling out the current policy in the learned simulator:

```python
# In the learner loop, after each real batch update:
for _ in range(imagination_steps):
    # Sample a starting state from real data
    start_obs = replay_buffer.sample(1)

    # Roll out policy in imagination for H steps
    obs = start_obs
    for h in range(imagination_horizon):
        action = policy.sample(obs)
        next_obs, reward = world_model.predict(obs, action)
        imagined_buffer.insert(obs, action, next_obs, reward)
        obs = next_obs
```

This is compatible with the existing SAC + RLPD setup — imagined transitions are just additional data for the critic and actor updates.

### 5.2 Model-Based Value Expansion (MVE)

Instead of adding imagined transitions to the buffer, use the world model to compute better Bellman targets for the critic:

```
Standard Bellman target:
  Q_target = r + γ * Q(s', a')

MVE Bellman target (H-step):
  Q_target = r_0 + γ*r_1 + ... + γ^(H-1)*r_{H-1} + γ^H * Q(s_H, a_H)
  where r_1...r_{H-1} and s_1...s_H come from the world model
```

This gives the critic more accurate multi-step targets without adding data to the buffer. Works well when the world model is accurate for short horizons but drifts over longer ones.

### 5.3 Pre-Exploration and Warm-Starting

Before running the real actor, use the simulator to:
1. **Pre-train the policy** on imagined data (100% imagination, no real robot)
2. **Plan trajectories** that the real actor can track as a reference
3. **Identify dangerous actions** that the real safety system should block

This reduces the number of random real-world actions from thousands to dozens, with the human-in-the-loop corrections handling the remaining sim-to-real gap.

### 5.4 Reward Classifier in Imagination

The existing reward classifier processes wrist camera images to output success/failure. For Approach A (GS) and Approach C (Hybrid), the simulator produces actual images, so the reward classifier works directly. For Approach B (latent), you either:
- Decode latent states to images and apply the classifier (if using RSSM/decoder)
- Train a latent reward head that mimics the classifier (if decoder-free)

---

## 6. Literature Survey

### 6.1 Video World Models for Robot RL

| Paper | Year | Method | Real Robot Transfer | Data Requirement |
|-------|------|--------|--------------------|--------------------|
| DreamerV3 | 2023 | RSSM + categorical latents | Via DayDreamer (~1hr real) | ~100K env steps |
| UniSim | 2024 | Large generative model, action-conditioned | Zero-shot demonstrated | Internet-scale pretraining |
| IRASim | 2025 | Diffusion Transformer, frame-level action | Evaluation correlation shown | Robot video dataset |
| PlayWorld | 2026 | WM from autonomous play | +65% real success | Autonomous play data |
| WoVR | 2026 | Video WM + hallucination management | 61.7%→91.7% success | Pretrained VLA + demos |
| World-Gymnast | 2026 | Video WM + VLM reward | Validated on Bridge | Video + VLM |
| EVA | 2026 | Video WM + inverse dynamics rewards | Real bimanual robots | Robot video data |

### 6.2 Latent Dynamics Models

| Paper | Year | Method | Key Advantage |
|-------|------|--------|---------------|
| TD-MPC2 | 2024 | Decoder-free latent WM + MPPI | 80 tasks, one hyperparameter set |
| DayDreamer | 2023 | DreamerV2 on real robots | Quadruped + manipulation in ~1hr |
| Finetuning Offline WMs | 2023 | Pretrain offline, finetune with uncertainty | Low-data real robot regime |
| SimDist | 2026 | Distill sim priors → latent WM | Bridges rough sim + real |

### 6.3 Gaussian Splatting for Robotics

| Paper | Year | Method | Key Advantage |
|-------|------|--------|---------------|
| GSWorld | 2025 | GS + physics engine + GSDF format | Full sim pipeline, zero-shot sim2real RL |
| GWM | 2025 | Gaussian World Models (latent DiT + 3D VAE) | Native 3D understanding + RL |
| GaussTwin | ICRA 2026 | GS bound to Franka kinematics | Real-time, validated on Franka |
| ManiGaussian++ | 2025 | Hierarchical Gaussian WM | 60% real bimanual success |
| D-REX | ICLR 2026 | Differentiable GS engine | Force-aware, differentiable |
| GAF | 2025 | GS + learnable motion attributes (4D) | +7.3% manipulation success |
| RoboSimGS | 2025 | Multi-view → interactive GS sim | Automated scene creation |
| ExoGS | 2026 | 4D real-to-sim-to-real with GS | Scalable data augmentation |

### 6.4 Data Augmentation for Few-Shot Robot Learning

| Paper | Year | Method | Improvement |
|-------|------|--------|-------------|
| GenAug | 2023 | Generative model image augmentation | +40% generalization from 10 demos |
| 3D Diffuser Actor | 2024 | 3D diffusion + depth | 15 demos/task on real Franka |
| SuSIE | 2023 | Image-editing subgoal generation | SOTA on CALVIN with few demos |

---

## 7. Recommendation and Roadmap

### Phased Approach

Given the constraints (20 demos, RAM insertion task, existing HIL-SERL infrastructure), we recommend a phased approach that builds capability incrementally:

#### Phase 1: GS-Based Data Augmentation (Low Risk, Quick Win)

**What**: Reconstruct the workspace with 3DGS from a multi-view scan. Re-render the 20 demonstrations from perturbed camera poses and with visual variations (lighting, slight viewpoint shifts). This multiplies the effective demo dataset without any dynamics modeling.

**Effort**: ~1-2 weeks
**Expected Impact**: More robust reward classifier, better SAC initialization from augmented demos
**Required**: Multi-view capture of workspace (can script the Franka to scan), off-the-shelf 3DGS implementation (e.g., gsplat, nerfstudio)

#### Phase 2: GS Simulator for Pre-Contact Exploration (Medium Risk)

**What**: Build the full GS renderer (Approach A) with FK-based camera positioning and gripper mesh overlay. Use this to let the SAC agent explore approach trajectories in imagination. Only the final insertion phase requires real-world interaction.

**Effort**: ~4-6 weeks
**Expected Impact**: Reduce real-world exploration by 50-70% (the approach phase is the majority of exploration waste)
**Required**: Franka URDF for gripper rendering, GS scene with segmented objects, Dyna-style integration with SAC learner

#### Phase 3: Latent Dynamics for Contact Phase (Higher Risk, Higher Reward)

**What**: Train a latent dynamics model (TD-MPC2-style or RSSM) specifically for the contact/insertion phase, using data accumulated during Phase 2's real-world training. The model learns the force profile and visual changes during insertion from real experience.

**Effort**: ~6-8 weeks (can overlap with Phase 2 data collection)
**Expected Impact**: Further reduce real-world exploration by enabling imagined insertion attempts
**Required**: Sufficient real contact data (~100+ insertion attempts), latent model training infrastructure

#### Phase 4: Full Hybrid Simulator (Long-Term)

**What**: Combine GS rendering with the learned contact model (Approach C). The simulator handles the full task: approach via GS + FK, insertion via learned dynamics, reward via the existing classifier on rendered images.

**Effort**: ~3-4 months total
**Expected Impact**: 80-90% reduction in real-world exploration. New tasks can be bootstrapped with a workspace scan + 5-10 demos.

### Architecture Decision Matrix

| Criterion | A: GS + FK | B: Latent WM | C: Hybrid |
|-----------|-----------|-------------|-----------|
| Visual fidelity | Excellent | N/A (latent) | Excellent |
| Contact modeling | None | Learned | Learned + analytical |
| Reward classifier reuse | Direct | Requires decoder | Direct |
| Data efficiency | No training needed | Needs 1K+ transitions | Moderate |
| Computational cost | Low (real-time) | Moderate (training) | Low (inference) |
| Engineering complexity | Medium | Medium | High |
| Sim-to-real gap | Low (photorealistic) | Medium (latent) | Low |
| Applicable task phases | Pre-contact only | All phases | All phases |

### Immediate Next Steps

1. **Collect multi-view workspace images** — Script the Franka to move through a scanning trajectory with wrist cameras, capturing 50-100 views of the motherboard/RAM setup
2. **Train 3DGS scene** — Use gsplat or nerfstudio to reconstruct the workspace
3. **Prototype GS rendering pipeline** — Render 128x128 images from arbitrary camera poses, validate against real camera images
4. **Test reward classifier on GS images** — Feed GS-rendered images to the existing reward classifier and check if it produces correct predictions. This is the critical feasibility test — if the classifier works on rendered images, the whole approach is viable
5. **Implement Dyna-style imagined rollout buffer** — Add an imagination loop to the SAC learner that generates synthetic transitions and adds them to a third replay buffer

---

## Appendix A: Data Format Reference

From the existing demo data (`ram_insertion2_20_demos_*.pkl`):

```
Per transition (1559 total across ~20 episodes):
  observations:
    state:   (1, 19)  float32   — flattened proprioception
    wrist_1: (1, 128, 128, 3) uint8 — RGB image
    wrist_2: (1, 128, 128, 3) uint8 — RGB image
  actions: (6,) float64          — xyz + rotation deltas (no gripper, fixed closed)
  next_observations: (same structure as observations)
  rewards: int (0 or 1)          — sparse binary
  masks: float (1.0)
  dones: bool
  infos:
    original_state_obs:
      tcp_pose:    (7,) — [x, y, z, qx, qy, qz, qw]
      tcp_vel:     (6,) — [vx, vy, vz, wx, wy, wz]
      gripper_pose: scalar
      tcp_force:   (3,) — [Fx, Fy, Fz]
      tcp_torque:  (3,) — [Tx, Ty, Tz]
```

## Appendix B: Key Open-Source Implementations

| Component | Library | URL |
|-----------|---------|-----|
| 3D Gaussian Splatting | gsplat (nerfstudio) | github.com/nerfstudio-project/gsplat |
| DreamerV3 | dreamerv3 | github.com/danijar/dreamerv3 |
| TD-MPC2 | tdmpc2 | github.com/nicklashansen/tdmpc2 |
| Action-conditioned video | IRASim | github.com/bytedance/IRASim |
| GS + Robot sim | GSWorld | github.com/GSWorld |
| Differentiable rendering | PyTorch3D / diff-gaussian-rasterization | github.com/graphdeco-inria/diff-gaussian-rasterization |
