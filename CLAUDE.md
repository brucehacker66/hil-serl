# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

HIL-SERL (Human-in-the-Loop Sample-Efficient Robotic Reinforcement Learning) trains RL policies for robotic manipulation using demonstrations and human corrections. It targets Franka robot arms with near-perfect success rates on tasks like RAM insertion, USB pickup/insertion, object handover, and egg flipping.

The system runs an **asynchronous actor-learner architecture**: an actor node rolls out the policy on the robot and sends transitions over the network (via [agentlace](https://github.com/youliangtan/agentlace)) to a learner node that trains the policy and periodically syncs it back.

## Repository Structure

- **`serl_launcher/`** — Core RL library (pip-installable). Contains SAC agents (standard, hybrid single-arm, hybrid dual-arm), BC agent, replay buffers, ResNet-based vision encoders, reward classifier, gym wrappers (observation processing, action chunking, normalization), and training utilities.
- **`serl_robot_infra/`** — Robot hardware interface. A Flask server (`robot_servers/franka_server.py`) bridges ROS and the gym env (`franka_env/`), communicating via HTTP POST requests. Requires `libfranka`, `franka_ros`, and `serl_franka_controllers`.
- **`examples/`** — Training scripts and per-task experiment configs. Each task folder (e.g., `experiments/ram_insertion/`) contains `config.py`, `run_actor.sh`, `run_learner.sh`, and a custom env wrapper.

## Environment Setup

```bash
conda create -n hilserl python=3.10
conda activate hilserl

# Install JAX with GPU support
pip install --upgrade "jax[cuda12_pip]==0.4.35" -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html

# Install core library
cd serl_launcher && pip install -e . && pip install -r requirements.txt && cd ..

# Install robot infra (requires libfranka + franka_ros + serl_franka_controllers already installed)
cd serl_robot_infra && pip install -e . && cd ..
```

## Key Commands

All training commands run from `examples/`.

```bash
# Record reward classifier data (positive/negative examples)
python record_success_fail.py --exp_name <task> --successes_needed 200

# Train reward classifier
cd experiments/<task>
python ../../train_reward_classifier.py --exp_name <task>

# Record demonstrations via spacemouse
python record_demos.py --exp_name <task> --successes_needed 20

# Policy training (run both in separate terminals)
bash experiments/<task>/run_actor.sh
bash experiments/<task>/run_learner.sh

# Evaluate a checkpoint
bash experiments/<task>/run_actor.sh --eval_checkpoint_step=STEP --eval_n_trajs=N

# Start robot server (from serl_robot_infra/robot_servers/)
bash launch_right_server.sh   # or launch_left_server.sh for bimanual
```

## Architecture Details

### Agent Types
- **SAC** (`agents/continuous/sac.py`) — Standard SAC for fixed-gripper single-arm tasks
- **SAC Hybrid Single Arm** (`sac_hybrid_single.py`) — SAC with learned discrete gripper action
- **SAC Hybrid Dual Arm** (`sac_hybrid_dual.py`) — Dual-arm variant with learned grippers
- **BC** (`bc.py`) — Behavioral cloning baseline

### Training Pipeline
`train_rlpd.py` is the main entry point. It uses `--actor` or `--learner` flags to run as either node. The actor creates the gym environment, rolls out the policy, and streams transitions to the learner via agentlace's `TrainerServer`/`TrainerClient`. The learner samples from a replay buffer augmented with demonstration data.

### Per-Task Configuration
Each task defines two config classes inheriting from base configs:
- `EnvConfig` (extends `DefaultEnvConfig` from `franka_env`) — robot server URL, camera serial numbers, image crops, target/reset poses, workspace bounds, compliance parameters
- `TrainConfig` (extends `DefaultTrainingConfig` from `experiments/config.py`) — agent type, image/classifier/proprio keys, encoder type, training hyperparameters, setup mode (`single-arm-fixed-gripper`, `dual-arm-learned-gripper`, etc.)

### Vision Pipeline
Observations pass through `SERLObsWrapper` → `ChunkingWrapper`. Image observations are processed by a ResNet-10 encoder (`vision/resnet_v1.py`), either trained from scratch (`encoder_type: "resnet"`) or using frozen pretrained weights (`"resnet-pretrained"`, loaded from `experiments/resnet10_params.pkl`). The vision module also includes FiLM conditioning and spatial softmax layers.

### Robot Communication
The gym env (`franka_env`) communicates with the robot via HTTP POST to the Flask server. Key wrappers in `franka_env/envs/wrappers.py` handle: quaternion-to-euler conversion, spacemouse teleoperation/intervention, reward classification from camera images, and gripper control.

### Key Framework Dependencies
- **JAX/Flax** — All neural networks and training
- **agentlace** — Actor-learner network communication
- **Gymnasium** — Env interface
- **wandb** — Training logging
- **absl-py** — CLI flag parsing (not argparse)
