"""
Train the latent dynamics model on encoded demo data.

Loads the encoded dataset produced by encode_demos.py, trains an MLP dynamics
model to predict (z_{t+1}, s_{t+1}) given (z_t, s_t, a_t), and saves the
trained checkpoint with normalization statistics. Reward prediction is handled
separately by the pre-trained reward classifier.

Usage:
    python -m serl_launcher.training.train_dynamics \
        --encoded_data_path data/ram_insertion2_20_demos_encoded.pkl \
        --output_dir dynamics_ckpt/ \
        --num_epochs 500 \
        --batch_size 128 \
        --learning_rate 3e-4 \
        --val_split 0.2
"""

import os
import pickle
import time
from functools import partial

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from absl import app, flags
from flax.training import train_state

from serl_launcher.networks.dynamics_model import LatentDynamicsModel

FLAGS = flags.FLAGS
flags.DEFINE_string("encoded_data_path", None, "Path to encoded dataset pickle")
flags.DEFINE_string("output_dir", "dynamics_ckpt", "Directory to save checkpoints")
flags.DEFINE_integer("num_epochs", 500, "Number of training epochs")
flags.DEFINE_integer("batch_size", 128, "Training batch size")
flags.DEFINE_float("learning_rate", 3e-4, "Learning rate for Adam optimizer")
flags.DEFINE_float("val_split", 0.2, "Fraction of episodes for validation")
flags.DEFINE_float("input_noise_z", 0.05, "Gaussian noise std for z inputs")
flags.DEFINE_float("input_noise_s", 0.01, "Gaussian noise std for s inputs")
flags.DEFINE_float("weight_decay", 1e-4, "Weight decay for AdamW optimizer")
flags.DEFINE_integer("early_stop_patience", 50, "Stop after N epochs without val improvement")
flags.DEFINE_integer("log_interval", 10, "Epochs between validation logging")
flags.DEFINE_integer("seed", 42, "Random seed")
flags.DEFINE_string("hidden_dims", "256,256,256", "Comma-separated hidden layer dims")
flags.mark_flags_as_required(["encoded_data_path"])


class NormStats:
    """Per-feature normalization statistics."""

    def __init__(self, mean, std):
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)
        # Avoid division by zero
        self.std = np.where(self.std < 1e-8, 1.0, self.std)

    def normalize(self, x):
        return (x - self.mean) / self.std

    def denormalize(self, x):
        return x * self.std + self.mean


def split_by_episodes(data, episode_starts, val_fraction, rng):
    """Split data into train/val by episodes (not transitions).

    Args:
        data: Dict of arrays, each with shape (N, ...).
        episode_starts: List of episode start indices.
        val_fraction: Fraction of episodes to use for validation.
        rng: numpy random state.

    Returns:
        (train_data, val_data) dicts.
    """
    n_episodes = len(episode_starts)
    n_transitions = len(data["z_t"])

    # Build episode-to-transition index ranges
    ep_ranges = []
    for i in range(n_episodes):
        start = episode_starts[i]
        end = episode_starts[i + 1] if i + 1 < n_episodes else n_transitions
        ep_ranges.append((start, end))

    # Shuffle and split episodes
    ep_indices = rng.permutation(n_episodes)
    n_val = max(1, int(n_episodes * val_fraction))
    val_eps = set(ep_indices[:n_val])
    train_eps = set(ep_indices[n_val:])

    def gather(indices_set):
        idxs = []
        for i in indices_set:
            start, end = ep_ranges[i]
            idxs.extend(range(start, end))
        idxs = sorted(idxs)
        return {k: v[idxs] for k, v in data.items()}

    return gather(train_eps), gather(val_eps)


def compute_norm_stats(train_data):
    """Compute normalization stats from training data."""
    z_stats = NormStats(train_data["z_t"].mean(axis=0), train_data["z_t"].std(axis=0))
    s_stats = NormStats(train_data["s_t"].mean(axis=0), train_data["s_t"].std(axis=0))
    a_stats = NormStats(train_data["a_t"].mean(axis=0), train_data["a_t"].std(axis=0))

    # For residuals (delta prediction targets)
    dz = train_data["z_next"] - train_data["z_t"]
    ds = train_data["s_next"] - train_data["s_t"]
    dz_stats = NormStats(dz.mean(axis=0), dz.std(axis=0))
    ds_stats = NormStats(ds.mean(axis=0), ds.std(axis=0))

    return {
        "z": z_stats,
        "s": s_stats,
        "a": a_stats,
        "dz": dz_stats,
        "ds": ds_stats,
    }


def normalize_batch(batch, norm_stats):
    """Normalize a batch using precomputed stats."""
    return {
        "z_t": norm_stats["z"].normalize(batch["z_t"]),
        "s_t": norm_stats["s"].normalize(batch["s_t"]),
        "a_t": norm_stats["a"].normalize(batch["a_t"]),
        "z_next": norm_stats["z"].normalize(batch["z_next"]),
        "s_next": norm_stats["s"].normalize(batch["s_next"]),
    }


def create_train_state(rng, model, learning_rate):
    """Initialize the Flax training state."""
    dummy_z = jnp.zeros((1, model.visual_feature_dim))
    dummy_s = jnp.zeros((1, model.proprio_dim))
    dummy_a = jnp.zeros((1, model.action_dim))
    variables = model.init(rng, dummy_z, dummy_s, dummy_a, train=False)
    tx = optax.adamw(learning_rate, weight_decay=FLAGS.weight_decay)

    param_count = sum(x.size for x in jax.tree_util.tree_leaves(variables["params"]))
    print(f"Dynamics model parameters: {param_count:,}")

    return train_state.TrainState.create(
        apply_fn=model.apply,
        params=variables["params"],
        tx=tx,
    )


@partial(jax.jit, static_argnums=(4, 5))
def train_step(state, batch, rng, norm_stats_jax, noise_z, noise_s):
    """Single training step with input noise augmentation.

    Args:
        state: Flax TrainState.
        batch: Dict with normalized z_t, s_t, a_t, z_next, s_next.
        rng: PRNG key.
        norm_stats_jax: Normalization stats as JAX arrays (for denorm of targets).
        noise_z: Noise std for z inputs.
        noise_s: Noise std for s inputs.

    Returns:
        (updated_state, loss_info_dict).
    """
    rng, noise_rng, dropout_rng = jax.random.split(rng, 3)

    def loss_fn(params):
        # Add input noise for regularization
        rng_z, rng_s = jax.random.split(noise_rng)
        z_t = batch["z_t"] + noise_z * jax.random.normal(rng_z, batch["z_t"].shape)
        s_t = batch["s_t"] + noise_s * jax.random.normal(rng_s, batch["s_t"].shape)
        a_t = batch["a_t"]

        z_next_pred, s_next_pred = state.apply_fn(
            {"params": params}, z_t, s_t, a_t, train=True,
            rngs={"dropout": dropout_rng},
        )

        # The model predicts residuals internally, so z_next_pred = z_t + dz
        # But we passed noised z_t, so the prediction includes noise.
        # Target is the clean z_next.
        z_next_target = batch["z_next"]
        s_next_target = batch["s_next"]

        # MSE losses on next state predictions (in normalized space)
        z_loss = jnp.mean((z_next_pred - z_next_target) ** 2)
        s_loss = jnp.mean((s_next_pred - s_next_target) ** 2)

        total_loss = z_loss + s_loss

        info = {
            "total_loss": total_loss,
            "z_loss": z_loss,
            "s_loss": s_loss,
        }
        return total_loss, info

    grads, info = jax.grad(loss_fn, has_aux=True)(state.params)
    state = state.apply_gradients(grads=grads)
    return state, info


@jax.jit
def eval_step(state, batch):
    """Evaluation step (no noise, no dropout)."""
    z_next_pred, s_next_pred = state.apply_fn(
        {"params": state.params},
        batch["z_t"],
        batch["s_t"],
        batch["a_t"],
        train=False,
    )

    z_loss = jnp.mean((z_next_pred - batch["z_next"]) ** 2)
    s_loss = jnp.mean((s_next_pred - batch["s_next"]) ** 2)
    total_loss = z_loss + s_loss

    return {
        "total_loss": total_loss,
        "z_loss": z_loss,
        "s_loss": s_loss,
    }


def multi_step_rollout(state, data, norm_stats, episode_starts, max_episodes=5, max_steps=None):
    """Roll out the dynamics model from episode starts using actual demo actions.

    Returns per-step MSE divergence from true latent trajectory.
    """
    n_transitions = len(data["z_t"])
    n_episodes = len(episode_starts)
    ep_indices = np.random.choice(n_episodes, size=min(max_episodes, n_episodes), replace=False)

    all_z_errors = []
    all_s_errors = []

    for ep_idx in ep_indices:
        start = episode_starts[ep_idx]
        end = episode_starts[ep_idx + 1] if ep_idx + 1 < n_episodes else n_transitions
        ep_len = end - start
        if max_steps is not None:
            ep_len = min(ep_len, max_steps)

        # Start from true initial state (normalized)
        z_cur = jnp.array(norm_stats["z"].normalize(data["z_t"][start:start+1]))
        s_cur = jnp.array(norm_stats["s"].normalize(data["s_t"][start:start+1]))

        z_errors = []
        s_errors = []

        for t in range(ep_len):
            idx = start + t
            a_t = jnp.array(norm_stats["a"].normalize(data["a_t"][idx:idx+1]))

            z_next_pred, s_next_pred = state.apply_fn(
                {"params": state.params}, z_cur, s_cur, a_t, train=False
            )

            # True next state (normalized)
            z_next_true = jnp.array(norm_stats["z"].normalize(data["z_next"][idx:idx+1]))
            s_next_true = jnp.array(norm_stats["s"].normalize(data["s_next"][idx:idx+1]))

            z_err = float(jnp.mean((z_next_pred - z_next_true) ** 2))
            s_err = float(jnp.mean((s_next_pred - s_next_true) ** 2))
            z_errors.append(z_err)
            s_errors.append(s_err)

            # Use predicted state for next step (autoregressive rollout)
            z_cur = z_next_pred
            s_cur = s_next_pred

        all_z_errors.append(z_errors)
        all_s_errors.append(s_errors)

    return all_z_errors, all_s_errors


def main(_):
    rng = np.random.RandomState(FLAGS.seed)
    jax_rng = jax.random.PRNGKey(FLAGS.seed)

    # Load encoded dataset
    print(f"Loading encoded data from {FLAGS.encoded_data_path}...")
    with open(FLAGS.encoded_data_path, "rb") as f:
        dataset = pickle.load(f)

    data = {
        "z_t": dataset["z_t"],
        "s_t": dataset["s_t"],
        "a_t": dataset["a_t"],
        "z_next": dataset["z_next"],
        "s_next": dataset["s_next"],
    }
    episode_starts = dataset["episode_starts"]
    feature_dim = dataset["feature_dim"]
    num_cameras = dataset["num_cameras"]

    visual_dim = feature_dim * num_cameras
    proprio_dim = data["s_t"].shape[1]
    action_dim = data["a_t"].shape[1]

    print(f"Dataset: {len(data['z_t'])} transitions, {len(episode_starts)} episodes")
    print(f"Dims: visual={visual_dim}, proprio={proprio_dim}, action={action_dim}")

    # Split by episodes
    train_data, val_data = split_by_episodes(data, episode_starts, FLAGS.val_split, rng)
    print(f"Train: {len(train_data['z_t'])} transitions, Val: {len(val_data['z_t'])} transitions")

    # Compute normalization stats from training data only
    norm_stats = compute_norm_stats(train_data)
    print(f"Normalization stats computed from training set")

    # Normalize both splits
    train_norm = normalize_batch(train_data, norm_stats)
    val_norm = normalize_batch(val_data, norm_stats)

    # Create model
    hidden_dims = tuple(int(d) for d in FLAGS.hidden_dims.split(","))
    model = LatentDynamicsModel(
        hidden_dims=hidden_dims,
        visual_feature_dim=visual_dim,
        proprio_dim=proprio_dim,
        action_dim=action_dim,
    )

    jax_rng, init_rng = jax.random.split(jax_rng)
    state = create_train_state(init_rng, model, FLAGS.learning_rate)

    # Prepare norm stats as JAX arrays for JIT
    norm_stats_jax = None  # Not needed inside JIT currently

    # Convert val data to JAX arrays
    val_batch_jax = {k: jnp.array(v) for k, v in val_norm.items()}

    # Training loop
    n_train = len(train_norm["z_t"])
    steps_per_epoch = max(1, n_train // FLAGS.batch_size)

    best_val_loss = float("inf")
    epochs_without_improvement = 0
    train_history = []
    val_history = []

    print(f"\nTraining for {FLAGS.num_epochs} epochs ({steps_per_epoch} steps/epoch)...")
    print(f"Hidden dims: {hidden_dims}, LR: {FLAGS.learning_rate}, WD: {FLAGS.weight_decay}")
    print(f"Input noise: z={FLAGS.input_noise_z}, s={FLAGS.input_noise_s}")
    print(f"Early stopping patience: {FLAGS.early_stop_patience} epochs")
    print()

    for epoch in range(FLAGS.num_epochs):
        t0 = time.time()

        # Shuffle training data
        perm = rng.permutation(n_train)
        epoch_losses = []

        for step in range(steps_per_epoch):
            idx = perm[step * FLAGS.batch_size : (step + 1) * FLAGS.batch_size]
            batch = {k: jnp.array(v[idx]) for k, v in train_norm.items()}

            jax_rng, step_rng = jax.random.split(jax_rng)
            state, info = train_step(
                state, batch, step_rng, norm_stats_jax,
                FLAGS.input_noise_z, FLAGS.input_noise_s,
            )
            epoch_losses.append(float(info["total_loss"]))

        train_loss = np.mean(epoch_losses)
        train_history.append(train_loss)

        # Validation
        if (epoch + 1) % FLAGS.log_interval == 0 or epoch == 0:
            val_info = eval_step(state, val_batch_jax)
            val_loss = float(val_info["total_loss"])
            val_history.append(val_loss)

            dt = time.time() - t0
            print(
                f"Epoch {epoch+1:4d}/{FLAGS.num_epochs} | "
                f"Train: {train_loss:.6f} | Val: {val_loss:.6f} | "
                f"z={float(val_info['z_loss']):.6f} s={float(val_info['s_loss']):.6f} | "
                f"{dt:.1f}s"
            )

            # Save best model and track early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                epochs_without_improvement = 0
                save_checkpoint(
                    state, norm_stats, model, dataset,
                    FLAGS.output_dir, "best", val_info,
                )
            else:
                epochs_without_improvement += FLAGS.log_interval

            if epochs_without_improvement >= FLAGS.early_stop_patience:
                print(f"\nEarly stopping at epoch {epoch+1} (no improvement for {epochs_without_improvement} epochs)")
                break

    # Save final model
    val_info = eval_step(state, val_batch_jax)
    save_checkpoint(
        state, norm_stats, model, dataset,
        FLAGS.output_dir, "final", val_info,
    )

    # Multi-step rollout validation
    print("\n=== Multi-step Rollout Validation ===")
    z_errors, s_errors = multi_step_rollout(
        state, data, norm_stats, episode_starts,
        max_episodes=5, max_steps=50,
    )

    for i, (ze, se) in enumerate(zip(z_errors, s_errors)):
        steps_str = ", ".join(f"{e:.4f}" for e in ze[:10])
        print(f"Episode {i}: z_mse at steps 1-{min(10, len(ze))}: [{steps_str}]")

    # Save training history
    history_path = os.path.join(FLAGS.output_dir, "training_history.pkl")
    with open(history_path, "wb") as f:
        pickle.dump({
            "train_loss": train_history,
            "val_loss": val_history,
            "rollout_z_errors": z_errors,
            "rollout_s_errors": s_errors,
        }, f)
    print(f"\nTraining history saved to {history_path}")
    print(f"Best validation loss: {best_val_loss:.6f}")


def save_checkpoint(state, norm_stats, model, dataset_meta, output_dir, tag, val_info):
    """Save model checkpoint with normalization stats and config."""
    os.makedirs(output_dir, exist_ok=True)
    ckpt_path = os.path.join(output_dir, f"dynamics_{tag}.pkl")

    checkpoint = {
        "params": jax.device_get(state.params),
        "norm_stats": {
            k: {"mean": v.mean, "std": v.std}
            for k, v in norm_stats.items()
        },
        "config": {
            "hidden_dims": model.hidden_dims,
            "visual_feature_dim": model.visual_feature_dim,
            "proprio_dim": model.proprio_dim,
            "action_dim": model.action_dim,
        },
        "val_metrics": {k: float(v) for k, v in val_info.items()},
        "feature_dim": dataset_meta["feature_dim"],
        "num_cameras": dataset_meta["num_cameras"],
        "image_keys": dataset_meta.get("image_keys", []),
    }

    with open(ckpt_path, "wb") as f:
        pickle.dump(checkpoint, f)
    print(f"  Saved checkpoint: {ckpt_path}")


if __name__ == "__main__":
    app.run(main)
