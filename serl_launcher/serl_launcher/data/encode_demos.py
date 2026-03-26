"""
Encode demo transitions from raw images to ResNet-10 latent features.

Extracts frozen pre-pooling ResNet-10 features from demo images, applies PCA
for dimensionality reduction, and produces a latent dataset for dynamics model
training.

Usage:
    python -m serl_launcher.data.encode_demos \
        --demo_path data/ram_insertion2_20_demos_2026-03-12_11-17-42.pkl \
        --output_path data/ram_insertion2_20_demos_encoded.pkl \
        --feature_dim 256
"""

import os
import pickle
from collections import defaultdict
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from absl import app, flags
from sklearn.decomposition import PCA
from tqdm import tqdm

from serl_launcher.vision.resnet_v1 import resnetv1_configs

FLAGS = flags.FLAGS
flags.DEFINE_string("demo_path", None, "Path to demo pickle file")
flags.DEFINE_string("output_path", None, "Path to save encoded dataset")
flags.DEFINE_integer("feature_dim", 256, "Target feature dimension per camera after PCA")
flags.DEFINE_integer("batch_size", 64, "Batch size for encoding images")
flags.DEFINE_list(
    "image_keys", ["wrist_1", "wrist_2"], "Image keys in the observation dict"
)
flags.mark_flags_as_required(["demo_path", "output_path"])


def download_resnet10_params():
    """Download or load pretrained ResNet-10 params (same logic as train_utils)."""
    import requests

    file_name = "resnet10_params.pkl"
    file_path = os.path.expanduser("~/.serl/")
    os.makedirs(file_path, exist_ok=True)
    file_path = os.path.join(file_path, file_name)

    if os.path.exists(file_path):
        print(f"ResNet-10 weights found at '{file_path}'.")
    else:
        url = f"https://github.com/rail-berkeley/serl/releases/download/resnet10/{file_name}"
        print(f"Downloading ResNet-10 weights from {url}")
        response = requests.get(url, stream=True)
        total_size = int(response.headers.get("content-length", 0))
        with open(file_path, "wb") as f:
            downloaded = 0
            for data in response.iter_content(1024):
                f.write(data)
                downloaded += len(data)
                if total_size > 0:
                    pct = downloaded / total_size * 100
                    print(f"\r  {pct:.1f}%", end="", flush=True)
        print("\nDownload complete!")

    with open(file_path, "rb") as f:
        encoder_params = pickle.load(f)

    param_count = sum(x.size for x in jax.tree_util.tree_leaves(encoder_params))
    print(f"Loaded {param_count / 1e6:.1f}M ResNet-10 params")
    return encoder_params


def create_frozen_encoder():
    """Create a frozen ResNet-10 encoder (pre_pooling=True, stop_gradient)."""
    encoder = resnetv1_configs["resnetv1-10-frozen"](
        pre_pooling=True,
        name="pretrained_encoder",
    )
    return encoder


def init_encoder(encoder, pretrained_params, image_shape=(128, 128, 3)):
    """Initialize encoder and load pretrained weights."""
    rng = jax.random.PRNGKey(0)
    dummy_input = jnp.zeros((1, *image_shape), dtype=jnp.float32)
    variables = encoder.init(rng, dummy_input, train=False)
    params = variables["params"]

    # Replace initialized params with pretrained ones
    new_params = {}
    for k in params:
        if k in pretrained_params:
            new_params[k] = pretrained_params[k]
            print(f"  Loaded pretrained weights for: {k}")
        else:
            new_params[k] = params[k]
            print(f"  Kept initialized weights for: {k}")

    return new_params


@partial(jax.jit, static_argnums=(0,))
def encode_batch(encoder, params, images):
    """Encode a batch of images through frozen ResNet-10.

    Args:
        encoder: The ResNet encoder module.
        params: Pretrained encoder params.
        images: (B, H, W, C) uint8 images.

    Returns:
        (B, H', W', C') pre-pooling feature maps.
    """
    return encoder.apply({"params": params}, images, train=False)


def encode_all_images(encoder, params, images, batch_size=64):
    """Encode all images in batches, returning flattened feature vectors.

    Args:
        encoder: The ResNet encoder module.
        params: Pretrained encoder params.
        images: (N, H, W, C) uint8 images.
        batch_size: Batch size for encoding.

    Returns:
        (N, feature_map_flat) flattened pre-pooling features.
    """
    n = len(images)
    all_features = []

    for start in tqdm(range(0, n, batch_size), desc="Encoding images"):
        end = min(start + batch_size, n)
        batch = jnp.array(images[start:end])
        features = encode_batch(encoder, params, batch)
        # Flatten spatial dims: (B, H', W', C') -> (B, H'*W'*C')
        features = features.reshape(features.shape[0], -1)
        all_features.append(np.array(features))

    return np.concatenate(all_features, axis=0)


def detect_episode_boundaries(transitions):
    """Detect episode start indices from done signals."""
    episode_starts = [0]
    for i, t in enumerate(transitions):
        if t["dones"] and i + 1 < len(transitions):
            episode_starts.append(i + 1)
    return episode_starts


def main(_):
    print(f"Loading demos from {FLAGS.demo_path}...")
    with open(FLAGS.demo_path, "rb") as f:
        transitions = pickle.load(f)
    print(f"Loaded {len(transitions)} transitions")

    image_keys = FLAGS.image_keys
    print(f"Image keys: {image_keys}")

    # Detect episodes
    episode_starts = detect_episode_boundaries(transitions)
    print(f"Found {len(episode_starts)} episodes")

    # Extract raw data arrays
    print("Extracting raw observations...")
    all_images = {key: [] for key in image_keys}
    all_next_images = {key: [] for key in image_keys}
    all_states = []
    all_next_states = []
    all_actions = []
    all_rewards = []
    all_dones = []

    for t in transitions:
        obs = t["observations"]
        next_obs = t["next_observations"]

        for key in image_keys:
            # Images may have leading batch dim (1, H, W, C) -> squeeze
            img = np.array(obs[key])
            if img.ndim == 4 and img.shape[0] == 1:
                img = img[0]
            all_images[key].append(img)

            next_img = np.array(next_obs[key])
            if next_img.ndim == 4 and next_img.shape[0] == 1:
                next_img = next_img[0]
            all_next_images[key].append(next_img)

        state = np.array(obs["state"])
        if state.ndim == 2 and state.shape[0] == 1:
            state = state[0]
        all_states.append(state)

        next_state = np.array(next_obs["state"])
        if next_state.ndim == 2 and next_state.shape[0] == 1:
            next_state = next_state[0]
        all_next_states.append(next_state)

        all_actions.append(np.array(t["actions"]))
        all_rewards.append(float(t["rewards"]))
        all_dones.append(bool(t["dones"]))

    all_states = np.array(all_states, dtype=np.float32)
    all_next_states = np.array(all_next_states, dtype=np.float32)
    all_actions = np.array(all_actions, dtype=np.float32)
    all_rewards = np.array(all_rewards, dtype=np.float32)
    all_dones = np.array(all_dones, dtype=bool)

    for key in image_keys:
        all_images[key] = np.array(all_images[key], dtype=np.uint8)
        all_next_images[key] = np.array(all_next_images[key], dtype=np.uint8)

    print(f"  States shape: {all_states.shape}")
    print(f"  Actions shape: {all_actions.shape}")
    print(f"  Rewards: {all_rewards.sum():.0f} positive / {len(all_rewards)} total")
    for key in image_keys:
        print(f"  {key} images shape: {all_images[key].shape}")

    # Create and initialize frozen encoder
    print("\nInitializing frozen ResNet-10 encoder...")
    pretrained_params = download_resnet10_params()
    encoder = create_frozen_encoder()
    encoder_params = init_encoder(encoder, pretrained_params)

    # Encode a single image to get the pre-pooling output shape
    test_img = jnp.array(all_images[image_keys[0]][:1])
    test_out = encode_batch(encoder, encoder_params, test_img)
    pre_pool_shape = test_out.shape[1:]  # (H', W', C')
    pre_pool_flat_dim = int(np.prod(pre_pool_shape))
    print(f"Pre-pooling output shape per image: {pre_pool_shape} ({pre_pool_flat_dim} flat)")

    # Encode all images for all cameras
    print("\nEncoding all images through frozen ResNet-10...")
    raw_features = {}
    raw_next_features = {}

    for key in image_keys:
        print(f"\n  Encoding {key} observations...")
        raw_features[key] = encode_all_images(
            encoder, encoder_params, all_images[key], FLAGS.batch_size
        )
        print(f"  Encoding {key} next_observations...")
        raw_next_features[key] = encode_all_images(
            encoder, encoder_params, all_next_images[key], FLAGS.batch_size
        )
        print(f"  {key} features shape: {raw_features[key].shape}")

    # Concatenate all camera features for PCA fitting
    # Shape: (N, num_cameras * pre_pool_flat_dim)
    all_raw = np.concatenate(
        [raw_features[key] for key in image_keys], axis=1
    )
    all_raw_next = np.concatenate(
        [raw_next_features[key] for key in image_keys], axis=1
    )
    total_raw_dim = all_raw.shape[1]
    print(f"\nConcatenated raw feature dim: {total_raw_dim}")

    # Fit PCA on all features (both obs and next_obs for consistency)
    target_dim = FLAGS.feature_dim * len(image_keys)
    print(f"Fitting PCA: {total_raw_dim} -> {target_dim} dims...")

    pca_fit_data = np.concatenate([all_raw, all_raw_next], axis=0)
    pca = PCA(n_components=target_dim)
    pca.fit(pca_fit_data)

    explained_var = pca.explained_variance_ratio_.sum()
    print(f"PCA explained variance: {explained_var:.4f}")

    # Transform features
    z_t = pca.transform(all_raw).astype(np.float32)
    z_next = pca.transform(all_raw_next).astype(np.float32)
    print(f"Reduced feature shape: {z_t.shape}")

    # Compute and log dataset statistics
    print("\n=== Dataset Statistics ===")
    print(f"Transitions: {len(z_t)}")
    print(f"Episodes: {len(episode_starts)}")

    ep_lengths = []
    for i in range(len(episode_starts)):
        end = episode_starts[i + 1] if i + 1 < len(episode_starts) else len(z_t)
        ep_lengths.append(end - episode_starts[i])
    print(f"Episode lengths: mean={np.mean(ep_lengths):.1f}, "
          f"min={np.min(ep_lengths)}, max={np.max(ep_lengths)}")

    print(f"\nVisual features (z_t):")
    print(f"  mean: {z_t.mean():.4f}, std: {z_t.std():.4f}")
    print(f"  range: [{z_t.min():.4f}, {z_t.max():.4f}]")

    print(f"Proprio states (s_t):")
    print(f"  mean: {all_states.mean(axis=0)[:6]}")
    print(f"  std:  {all_states.std(axis=0)[:6]}")

    print(f"Actions (a_t):")
    print(f"  mean: {all_actions.mean(axis=0)}")
    print(f"  std:  {all_actions.std(axis=0)}")
    print(f"  range: [{all_actions.min():.4f}, {all_actions.max():.4f}]")

    print(f"Rewards: {all_rewards.sum():.0f} positive ({all_rewards.mean()*100:.1f}%)")

    # Build output dataset
    encoded_dataset = {
        "z_t": z_t,
        "s_t": all_states,
        "a_t": all_actions,
        "z_next": z_next,
        "s_next": all_next_states,
        "rewards": all_rewards,
        "dones": all_dones,
        "episode_starts": episode_starts,
        "pca_model": pca,
        "feature_dim": FLAGS.feature_dim,
        "num_cameras": len(image_keys),
        "image_keys": image_keys,
        "pre_pool_shape": pre_pool_shape,
    }

    # Save
    os.makedirs(os.path.dirname(FLAGS.output_path) or ".", exist_ok=True)
    with open(FLAGS.output_path, "wb") as f:
        pickle.dump(encoded_dataset, f)
    print(f"\nSaved encoded dataset to {FLAGS.output_path}")
    print(f"  z_t: {z_t.shape}, s_t: {all_states.shape}, a_t: {all_actions.shape}")


if __name__ == "__main__":
    app.run(main)
