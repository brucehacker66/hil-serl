"""
Nearest-neighbor image lookup for the latent dynamics simulator (Plan B).

Maps latent feature vectors (PCA-reduced ResNet-10 features) to real demo images
via cosine similarity. Used by LatentSimEnvPlanB to return realistic observations
without a learned decoder.

The library contains entries from both z_t and z_next of every demo transition,
giving ~2N entries for N transitions. Each entry stores the corresponding raw
images from the demo data.
"""

import pickle

import numpy as np


class ImageLookup:
    """Maps latent feature vectors to nearest real demo images.

    Builds a library of (feature_vector, images) pairs from the encoded and
    raw demo data. At query time, finds the nearest neighbor by cosine
    similarity and returns the corresponding images.

    Attributes:
        z_library: (L, z_dim) normalized feature vectors.
        images: dict mapping image_key -> (L, H, W, C) uint8 arrays.
    """

    def __init__(self, demo_path, encoded_path, image_keys=None):
        """
        Args:
            demo_path: Path to raw demo pickle (with images).
            encoded_path: Path to encoded demo pickle (with z_t, z_next).
            image_keys: List of image keys to load. Defaults to encoded data's keys.
        """
        # Load encoded features
        with open(encoded_path, "rb") as f:
            encoded = pickle.load(f)

        z_t = encoded["z_t"]       # (N, z_dim)
        z_next = encoded["z_next"] # (N, z_dim)

        if image_keys is None:
            image_keys = encoded.get("image_keys", ["wrist_1", "wrist_2"])
        self.image_keys = image_keys

        # Load raw demo images
        with open(demo_path, "rb") as f:
            transitions = pickle.load(f)

        assert len(transitions) == len(z_t), (
            f"Mismatch: {len(transitions)} transitions vs {len(z_t)} encoded entries"
        )

        # Extract images: for each transition, store obs images (paired with z_t)
        # and next_obs images (paired with z_next)
        obs_images = {k: [] for k in image_keys}
        next_images = {k: [] for k in image_keys}

        for t in transitions:
            for k in image_keys:
                img = np.array(t["observations"][k])
                if img.ndim == 4 and img.shape[0] == 1:
                    img = img[0]  # (1,H,W,C) -> (H,W,C)
                obs_images[k].append(img)

                nimg = np.array(t["next_observations"][k])
                if nimg.ndim == 4 and nimg.shape[0] == 1:
                    nimg = nimg[0]
                next_images[k].append(nimg)

        # Build library: concatenate z_t entries with obs images, z_next with next images
        # This gives ~2N entries total
        z_library = np.concatenate([z_t, z_next], axis=0)  # (2N, z_dim)

        self.images = {}
        for k in image_keys:
            obs_arr = np.array(obs_images[k], dtype=np.uint8)   # (N, H, W, C)
            next_arr = np.array(next_images[k], dtype=np.uint8) # (N, H, W, C)
            self.images[k] = np.concatenate([obs_arr, next_arr], axis=0)  # (2N, H, W, C)

        # Pre-normalize for cosine similarity
        norms = np.linalg.norm(z_library, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-8)
        self.z_library_normed = (z_library / norms).astype(np.float32)  # (2N, z_dim)

        self._n_entries = len(self.z_library_normed)
        self._z_dim = z_library.shape[1]

        # Store raw (unnormalized) library for diagnostics
        self.z_library = z_library.astype(np.float32)

    def lookup(self, z_query):
        """Find the demo images whose encoding is closest to z_query.

        Args:
            z_query: (z_dim,) or (1, z_dim) latent feature vector.

        Returns:
            dict mapping image_key -> (H, W, C) uint8 image.
        """
        z_query = np.asarray(z_query, dtype=np.float32).reshape(-1)
        norm = np.linalg.norm(z_query)
        if norm < 1e-8:
            # Zero vector — return first entry as fallback
            best_idx = 0
        else:
            z_normed = z_query / norm
            # Cosine similarity via dot product (both vectors are unit-norm)
            similarities = self.z_library_normed @ z_normed  # (2N,)
            best_idx = int(np.argmax(similarities))

        return {k: self.images[k][best_idx] for k in self.image_keys}

    def lookup_with_score(self, z_query):
        """Like lookup(), but also returns the cosine similarity score.

        Returns:
            (images_dict, cosine_similarity)
        """
        z_query = np.asarray(z_query, dtype=np.float32).reshape(-1)
        norm = np.linalg.norm(z_query)
        if norm < 1e-8:
            return {k: self.images[k][0] for k in self.image_keys}, 0.0

        z_normed = z_query / norm
        similarities = self.z_library_normed @ z_normed
        best_idx = int(np.argmax(similarities))
        best_score = float(similarities[best_idx])

        return {k: self.images[k][best_idx] for k in self.image_keys}, best_score

    @property
    def num_entries(self):
        return self._n_entries

    @property
    def z_dim(self):
        return self._z_dim

    def __repr__(self):
        img_shapes = {k: v.shape for k, v in self.images.items()}
        return (
            f"ImageLookup(entries={self._n_entries}, z_dim={self._z_dim}, "
            f"images={img_shapes})"
        )
