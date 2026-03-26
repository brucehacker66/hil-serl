"""
Latent dynamics model for the learned simulator.

Predicts (z_{t+1}, s_{t+1}) given (z_t, s_t, a_t) using residual prediction.
The model is a pure physics simulator — reward comes from the existing
pre-trained reward classifier, not from this model.

Architecture:
    Input: concat(z_t, s_t, a_t)
    → Dense(hidden) → ReLU → LayerNorm
    → Dense(hidden) → ReLU → LayerNorm
    → Dense(hidden) → ReLU
    → Two output heads:
        dz = Dense(visual_feature_dim)  → z_next = z_t + dz  (residual)
        ds = Dense(proprio_dim)         → s_next = s_t + ds   (residual)
"""

from typing import Sequence, Tuple

import flax.linen as nn
import jax.numpy as jnp

from serl_launcher.common.common import default_init


class LatentDynamicsModel(nn.Module):
    """MLP dynamics model with residual state prediction (physics only).

    Attributes:
        hidden_dims: Sequence of hidden layer sizes.
        visual_feature_dim: Dimensionality of visual features (total across all cameras).
        proprio_dim: Dimensionality of proprioceptive state.
        action_dim: Dimensionality of the action space.
        dropout_rate: Dropout rate for regularization (None to disable).
    """

    hidden_dims: Sequence[int] = (512, 512, 512)
    visual_feature_dim: int = 512
    proprio_dim: int = 19
    action_dim: int = 6
    dropout_rate: float = 0.1

    @nn.compact
    def __call__(
        self,
        z_t: jnp.ndarray,
        s_t: jnp.ndarray,
        a_t: jnp.ndarray,
        train: bool = False,
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Forward pass: predict next state (physics only).

        Args:
            z_t: Visual features at time t. Shape: (B, visual_feature_dim).
            s_t: Proprioceptive state at time t. Shape: (B, proprio_dim).
            a_t: Action at time t. Shape: (B, action_dim).
            train: Whether in training mode (enables dropout).

        Returns:
            Tuple of:
                z_next: Predicted visual features at t+1. Shape: (B, visual_feature_dim).
                s_next: Predicted proprio state at t+1. Shape: (B, proprio_dim).
        """
        x = jnp.concatenate([z_t, s_t, a_t], axis=-1)

        for i, dim in enumerate(self.hidden_dims):
            x = nn.Dense(dim, kernel_init=default_init())(x)
            if self.dropout_rate is not None and self.dropout_rate > 0:
                x = nn.Dropout(rate=self.dropout_rate)(x, deterministic=not train)
            # LayerNorm on all but last hidden layer
            if i < len(self.hidden_dims) - 1:
                x = nn.LayerNorm()(x)
            x = nn.relu(x)

        # Output heads
        dz = nn.Dense(self.visual_feature_dim, kernel_init=default_init())(x)
        ds = nn.Dense(self.proprio_dim, kernel_init=default_init())(x)

        # Residual prediction
        z_next = z_t + dz
        s_next = s_t + ds

        return z_next, s_next
