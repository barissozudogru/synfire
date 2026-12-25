"""Analysis utilities: per-layer decomposition and prototype utilization."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real

import numpy as np
from numpy.typing import NDArray

from synfire.layers.ff_layer import goodness
from synfire.layers.ff_stack import FFStackState, forward_stack
from synfire.layers.hebbian import HebbianState, assign


def layer_anomaly_decomposition(
    stack: FFStackState,
    x: NDArray,
    threshold: float | None = None,
) -> NDArray:
    """Compute per-layer goodness deficit for each input sample.

    The deficit is ``threshold - goodness(activations)``. A positive value
    means the layer's activations failed to reach the threshold (anomalous).

    Args:
        stack: Trained FF stack.
        x: Input array of shape (batch, input_dim).
        threshold: Goodness threshold. Uses the first layer's config threshold
            when None.

    Returns:
        Array of shape (batch, n_layers) where entry [i, j] is the goodness
        deficit for sample i at layer j.
    """
    if threshold is None:
        threshold = stack.layers[0].config.threshold
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, Real)
        or not math.isfinite(threshold)
    ):
        raise ValueError("threshold must be a finite real number")

    x = np.asarray(x)
    activations = forward_stack(stack, x)
    deficits = np.stack(
        [threshold - goodness(acts) for acts in activations], axis=1
    )
    return deficits


@dataclass
class LayerStats:
    """Per-layer activation statistics.

    Attributes:
        layer_index: Zero-based layer index.
        mean_activation: Mean activation value across all units and samples.
        std_activation: Standard deviation of activations.
        sparsity: Fraction of zero (dead) activations (ReLU produces zeros
            for negative pre-activations).
        mean_goodness: Mean goodness score across samples.
        std_goodness: Standard deviation of goodness scores.
    """

    layer_index: int
    mean_activation: float
    std_activation: float
    sparsity: float
    mean_goodness: float
    std_goodness: float


def _safe_mean_std(values: NDArray) -> tuple[float, float]:
    """Compute mean and standard deviation without intermediate float64 overflow."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0

    scale = float(np.max(np.abs(arr)))
    if scale == 0.0:
        return 0.0, 0.0
    if not math.isfinite(scale):
        return float(arr.mean()), float(arr.std())

    # Scale to [-1, 1] before reducing so sums and squared deviations stay finite.
    scaled = arr / scale
    scaled_mean = float(np.clip(scaled.mean(), -1.0, 1.0))
    scaled_std = float(min(scaled.std(), 1.0))
    return scaled_mean * scale, scaled_std * scale


def activation_statistics(
    stack: FFStackState,
    x: NDArray,
) -> list[LayerStats]:
    """Compute per-layer activation statistics for a batch of inputs.

    Args:
        stack: Trained FF stack.
        x: Finite real-valued numeric array of shape (batch, input_dim).

    Returns:
        List of ``LayerStats``, one per layer.
    """
    x = np.asarray(x)
    if x.ndim != 2:
        raise ValueError(f"x must be 2D with shape (batch, input_dim), got ndim={x.ndim}")
    if not np.issubdtype(x.dtype, np.number) or np.issubdtype(
        x.dtype, np.complexfloating
    ):
        raise ValueError("x must contain real numeric values")
    if not np.isfinite(x).all():
        raise ValueError("x must contain only finite values")
    if len(x) == 0:
        raise ValueError("x must contain at least one sample")

    activations = forward_stack(stack, x)
    stats = []
    for i, acts in enumerate(activations):
        g = goodness(acts)
        mean_activation, std_activation = _safe_mean_std(acts)
        mean_goodness, std_goodness = _safe_mean_std(g)
        stats.append(
            LayerStats(
                layer_index=i,
                mean_activation=mean_activation,
                std_activation=std_activation,
                sparsity=float((acts == 0.0).mean()),
                mean_goodness=mean_goodness,
                std_goodness=std_goodness,
            )
        )
    return stats


def prototype_utilization(
    hebbian: HebbianState,
    representations: NDArray,
) -> NDArray:
    """Count how many representations are assigned to each prototype.

    Args:
        hebbian: Trained Hebbian state.
        representations: Array of shape (batch, repr_dim).

    Returns:
        Integer array of shape (n_prototypes,) with assignment counts.
    """
    representations = np.asarray(representations)
    if representations.ndim != 2:
        raise ValueError(
            f"representations must be 2D with shape (batch, features), "
            f"got ndim={representations.ndim}"
        )
    if not np.issubdtype(representations.dtype, np.number) or np.issubdtype(
        representations.dtype, np.complexfloating
    ):
        raise ValueError("representations must contain real numeric values")
    if not np.isfinite(representations).all():
        raise ValueError("representations must contain only finite values")

    labels = assign(hebbian, representations)
    counts = np.bincount(labels, minlength=hebbian.config.n_prototypes)
    return counts
