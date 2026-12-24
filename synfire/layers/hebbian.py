"""Hebbian competitive learning layer with WTA and lateral inhibition."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from numpy.typing import NDArray

from synfire.core.config import HebbianConfig


@dataclass
class HebbianState:
    prototypes: NDArray  # (n_prototypes, input_dim)
    config: HebbianConfig


def _validate_real_finite(values: NDArray, name: str) -> None:
    if not np.issubdtype(values.dtype, np.number) or np.issubdtype(
        values.dtype, np.complexfloating
    ):
        raise ValueError(f"{name} must contain real numeric values")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must contain only finite values")


def _kmeans_plus_plus_init(
    data: NDArray, k: int, rng: np.random.Generator
) -> NDArray:
    """Initialize prototypes using k-means++ strategy."""
    n, d = data.shape
    prototypes = np.empty((k, d))

    # First prototype: random data point
    idx = rng.integers(0, n)
    prototypes[0] = data[idx]

    min_dists = np.full(n, np.inf)
    for i in range(1, k):
        new_dists = np.sum((data - prototypes[i - 1]) ** 2, axis=1)
        min_dists = np.minimum(min_dists, new_dists)
        total = min_dists.sum()
        # Squared distances can overflow even when the input data itself is
        # finite. In that case the usual normalization would produce NaN
        # probabilities from inf / inf. A uniform choice preserves a valid
        # k-means++ initialization without coercing the input data.
        probs = (
            np.ones(n) / n
            if not np.isfinite(total) or total < 1e-12
            else min_dists / total
        )
        idx = rng.choice(n, p=probs)
        prototypes[i] = data[idx]

    return prototypes


def init_hebbian(data: NDArray, config: HebbianConfig) -> HebbianState:
    """Initialize Hebbian layer with k-means++ prototype initialization.

    Args:
        data: Training data of shape (N, D) for initialization.
        config: Hebbian config.

    Returns:
        Initialized HebbianState.

    Raises:
        ValueError: If n_prototypes exceeds the number of data points.
    """
    data = np.asarray(data)
    if data.ndim != 2:
        raise ValueError(f"data must be 2D with shape (batch, features), got ndim={data.ndim}")
    _validate_real_finite(data, "data")
    if data.shape[1] == 0:
        raise ValueError("data must contain at least one feature")
    if config.n_prototypes > len(data):
        raise ValueError(
            f"n_prototypes ({config.n_prototypes}) must not exceed the number of "
            f"data points ({len(data)}). Reduce n_prototypes or provide more training data."
        )
    rng = np.random.default_rng(config.seed)
    prototypes = _kmeans_plus_plus_init(data, config.n_prototypes, rng)
    return HebbianState(prototypes=prototypes, config=config)


def _pairwise_sq_distances(x: NDArray, prototypes: NDArray) -> NDArray:
    """Compute pairwise squared L2 distances between inputs and prototypes.

    Uses ||x - p||^2 = ||x||^2 + ||p||^2 - 2 * (x @ p^T) to avoid materializing
    the full (batch, n_prototypes, D) broadcast tensor.

    Args:
        x: Input array of shape (batch, D).
        prototypes: Prototype array of shape (n_prototypes, D).

    Returns:
        Distance matrix of shape (batch, n_prototypes).
    """
    x = np.asarray(x)
    prototypes = np.asarray(prototypes)

    if x.ndim != 2:
        raise ValueError(f"x must be 2D with shape (batch, features), got ndim={x.ndim}")
    if prototypes.ndim != 2:
        raise ValueError(
            f"prototypes must be 2D with shape (n_prototypes, features), "
            f"got ndim={prototypes.ndim}"
        )
    if x.shape[1] != prototypes.shape[1]:
        raise ValueError(
            "x and prototypes must have the same number of features, "
            f"got {x.shape[1]} and {prototypes.shape[1]}"
        )
    _validate_real_finite(x, "x")
    _validate_real_finite(prototypes, "prototypes")

    calculation_dtype = np.result_type(x.dtype, prototypes.dtype, np.float64)
    x_calculation = x.astype(calculation_dtype, copy=False)
    prototypes_calculation = prototypes.astype(calculation_dtype, copy=False)
    # The norm identity is fast, but can produce ``inf - inf`` for large
    # finite values, including when a sample exactly equals a prototype.
    with np.errstate(over="ignore", invalid="ignore"):
        x_sq = np.sum(x_calculation ** 2, axis=1, keepdims=True)
        p_sq = np.sum(prototypes_calculation ** 2, axis=1, keepdims=True).T
        dists = x_sq + p_sq - 2.0 * (x_calculation @ prototypes_calculation.T)

    # The norm identity also loses precision when two large vectors are close:
    # their squared norms nearly cancel even though the result remains finite.
    # Recompute pairs whose result is within roundoff of that cancellation.
    with np.errstate(over="ignore", invalid="ignore"):
        eps = np.finfo(calculation_dtype).eps
        feature_count = x_calculation.shape[1]
        uncertainty = (4.0 * (feature_count + 2) * eps) * (x_sq + p_sq)
    unstable = ~np.isfinite(dists) | (dists <= uncertainty)
    if np.any(unstable):
        # Recompute only affected pairs. Work by row so temporary storage stays
        # bounded by the prototype matrix even for a batch of repeated inputs.
        with np.errstate(over="ignore", invalid="ignore"):
            for row in np.flatnonzero(np.any(unstable, axis=1)):
                cols = np.flatnonzero(unstable[row])
                difference = x_calculation[row] - prototypes_calculation[cols]
                dists[row, cols] = np.sum(difference * difference, axis=1)
    np.maximum(dists, 0.0, out=dists)
    return dists


def assign(state: HebbianState, x: NDArray) -> NDArray:
    """Winner-Take-All assignment: each input goes to nearest prototype.

    Args:
        state: Hebbian state.
        x: Input of shape (batch, D).

    Returns:
        Cluster indices of shape (batch,).
    """
    x = np.asarray(x)
    prototypes = np.asarray(state.prototypes)
    if x.ndim != 2:
        raise ValueError(f"x must be 2D with shape (batch, features), got ndim={x.ndim}")
    if prototypes.ndim != 2:
        raise ValueError(
            "prototypes must be 2D with shape (n_prototypes, features), "
            f"got ndim={prototypes.ndim}"
        )
    if x.shape[1] != prototypes.shape[1]:
        raise ValueError(
            "x and prototypes must have the same number of features, "
            f"got {x.shape[1]} and {prototypes.shape[1]}"
        )
    if np.issubdtype(x.dtype, np.integer) and np.issubdtype(
        prototypes.dtype, np.integer
    ):
        # Float64 rounds adjacent int64 values above 2**53, so compare these
        # distances with Python integers before selecting the nearest prototype.
        labels = np.empty(len(x), dtype=np.intp)
        for row, sample in enumerate(x):
            labels[row] = min(
                range(len(prototypes)),
                key=lambda index: sum(
                    (int(value) - int(prototype)) ** 2
                    for value, prototype in zip(sample, prototypes[index], strict=True)
                ),
            )
        return labels
    dists = _pairwise_sq_distances(x, prototypes)
    labels = np.argmin(dists, axis=1)

    # Squared distances can overflow for every prototype even though the
    # relative distances are well-defined. Rescale those rows by one common
    # factor before comparing so the nearest prototype is still selected.
    for row in np.flatnonzero(~np.isfinite(dists).any(axis=1)):
        scale = max(
            np.max(np.abs(x[row])),
            np.max(np.abs(prototypes)),
            1.0,
        )
        difference = x[row] / scale - prototypes / scale
        scaled_dists = np.sum(difference * difference, axis=1)
        labels[row] = int(np.argmin(scaled_dists))
    return labels


def distances_to_prototypes(state: HebbianState, x: NDArray) -> NDArray:
    """Compute distance from each input to its nearest prototype.

    Returns:
        Distances of shape (batch,).
    """
    x = np.asarray(x)
    prototypes = np.asarray(state.prototypes)
    if x.ndim != 2:
        raise ValueError(f"x must be 2D with shape (batch, features), got ndim={x.ndim}")
    if prototypes.ndim != 2:
        raise ValueError(
            "prototypes must be 2D with shape (n_prototypes, features), "
            f"got ndim={prototypes.ndim}"
        )
    if x.shape[1] != prototypes.shape[1]:
        raise ValueError(
            "x and prototypes must have the same number of features, "
            f"got {x.shape[1]} and {prototypes.shape[1]}"
        )
    integer_inputs = np.issubdtype(x.dtype, np.integer) and np.issubdtype(
        prototypes.dtype, np.integer
    )
    precision_limit = 2**53

    def exceeds_float_precision(values: NDArray) -> bool:
        if np.issubdtype(values.dtype, np.unsignedinteger):
            return bool(np.any(values > precision_limit))
        return bool(
            np.any(values > precision_limit) or np.any(values < -precision_limit)
        )

    if integer_inputs and (
        exceeds_float_precision(x) or exceeds_float_precision(prototypes)
    ):
        distances = np.empty(len(x), dtype=np.float64)
        for row, sample in enumerate(x):
            exact_distance = min(
                sum(
                    (int(value) - int(prototype)) ** 2
                    for value, prototype in zip(sample, candidate, strict=True)
                )
                for candidate in prototypes
            )
            try:
                distances[row] = exact_distance
            except OverflowError:
                distances[row] = np.inf
        return distances

    dists = _pairwise_sq_distances(x, prototypes)
    return np.min(dists, axis=1)



def update_step(state: HebbianState, x: NDArray) -> HebbianState:
    """Single Hebbian update: move winner toward input, push losers away.

    Args:
        state: Current state.
        x: Single batch of inputs, shape (batch, D).

    Returns:
        Updated state.
    """
    winners = assign(state, x)
    new_prototypes = state.prototypes.copy()
    lr = state.config.lr
    inhibition = state.config.inhibition_strength
    n_proto = state.config.n_prototypes
    batch_size = len(x)

    # Winner attraction: compute per-prototype mean displacement
    one_hot = np.zeros((batch_size, n_proto))
    one_hot[np.arange(batch_size), winners] = 1.0
    counts = one_hot.sum(axis=0)  # (n_proto,)
    # Sum of (x_i - prototype_j) for samples assigned to j
    # x weighted by assignment: (n_proto, D)
    weighted_sum = one_hot.T @ x  # (n_proto, D)
    active = counts > 0
    mean_input = np.zeros_like(new_prototypes)
    mean_input[active] = weighted_sum[active] / counts[active, np.newaxis]
    displacement = mean_input - new_prototypes
    new_prototypes[active] += lr * displacement[active]

    # Lateral inhibition (vectorized): push each prototype away from non-assigned inputs.
    # assignment_mask[j, i] = True if sample i was NOT won by prototype j.
    # Shape: (n_proto, batch_size)
    assignment_mask = (np.arange(n_proto)[:, np.newaxis] != winners[np.newaxis, :])

    # Pairwise difference: proto_j - x_i for all (j, i).
    # new_prototypes: (n_proto, D) -> (n_proto, 1, D)
    # x:              (batch, D)  -> (1, batch, D)
    # repel_vecs:     (n_proto, batch, D)
    repel_vecs = new_prototypes[:, np.newaxis, :] - x[np.newaxis, :, :]

    # Normalize to unit vectors
    norms = np.linalg.norm(repel_vecs, axis=2, keepdims=True) + 1e-12
    repel_units = repel_vecs / norms  # (n_proto, batch, D)

    # Zero out winner contributions using the assignment mask
    # mask: (n_proto, batch, 1) broadcast over D
    mask = assignment_mask[:, :, np.newaxis].astype(repel_units.dtype)
    masked_repel = repel_units * mask  # (n_proto, batch, D)

    # Denominator: number of non-winner samples per prototype (avoid div-by-zero)
    n_non_winners = assignment_mask.sum(axis=1, keepdims=True)[:, :, np.newaxis]  # (n_proto,1,1)
    n_non_winners = np.maximum(n_non_winners, 1)

    # Mean repulsion vector per prototype (n_proto, D)
    mean_repel = masked_repel.sum(axis=1) / n_non_winners.squeeze(axis=(1, 2))[:, np.newaxis]

    new_prototypes += inhibition * lr * mean_repel

    if not np.all(np.isfinite(new_prototypes)):
        raise RuntimeError(
            "Non-finite values detected in Hebbian prototypes after update. "
            "Try reducing the learning rate or inhibition_strength."
        )

    return HebbianState(prototypes=new_prototypes, config=state.config)


def train_hebbian(
    state: HebbianState, data: NDArray, batch_size: int = 64
) -> HebbianState:
    """Train Hebbian layer for configured epochs.

    Args:
        state: Initial state.
        data: Training data of shape (N, D).
        batch_size: Mini-batch size for updates.

    Returns:
        Trained state.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, Integral):
        raise ValueError(f"batch_size must be an integer, got {batch_size!r}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    data = np.asarray(data)
    if data.ndim != 2:
        raise ValueError(f"data must be 2D with shape (batch, features), got ndim={data.ndim}")
    _validate_real_finite(data, "data")
    if len(data) == 0:
        raise ValueError("data must contain at least one sample")

    rng = np.random.default_rng(state.config.seed)
    n = len(data)

    for _ in range(state.config.epochs):
        indices = rng.permutation(n)
        for start in range(0, n, batch_size):
            batch = data[indices[start : start + batch_size]]
            state = update_step(state, batch)

    return state
