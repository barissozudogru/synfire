"""Sliding window extraction and pair construction for time series."""

from __future__ import annotations

from numbers import Integral

import numpy as np
from numpy.typing import NDArray

from synfire.core.config import WindowConfig


def sliding_windows(series: NDArray, config: WindowConfig | None = None) -> NDArray:
    """Extract sliding windows from a time series.

    Args:
        series: 1D array of shape (T,) or 2D array of shape (T, C).
        config: Window configuration. Uses defaults if None.

    Returns:
        Array of shape (N, window_size) for univariate or (N, window_size * C) for multivariate,
        where N = (T - window_size) // stride + 1.
    """
    if config is None:
        config = WindowConfig()

    # Accept array-like inputs consistently with the public pipeline methods.
    # Validation below relies on ndarray attributes, so conversion must happen
    # before inspecting the shape or dtype.
    series = np.asarray(series)

    if series.ndim not in (1, 2):
        raise ValueError(f"series must be 1D or 2D, got ndim={series.ndim}")
    if not np.issubdtype(series.dtype, np.number) or np.issubdtype(
        series.dtype, np.complexfloating
    ):
        raise ValueError(f"series must contain real numeric values, got dtype={series.dtype}")
    if not np.isfinite(series).all():
        raise ValueError("series contains non-finite values (NaN or Inf)")

    if series.ndim == 1:
        series = series[:, np.newaxis]

    T, C = series.shape
    if C == 0:
        raise ValueError("series must contain at least one channel")
    w = config.window_size
    s = config.stride

    n_windows = (T - w) // s + 1
    if n_windows <= 0:
        raise ValueError(
            f"Series length {T} too short for window_size={w} and stride={s}"
        )

    # When only the first window fits, the stride is never used to reach
    # another window and may exceed NumPy's platform integer range.
    if n_windows == 1:
        indices = np.arange(w)[np.newaxis, :]
    else:
        indices = np.arange(w)[np.newaxis, :] + np.arange(n_windows)[:, np.newaxis] * s
    windows = series[indices]  # (N, w, C)
    return windows.reshape(n_windows, w * C)


def make_consecutive_pairs(windows: NDArray) -> tuple[NDArray, NDArray]:
    """Create positive pairs from consecutive windows.

    Returns:
        Tuple of (left, right) arrays, each of shape (N-1, D) where D is the
        flattened window dimension.
    """
    windows = np.asarray(windows)
    if windows.ndim != 2:
        raise ValueError(f"windows must be 2D, got ndim={windows.ndim}")
    return windows[:-1], windows[1:]


def make_random_pairs(
    windows: NDArray, rng: np.random.Generator, min_gap: int = 5
) -> tuple[NDArray, NDArray]:
    """Create negative pairs by pairing each window with a random non-adjacent one.

    Args:
        windows: Array of shape (N, D).
        rng: NumPy random generator.
        min_gap: Minimum index distance between paired windows.

    Returns:
        Tuple of (left, right) arrays, each of shape (N, D).
    """
    windows = np.asarray(windows)
    if windows.ndim != 2:
        raise ValueError(f"windows must be 2D, got ndim={windows.ndim}")
    if isinstance(min_gap, bool) or not isinstance(min_gap, Integral):
        raise ValueError(f"min_gap must be an integer, got {min_gap!r}")
    if min_gap < 0:
        raise ValueError(f"min_gap must be >= 0, got {min_gap}")

    n = len(windows)

    if n < 2:
        # A negative pair must contain two distinct windows. With fewer than
        # two inputs there is no valid pair to return.
        return windows[:0], windows[:0].copy()

    if min_gap == 0:
        # Negative pairs still need to use a different window. A zero gap
        # means no minimum separation, not permission to pair a window with
        # itself.
        offsets = rng.integers(1, n, size=n)
        right_indices = (np.arange(n) + offsets) % n
    elif n <= min_gap:
        # Fallback: not enough windows for the gap constraint, pair with any other
        offsets = rng.integers(1, n, size=n)
        right_indices = (np.arange(n) + offsets) % n
    else:
        # Valid offsets: [min_gap, n - min_gap] to ensure circular gap >= min_gap
        max_offset = n - min_gap
        if max_offset < min_gap:
            # n < 2 * min_gap: gap constraint can't be fully satisfied, relax it
            offsets = rng.integers(1, n, size=n)
        else:
            offsets = rng.integers(min_gap, max_offset + 1, size=n)
        right_indices = (np.arange(n) + offsets) % n

    return windows, windows[right_indices]


def make_shuffled_pairs(
    windows: NDArray, rng: np.random.Generator
) -> tuple[NDArray, NDArray]:
    """Create negative pairs by shuffling the second element.

    Returns:
        Tuple of (left, shuffled_right) arrays.
    """
    windows = np.asarray(windows)
    if windows.ndim != 2:
        raise ValueError(f"windows must be 2D, got ndim={windows.ndim}")
    if len(windows) < 2:
        return windows[:0], windows[:0].copy()

    perm = rng.permutation(len(windows))
    fixed = np.flatnonzero(perm == np.arange(len(windows)))
    if len(fixed) == 1:
        other = (fixed[0] + 1) % len(windows)
        perm[fixed[0]], perm[other] = perm[other], perm[fixed[0]]
    elif len(fixed) > 1:
        perm[fixed] = np.roll(perm[fixed], 1)
    return windows, windows[perm]
