"""Per-window normalization for time series windows."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from synfire.core.config import NormConfig


def normalize_windows(windows: NDArray, config: NormConfig | None = None) -> NDArray:
    """Normalize each window independently.

    Args:
        windows: Array of shape (N, D).
        config: Normalization config. Uses defaults if None.

    Returns:
        Normalized array of same shape.
    """
    if config is None:
        config = NormConfig()

    windows = np.asarray(windows)
    if windows.ndim != 2:
        raise ValueError(f"windows must be 2D, got ndim={windows.ndim}")
    if not np.issubdtype(windows.dtype, np.number) or np.issubdtype(
        windows.dtype, np.complexfloating
    ):
        raise ValueError(f"windows must contain real numeric values, got dtype={windows.dtype}")
    if not np.isfinite(windows).all():
        raise ValueError("windows contains non-finite values (NaN or Inf)")
    if windows.shape[1] == 0:
        return windows.copy()

    # Promote low-precision inputs while calculating statistics so squaring
    # large float32/float16 values cannot overflow before normalization.
    calculation_dtype = np.result_type(windows.dtype, np.float64)
    if np.issubdtype(windows.dtype, np.integer):
        # Center integers before converting to float so nearby large values
        # remain distinct. Object arithmetic also avoids overflow across the
        # full signed integer range.
        integer_windows = windows.astype(object)
        row_min = np.min(integer_windows, axis=1, keepdims=True)
        calculation_windows = (integer_windows - row_min).astype(np.float64)
    else:
        calculation_windows = windows.astype(calculation_dtype, copy=False)
    # Scale each row before computing statistics. This keeps reductions and
    # ranges finite even when the original values are near float64's limit.
    scale = np.max(np.abs(calculation_windows), axis=1, keepdims=True)
    scale = np.where(scale == 0, 1, scale)
    calculation_windows = calculation_windows / scale
    with np.errstate(over="ignore"):
        scaled_eps = config.eps / scale

    if config.method == "zscore":
        mean = np.mean(calculation_windows, axis=1, keepdims=True)
        std = np.std(calculation_windows, axis=1, keepdims=True)
        numerator = calculation_windows - mean
        base_denominator = std
        denominator = base_denominator + scaled_eps
    elif config.method == "minmax":
        wmin = np.min(calculation_windows, axis=1, keepdims=True)
        wmax = np.max(calculation_windows, axis=1, keepdims=True)
        numerator = calculation_windows - wmin
        base_denominator = wmax - wmin
        denominator = base_denominator + scaled_eps
    else:
        raise ValueError(f"Unknown normalization method: {config.method}")

    # A constant window has no scale. Treat it as all zeros, including when
    # eps=0 is explicitly requested, rather than returning NaN from 0 / 0.
    denominator = np.where(denominator == 0, 1, denominator)
    normalized = numerator / denominator
    # When epsilon divided by a subnormal row scale overflows, compute those
    # rows in the original scale so representable small results are retained.
    overflowed_eps = np.isinf(scaled_eps)
    if np.any(overflowed_eps):
        affected = overflowed_eps[:, 0]
        row_scale = scale[affected]
        scaled_numerator = numerator[affected] * row_scale
        original_denominator = base_denominator[affected] * row_scale + config.eps
        normalized[affected] = scaled_numerator / original_denominator
    if np.issubdtype(windows.dtype, np.floating):
        return normalized.astype(windows.dtype, copy=False)
    return normalized
