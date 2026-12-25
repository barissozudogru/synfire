"""Anomaly localization: segment detection and merging from raw anomaly scores."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from numbers import Integral, Real
from statistics import mean

import numpy as np
from numpy.typing import NDArray


@dataclass
class AnomalySegment:
    """A contiguous anomalous region in the score sequence.

    Attributes:
        start_idx: Inclusive start index in the score array.
        end_idx: Exclusive end index in the score array.
        peak_score: Maximum score within the segment.
        mean_score: Mean score within the segment.
    """

    start_idx: int
    end_idx: int
    peak_score: float
    mean_score: float

    def __len__(self) -> int:
        return self.end_idx - self.start_idx


def localize_anomalies(
    scores: NDArray,
    threshold: float | None = None,
    percentile: float | None = None,
    min_duration: int = 1,
    merge_gap: int = 0,
) -> list[AnomalySegment]:
    """Detect contiguous anomalous runs in a score array.

    Exactly one of ``threshold`` or ``percentile`` must be provided.

    Args:
        scores: 1D array of anomaly scores (higher = more anomalous).
        threshold: Fixed score threshold; samples with score >= threshold are
            considered anomalous.
        percentile: Compute the threshold as ``np.percentile(scores, percentile)``.
            For example, ``percentile=95`` flags the top 5% of scores.
        min_duration: Minimum number of consecutive flagged samples required to
            keep a segment. Shorter segments are discarded.
        merge_gap: Maximum gap (number of below-threshold samples) between two
            adjacent segments to merge them into one.

    Returns:
        Sorted list of ``AnomalySegment`` objects.

    Raises:
        ValueError: If neither or both of ``threshold`` / ``percentile`` are given,
            or if inputs are invalid.
    """
    if threshold is None and percentile is None:
        raise ValueError("Provide exactly one of 'threshold' or 'percentile'.")
    if threshold is not None and percentile is not None:
        raise ValueError("Provide exactly one of 'threshold' or 'percentile', not both.")

    raw_scores = np.asarray(scores)
    if raw_scores.dtype == object:
        if any(
            isinstance(value, bool | np.bool_)
            or not isinstance(value, Real)
            for value in raw_scores.flat
        ):
            raise ValueError("scores must contain real numeric values")
    elif not np.issubdtype(raw_scores.dtype, np.number) or np.issubdtype(
        raw_scores.dtype, np.complexfloating
    ):
        raise ValueError("scores must contain real numeric values")
    try:
        scores = np.asarray(raw_scores, dtype=np.float64)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("scores must contain real numeric values") from exc
    if scores.ndim != 1:
        raise ValueError(f"scores must be 1D, got ndim={scores.ndim}")
    if not np.isfinite(scores).all():
        raise ValueError("scores must contain only finite values")
    fixed_threshold: Real | None = None
    if percentile is not None:
        if isinstance(percentile, bool) or not isinstance(percentile, Real):
            raise ValueError(f"percentile must be a real number, got {percentile!r}")
        if not (0.0 <= percentile <= 100.0):
            raise ValueError(f"percentile must be in [0, 100], got {percentile}")
        if scores.size == 0:
            raise ValueError("scores must be non-empty for percentile mode")
        # Preserve the original precision on ordinary inputs. For an interval
        # crossing zero, subtracting the endpoints can exceed the float range.
        with np.errstate(over="ignore", invalid="ignore"):
            threshold = float(np.percentile(scores, percentile))
        if not np.isfinite(threshold):
            rank = (float(percentile) / 100.0) * (scores.size - 1)
            lower = int(rank)
            upper = min(lower + 1, scores.size - 1)
            ordered = np.partition(scores, (lower, upper))
            weight = rank - lower
            threshold = float(ordered[lower]) * (1.0 - weight) + float(ordered[upper]) * weight
    else:
        if isinstance(threshold, bool) or not isinstance(threshold, Real):
            raise ValueError(f"threshold must be a real number, got {threshold!r}")
        fixed_threshold = threshold
        try:
            threshold = float(threshold)
        except OverflowError as exc:
            raise ValueError("threshold must be finite") from exc

    if not np.isfinite(threshold):
        raise ValueError(f"threshold must be finite, got {threshold}")

    if isinstance(min_duration, bool) or not isinstance(min_duration, Integral):
        raise ValueError(f"min_duration must be an integer, got {min_duration!r}")
    if min_duration < 1:
        raise ValueError(f"min_duration must be >= 1, got {min_duration}")
    if isinstance(merge_gap, bool) or not isinstance(merge_gap, Integral):
        raise ValueError(f"merge_gap must be an integer, got {merge_gap!r}")
    if merge_gap < 0:
        raise ValueError(f"merge_gap must be >= 0, got {merge_gap}")

    # Integer scores can differ even when their float64 representations agree.
    # A fixed real threshold selects exactly the integers at or above its ceiling.
    integral_array = np.issubdtype(raw_scores.dtype, np.integer)
    integral_objects = raw_scores.dtype == object and all(
        isinstance(value, Integral) for value in raw_scores.flat
    )
    if fixed_threshold is not None and (integral_array or integral_objects):
        if isinstance(fixed_threshold, Integral):
            boundary = int(fixed_threshold)
        elif isinstance(fixed_threshold, np.floating):
            boundary = int(np.ceil(fixed_threshold))
        else:
            boundary = ceil(fixed_threshold)
        if integral_array:
            limits = np.iinfo(raw_scores.dtype)
            if boundary <= int(limits.min):
                flagged = np.ones(scores.shape, dtype=bool)
            elif boundary > int(limits.max):
                flagged = np.zeros(scores.shape, dtype=bool)
            else:
                flagged = raw_scores >= raw_scores.dtype.type(boundary)
        else:
            flagged = np.fromiter(
                (int(value) >= boundary for value in raw_scores),
                dtype=bool, count=raw_scores.size,
            )
    else:
        flagged = scores >= threshold
    segments = _find_runs(flagged)

    # Apply the duration requirement to actual contiguous flagged runs before
    # merging across below-threshold gaps. Otherwise multiple short runs could
    # combine into a segment that never met the minimum duration itself.
    segments = [s for s in segments if len(s) >= min_duration]

    # Merge close segments
    if merge_gap > 0 and len(segments) > 1:
        segments = _merge_segments(segments, merge_gap, flagged)

    # Attach score statistics
    result = []
    for seg in segments:
        chunk = scores[seg.start_idx : seg.end_idx]
        # Fall back to exact summation only when the finite inputs overflow the reduction.
        with np.errstate(over="ignore", invalid="ignore"):
            mean_score = float(chunk.mean())
        if not np.isfinite(mean_score):
            mean_score = mean(float(value) for value in chunk)
        result.append(
            AnomalySegment(
                start_idx=seg.start_idx,
                end_idx=seg.end_idx,
                peak_score=float(chunk.max()),
                mean_score=mean_score,
            )
        )

    return result


def _find_runs(flagged: NDArray) -> list[AnomalySegment]:
    """Find contiguous True-runs in a boolean array."""
    segments: list[AnomalySegment] = []
    n = len(flagged)
    i = 0
    while i < n:
        if flagged[i]:
            j = i + 1
            while j < n and flagged[j]:
                j += 1
            segments.append(AnomalySegment(start_idx=i, end_idx=j, peak_score=0.0, mean_score=0.0))
            i = j
        else:
            i += 1
    return segments


def _merge_segments(
    segments: list[AnomalySegment], merge_gap: int, flagged: NDArray
) -> list[AnomalySegment]:
    """Merge segments whose gap is <= merge_gap."""
    merged = [segments[0]]
    for current in segments[1:]:
        prev = merged[-1]
        gap = current.start_idx - prev.end_idx
        if gap <= merge_gap and not flagged[prev.end_idx : current.start_idx].any():
            merged[-1] = AnomalySegment(
                start_idx=prev.start_idx,
                end_idx=current.end_idx,
                peak_score=0.0,
                mean_score=0.0,
            )
        else:
            merged.append(current)
    return merged
