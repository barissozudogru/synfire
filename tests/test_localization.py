"""Tests for synfire.localization: anomaly segment detection and merging."""

from __future__ import annotations

from decimal import Decimal

import numpy as np
import pytest

from synfire.localization import localize_anomalies


def test_empty_scores_rejected():
    with pytest.raises(ValueError, match="scores must be non-empty for percentile mode"):
        localize_anomalies(np.array([]), percentile=95)


def test_complex_scores_rejected_without_silent_cast():
    with pytest.raises(ValueError, match="scores must contain real numeric values"):
        localize_anomalies(np.array([1.0 + 2.0j]), threshold=0.5)


def test_string_scores_rejected_without_silent_cast():
    with pytest.raises(ValueError, match="scores must contain real numeric values"):
        localize_anomalies(np.array(["1.0", "2.0"]), threshold=0.5)


def test_numeric_object_scores_are_accepted():
    segments = localize_anomalies(np.array([0.0, 1.0], dtype=object), threshold=0.5)

    assert [(segment.start_idx, segment.end_idx) for segment in segments] == [(1, 2)]


def test_object_values_that_only_coerce_to_float_are_rejected():
    scores = np.array([Decimal("1.0"), Decimal("2.0")], dtype=object)

    with pytest.raises(ValueError, match="real numeric"):
        localize_anomalies(scores, threshold=1.5)


def test_unrepresentable_numeric_object_scores_raise_value_error():
    scores = np.array([10**1000], dtype=object)

    with pytest.raises(ValueError, match="real numeric"):
        localize_anomalies(scores, threshold=0.5)


def test_unrepresentable_threshold_raises_value_error():
    with pytest.raises(ValueError, match="threshold must be finite"):
        localize_anomalies([0.0, 1.0], threshold=10**10000)


@pytest.mark.parametrize(
    "scores",
    [np.array([False, True]), np.array([False, True], dtype=object)],
)
def test_boolean_scores_rejected_as_non_numeric(scores):
    with pytest.raises(ValueError, match="scores must contain real numeric values"):
        localize_anomalies(scores, threshold=0.5)


class TestLocalizeAnomaliesFixedThreshold:
    """Tests using a fixed numeric threshold."""

    def test_single_segment_detected(self):
        scores = np.array([0.1, 0.2, 0.9, 0.95, 0.8, 0.1, 0.2], dtype=np.float64)
        segments = localize_anomalies(scores, threshold=0.7)
        assert len(segments) == 1
        seg = segments[0]
        assert seg.start_idx == 2
        assert seg.end_idx == 5

    @pytest.mark.parametrize(
        ("dtype", "base", "threshold"),
        [
            (np.int64, 2**53, 2**53 + 1),
            (np.uint64, 2**53, 2**53 + 1),
            (np.uint64, 2**64 - 2, 2**64 - 1),
            (np.uint64, 2**64 - 2, 2**64),
            (object, 2**53, 2**53 + 1),
            (np.int64, 2**53 + 3, float(2**53 + 4)),
        ],
    )
    def test_fixed_threshold_preserves_integer_order(self, dtype, base, threshold):
        scores = np.array([base, base + 1], dtype=dtype)
        expected = [i for i, value in enumerate(scores) if int(value) >= threshold]
        segments = localize_anomalies(scores, threshold=threshold)
        actual = [i for segment in segments
                  for i in range(segment.start_idx, segment.end_idx)]
        assert actual == expected

    def test_segment_peak_and_mean_scores(self):
        scores = np.array([0.0, 1.0, 2.0, 1.5, 0.0], dtype=np.float64)
        segments = localize_anomalies(scores, threshold=0.5)
        assert len(segments) == 1
        seg = segments[0]
        assert seg.peak_score == pytest.approx(2.0)
        assert seg.mean_score == pytest.approx(np.mean([1.0, 2.0, 1.5]))

    def test_finite_segment_mean_does_not_overflow_or_lose_cancellation(self):
        maximum = np.finfo(float).max
        tiny = np.finfo(float).tiny

        with np.errstate(over="raise", invalid="raise"):
            same_sign = localize_anomalies([maximum, maximum], threshold=-maximum)
            cancellation = localize_anomalies(
                [maximum, maximum, -maximum, -maximum, tiny], threshold=-maximum
            )

        assert same_sign[0].mean_score == maximum
        assert cancellation[0].mean_score == float(tiny) / 5

    def test_two_separate_segments(self):
        scores = np.array([0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0], dtype=np.float64)
        segments = localize_anomalies(scores, threshold=0.5)
        assert len(segments) == 2
        assert segments[0].start_idx == 1
        assert segments[0].end_idx == 3
        assert segments[1].start_idx == 5
        assert segments[1].end_idx == 7

    def test_all_above_threshold(self):
        scores = np.ones(10, dtype=np.float64) * 2.0
        segments = localize_anomalies(scores, threshold=1.0)
        assert len(segments) == 1
        assert segments[0].start_idx == 0
        assert segments[0].end_idx == 10

    def test_all_below_threshold(self):
        scores = np.zeros(10, dtype=np.float64)
        segments = localize_anomalies(scores, threshold=1.0)
        assert len(segments) == 0

    def test_exact_threshold_boundary_inclusive(self):
        scores = np.array([0.5, 1.0, 0.5], dtype=np.float64)
        segments = localize_anomalies(scores, threshold=1.0)
        assert len(segments) == 1
        assert segments[0].start_idx == 1
        assert segments[0].end_idx == 2

    def test_segment_length_property(self):
        scores = np.array([0.0, 1.0, 1.0, 1.0, 0.0], dtype=np.float64)
        segments = localize_anomalies(scores, threshold=0.5)
        assert len(segments) == 1
        assert len(segments[0]) == 3


class TestLocalizeAnomaliesPercentileThreshold:
    """Tests using a percentile-derived threshold."""

    def test_percentile_handles_finite_scores_with_overflowing_range(self):
        scores = np.array([-1e308, 1e308])

        segments = localize_anomalies(scores, percentile=50)

        assert [(segment.start_idx, segment.end_idx) for segment in segments] == [(1, 2)]

    def test_percentile_preserves_small_scores_next_to_large_values(self):
        small = np.finfo(float).tiny
        scores = np.array([small, 2 * small, np.finfo(float).max])

        segments = localize_anomalies(scores, percentile=50)

        assert [(segment.start_idx, segment.end_idx) for segment in segments] == [(1, 3)]

    def test_percentile_95_top_five_percent(self):
        rng = np.random.default_rng(42)
        scores = rng.uniform(0, 1, 200).astype(np.float64)
        segments = localize_anomalies(scores, percentile=95.0)
        # At least some high-scoring points should be flagged
        total_flagged = sum(len(s) for s in segments)
        assert total_flagged > 0

    def test_percentile_0_all_above(self):
        scores = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
        segments = localize_anomalies(scores, percentile=0.0)
        total_flagged = sum(len(s) for s in segments)
        assert total_flagged == len(scores)

    def test_percentile_100_single_or_none(self):
        scores = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
        segments = localize_anomalies(scores, percentile=100.0)
        total_flagged = sum(len(s) for s in segments)
        # Only values equal to the maximum qualify
        assert total_flagged >= 1

    def test_percentile_and_threshold_both_raises(self):
        scores = np.ones(10, dtype=np.float64)
        with pytest.raises(ValueError, match="exactly one"):
            localize_anomalies(scores, threshold=0.5, percentile=90.0)

    def test_neither_raises(self):
        scores = np.ones(10, dtype=np.float64)
        with pytest.raises(ValueError, match="exactly one"):
            localize_anomalies(scores)

    def test_invalid_percentile_raises(self):
        scores = np.ones(10, dtype=np.float64)
        with pytest.raises(ValueError, match="percentile must be in"):
            localize_anomalies(scores, percentile=101.0)

    def test_non_numeric_percentile_raises_value_error(self):
        scores = np.ones(10, dtype=np.float64)
        with pytest.raises(ValueError, match="percentile must be a real number"):
            localize_anomalies(scores, percentile="95")

    @pytest.mark.parametrize("threshold", [np.nan, np.inf, -np.inf])
    def test_non_finite_threshold_raises(self, threshold):
        scores = np.array([0.1, 0.9], dtype=np.float64)
        with pytest.raises(ValueError, match="threshold must be finite"):
            localize_anomalies(scores, threshold=threshold)

    @pytest.mark.parametrize("threshold", [True, "0.5"])
    def test_non_real_threshold_raises(self, threshold):
        scores = np.array([0.1, 0.9], dtype=np.float64)
        with pytest.raises(ValueError, match="threshold must be a real number"):
            localize_anomalies(scores, threshold=threshold)


class TestMinDurationFiltering:
    """Tests for min_duration parameter."""

    def test_min_duration_filters_short_segments(self):
        # Two segments: one of length 1, one of length 3
        scores = np.array([0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0], dtype=np.float64)
        segments = localize_anomalies(scores, threshold=0.5, min_duration=2)
        assert len(segments) == 1
        assert segments[0].start_idx == 4
        assert segments[0].end_idx == 7

    def test_min_duration_1_keeps_all(self):
        scores = np.array([0.0, 1.0, 0.0, 1.0, 0.0], dtype=np.float64)
        segments = localize_anomalies(scores, threshold=0.5, min_duration=1)
        assert len(segments) == 2

    def test_min_duration_exceeds_all_segments(self):
        scores = np.array([0.0, 1.0, 1.0, 0.0], dtype=np.float64)
        segments = localize_anomalies(scores, threshold=0.5, min_duration=5)
        assert len(segments) == 0

    def test_invalid_min_duration_raises(self):
        scores = np.ones(10, dtype=np.float64)
        with pytest.raises(ValueError, match="min_duration must be >= 1"):
            localize_anomalies(scores, threshold=0.5, min_duration=0)

    def test_fractional_min_duration_raises(self):
        scores = np.ones(10, dtype=np.float64)
        with pytest.raises(ValueError, match="min_duration must be an integer"):
            localize_anomalies(scores, threshold=0.5, min_duration=1.5)


class TestMergeGap:
    """Tests for merge_gap parameter."""

    def test_merge_gap_closes_small_gap(self):
        # Gap of 2 between segments; merge_gap=2 should merge them
        scores = np.array([0.0, 1.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float64)
        segments = localize_anomalies(scores, threshold=0.5, merge_gap=2)
        assert len(segments) == 1
        assert segments[0].start_idx == 1
        assert segments[0].end_idx == 5

    def test_merge_gap_0_does_not_merge(self):
        scores = np.array([0.0, 1.0, 0.0, 1.0, 0.0], dtype=np.float64)
        segments = localize_anomalies(scores, threshold=0.5, merge_gap=0)
        assert len(segments) == 2

    def test_merge_gap_does_not_exceed_threshold(self):
        # Gap of 3, merge_gap=2, should NOT merge
        scores = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float64)
        segments = localize_anomalies(scores, threshold=0.5, merge_gap=2)
        assert len(segments) == 2

    def test_min_duration_applies_before_merging_runs(self):
        # Two short runs must not satisfy min_duration merely by being merged.
        scores = np.array([0.0, 1.0, 0.0, 1.0, 0.0], dtype=np.float64)
        segments = localize_anomalies(
            scores, threshold=0.5, min_duration=2, merge_gap=1
        )
        assert segments == []

    def test_merge_gap_does_not_cross_discarded_flagged_run(self):
        scores = np.array([1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0])

        segments = localize_anomalies(
            scores, threshold=0.5, min_duration=2, merge_gap=3
        )

        assert [(segment.start_idx, segment.end_idx) for segment in segments] == [
            (0, 2),
            (5, 7),
        ]

    def test_merged_segment_peak_from_underlying_scores(self):
        scores = np.array([0.0, 1.0, 0.0, 2.0, 0.0], dtype=np.float64)
        segments = localize_anomalies(scores, threshold=0.5, merge_gap=1)
        assert len(segments) == 1
        # Peak should come from the merged underlying data
        assert segments[0].peak_score == pytest.approx(2.0)

    def test_invalid_merge_gap_raises(self):
        scores = np.ones(10, dtype=np.float64)
        with pytest.raises(ValueError, match="merge_gap must be >= 0"):
            localize_anomalies(scores, threshold=0.5, merge_gap=-1)

    def test_fractional_merge_gap_raises(self):
        scores = np.ones(10, dtype=np.float64)
        with pytest.raises(ValueError, match="merge_gap must be an integer"):
            localize_anomalies(scores, threshold=0.5, merge_gap=1.5)


class TestEdgeCases:
    """Edge cases: empty input, single element, 2D input."""

    def test_empty_scores_returns_empty(self):
        scores = np.array([], dtype=np.float64)
        segments = localize_anomalies(scores, threshold=0.5)
        assert segments == []

    def test_single_element_above_threshold(self):
        scores = np.array([1.0], dtype=np.float64)
        segments = localize_anomalies(scores, threshold=0.5)
        assert len(segments) == 1
        assert segments[0].start_idx == 0
        assert segments[0].end_idx == 1

    def test_single_element_below_threshold(self):
        scores = np.array([0.1], dtype=np.float64)
        segments = localize_anomalies(scores, threshold=0.5)
        assert len(segments) == 0

    def test_2d_scores_raises(self):
        scores = np.ones((5, 2), dtype=np.float64)
        with pytest.raises(ValueError, match="1D"):
            localize_anomalies(scores, threshold=0.5)

    @pytest.mark.parametrize("invalid_score", [np.nan, np.inf, -np.inf])
    def test_non_finite_scores_raise(self, invalid_score):
        scores = np.array([0.1, invalid_score, 0.9], dtype=np.float64)

        with pytest.raises(ValueError, match="finite"):
            localize_anomalies(scores, threshold=0.5)

    def test_list_input_accepted(self):
        scores = [0.0, 1.0, 1.0, 0.0]
        segments = localize_anomalies(scores, threshold=0.5)
        assert len(segments) == 1

    def test_result_sorted_by_start_idx(self):
        scores = np.array([1.0, 0.0, 1.0, 0.0, 1.0], dtype=np.float64)
        segments = localize_anomalies(scores, threshold=0.5)
        starts = [s.start_idx for s in segments]
        assert starts == sorted(starts)
