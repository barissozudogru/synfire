"""Tests for synfire.streaming.StreamingScorer."""

from __future__ import annotations

import numpy as np
import pytest

from synfire import SynfireConfig, SynfirePipeline
from synfire.core.config import FFStackConfig, HebbianConfig, WindowConfig
from synfire.streaming import StreamingScorer


@pytest.fixture(scope="module")
def fitted_pipeline():
    """Small fitted pipeline used across streaming tests."""
    t = np.arange(500, dtype=np.float64)
    series = np.sin(2 * np.pi * t / 50)

    config = SynfireConfig(
        window=WindowConfig(window_size=10, stride=1),
        ff_stack=FFStackConfig(layer_dims=(16,), lr=0.01, threshold=2.0, epochs_per_layer=5),
        hebbian=HebbianConfig(n_prototypes=4, lr=0.05, inhibition_strength=0.01, epochs=5),
    )
    pipeline = SynfirePipeline(config)
    pipeline.fit(series)
    return pipeline


@pytest.fixture(scope="module")
def unfitted_pipeline():
    """An unfitted pipeline for error-path tests."""
    config = SynfireConfig(
        window=WindowConfig(window_size=10, stride=1),
        ff_stack=FFStackConfig(layer_dims=(16,), lr=0.01, threshold=2.0, epochs_per_layer=5),
        hebbian=HebbianConfig(n_prototypes=4, lr=0.05, inhibition_strength=0.01, epochs=5),
    )
    return SynfirePipeline(config)


class TestUnfittedPipelineRaisesError:
    """Verify that constructing a StreamingScorer from an unfitted pipeline fails."""

    def test_direct_init_raises(self, unfitted_pipeline):
        with pytest.raises(RuntimeError, match="fitted"):
            StreamingScorer(unfitted_pipeline)

    def test_from_pipeline_classmethod_raises(self, unfitted_pipeline):
        with pytest.raises(RuntimeError, match="fitted"):
            StreamingScorer.from_pipeline(unfitted_pipeline)


class TestBufferFilling:
    """Verify that score_point returns None while the buffer is filling."""

    def test_returns_none_before_buffer_full(self, fitted_pipeline):
        scorer = StreamingScorer(fitted_pipeline)
        window_size = fitted_pipeline.config.window.window_size
        # Need window_size + 1 points before a score is produced
        for i in range(window_size):
            result = scorer.score_point(float(i) * 0.1)
            assert result is None, f"Expected None at step {i}, got {result}"

    def test_returns_float_when_buffer_full(self, fitted_pipeline):
        scorer = StreamingScorer(fitted_pipeline)
        window_size = fitted_pipeline.config.window.window_size
        result = None
        for i in range(window_size + 1):
            result = scorer.score_point(np.sin(i * 0.1))
        assert result is not None
        assert isinstance(result, float)
        assert np.isfinite(result)

    def test_buffer_fullness_tracks_correctly(self, fitted_pipeline):
        scorer = StreamingScorer(fitted_pipeline)
        window_size = fitted_pipeline.config.window.window_size
        assert scorer.buffer_fullness == 0
        assert not scorer.is_ready

        for i in range(window_size + 1):
            scorer.score_point(float(i))

        assert scorer.buffer_fullness == window_size + 1
        assert scorer.is_ready


class TestScorePoint:
    """Tests for score_point output properties."""

    def test_score_is_finite(self, fitted_pipeline):
        scorer = StreamingScorer(fitted_pipeline)
        window_size = fitted_pipeline.config.window.window_size
        scores = []
        t = np.arange(window_size + 20, dtype=np.float64)
        series = np.sin(2 * np.pi * t / 50)
        for v in series:
            score = scorer.score_point(v)
            if score is not None:
                scores.append(score)
        assert len(scores) > 0
        assert all(np.isfinite(s) for s in scores)

    def test_large_integer_stream_matches_batch_normalization(self, fitted_pipeline):
        start = 2**53
        series = np.arange(start, start + 30, dtype=np.int64)
        batch_scores = fitted_pipeline.anomaly_scores(series)

        scorer = StreamingScorer(fitted_pipeline)
        stream_scores = [
            score for value in series if (score := scorer.score_point(value)) is not None
        ]

        np.testing.assert_allclose(stream_scores, batch_scores)

    def test_consecutive_scores_produced_after_buffer_full(self, fitted_pipeline):
        """After buffer is full, every new point should produce a score."""
        scorer = StreamingScorer(fitted_pipeline)
        window_size = fitted_pipeline.config.window.window_size
        # Fill buffer
        for i in range(window_size + 1):
            scorer.score_point(float(i) * 0.01)

        # Now every additional point should yield a non-None score
        for i in range(5):
            result = scorer.score_point(float(i) * 0.01)
            assert result is not None

    def test_numpy_array_input_accepted(self, fitted_pipeline):
        scorer = StreamingScorer(fitted_pipeline)
        window_size = fitted_pipeline.config.window.window_size
        result = None
        for i in range(window_size + 1):
            result = scorer.score_point(np.array(float(i) * 0.1))
        assert result is not None
        assert isinstance(result, float)


def test_streaming_respects_window_stride():
    """Streaming scores match batch scores when windows are strided."""
    config = SynfireConfig(
        window=WindowConfig(window_size=6, stride=2),
        ff_stack=FFStackConfig(layer_dims=(8,), lr=0.01, epochs_per_layer=3),
        hebbian=HebbianConfig(n_prototypes=3, epochs=3),
    )
    series = np.sin(np.arange(80, dtype=float) / 5)
    pipeline = SynfirePipeline(config).fit(series)
    batch_scores = pipeline.anomaly_scores(series)

    scorer = StreamingScorer(pipeline)
    stream_scores = [score for value in series if (score := scorer.score_point(value)) is not None]

    assert len(stream_scores) == len(batch_scores)
    np.testing.assert_allclose(stream_scores, batch_scores)


def test_failed_refit_invalidates_existing_streaming_scorer():
    config = SynfireConfig(
        window=WindowConfig(window_size=10, stride=1),
        ff_stack=FFStackConfig(layer_dims=(16,), lr=0.01, threshold=2.0, epochs_per_layer=5),
        hebbian=HebbianConfig(n_prototypes=4, lr=0.05, inhibition_strength=0.01, epochs=5),
    )
    pipeline = SynfirePipeline(config).fit(np.sin(np.arange(100, dtype=float) / 5))
    scorer = StreamingScorer(pipeline)

    with pytest.raises(ValueError, match="shorter than window_size"):
        pipeline.fit(np.arange(5, dtype=float))

    with pytest.raises(RuntimeError, match="not fitted"):
        for value in np.arange(config.window.window_size + config.window.stride):
            scorer.score_point(value)


def test_strided_streaming_reports_multivariate_readiness_and_cadence():
    """Strided multivariate scores start and repeat at the configured cadence."""
    config = SynfireConfig(
        window=WindowConfig(window_size=5, stride=3),
        ff_stack=FFStackConfig(layer_dims=(8,), lr=0.01, epochs_per_layer=3),
        hebbian=HebbianConfig(n_prototypes=3, epochs=3),
    )
    t = np.arange(38, dtype=float)
    series = np.column_stack([np.sin(t / 4), np.cos(t / 6)])
    pipeline = SynfirePipeline(config).fit(series)
    scorer = StreamingScorer(pipeline)

    score_indices = [
        index
        for index, value in enumerate(series)
        if scorer.score_point(value) is not None
    ]

    expected_indices = list(
        range(
            config.window.window_size + config.window.stride - 1,
            len(series),
            config.window.stride,
        )
    )
    assert score_indices == expected_indices
    assert "window_size + 1" not in StreamingScorer.__doc__


def test_score_point_buffers_a_snapshot_of_array_input(fitted_pipeline):
    values = [np.array([float(i)]) for i in range(11)]
    expected_scorer = StreamingScorer(fitted_pipeline)
    expected = [expected_scorer.score_point(value) for value in values]

    actual_scorer = StreamingScorer(fitted_pipeline)
    mutable_value = np.array([0.0])
    for i in range(11):
        value = mutable_value if i == 0 else np.array([float(i)])
        actual = actual_scorer.score_point(value)
        if i == 0:
            mutable_value[0] = 1000.0

    assert actual == expected[-1]


class TestReset:
    """Tests for the reset() method."""

    def test_reset_clears_buffer(self, fitted_pipeline):
        scorer = StreamingScorer(fitted_pipeline)
        window_size = fitted_pipeline.config.window.window_size
        # Fill buffer
        for i in range(window_size + 1):
            scorer.score_point(float(i))
        assert scorer.is_ready

        scorer.reset()

        assert scorer.buffer_fullness == 0
        assert not scorer.is_ready

    def test_after_reset_buffer_fills_again(self, fitted_pipeline):
        scorer = StreamingScorer(fitted_pipeline)
        window_size = fitted_pipeline.config.window.window_size

        # Fill, reset, then refill
        for i in range(window_size + 1):
            scorer.score_point(float(i))
        scorer.reset()

        result = None
        for i in range(window_size + 1):
            result = scorer.score_point(float(i) * 0.1)
        assert result is not None
        assert isinstance(result, float)

    def test_reset_returns_none_on_next_points(self, fitted_pipeline):
        scorer = StreamingScorer(fitted_pipeline)
        window_size = fitted_pipeline.config.window.window_size
        for i in range(window_size + 1):
            scorer.score_point(float(i))
        scorer.reset()

        # After reset, partial fills should return None
        for i in range(window_size):
            result = scorer.score_point(float(i))
            assert result is None


class TestFromPipelineClassMethod:
    """Tests for StreamingScorer.from_pipeline factory."""

    def test_from_pipeline_creates_valid_scorer(self, fitted_pipeline):
        scorer = StreamingScorer.from_pipeline(fitted_pipeline)
        assert isinstance(scorer, StreamingScorer)
        window_size = fitted_pipeline.config.window.window_size
        assert scorer._window_size == window_size

    def test_from_pipeline_and_direct_init_equivalent(self, fitted_pipeline):
        scorer1 = StreamingScorer(fitted_pipeline)
        scorer2 = StreamingScorer.from_pipeline(fitted_pipeline)
        assert scorer1._window_size == scorer2._window_size


class TestScorePointShapeValidation:
    """Tests for H-3 fix: shape validation in score_point."""

    def test_scalar_input_accepted(self, fitted_pipeline):
        """Plain Python floats must be accepted without error."""
        scorer = StreamingScorer(fitted_pipeline)
        # Should not raise.
        result = scorer.score_point(0.5)
        assert result is None  # buffer not full yet on first call

    def test_complex_input_is_rejected_without_coercion(self, fitted_pipeline):
        scorer = StreamingScorer(fitted_pipeline)

        with pytest.raises(ValueError, match="real numeric"):
            scorer.score_point(1.0 + 2.0j)

        assert scorer.buffer_fullness == 0

    def test_string_input_is_rejected_without_numeric_coercion(self, fitted_pipeline):
        scorer = StreamingScorer(fitted_pipeline)

        with pytest.raises(ValueError, match="real numeric"):
            scorer.score_point("1.0")

        assert scorer.buffer_fullness == 0

    def test_object_array_complex_input_is_rejected_without_coercion(self, fitted_pipeline):
        scorer = StreamingScorer(fitted_pipeline)

        with pytest.raises(ValueError, match="real numeric"):
            scorer.score_point(np.array([1.0 + 2.0j], dtype=object))

        assert scorer.buffer_fullness == 0


    def test_zero_d_numpy_array_accepted(self, fitted_pipeline):
        """0-d numpy arrays are equivalent to scalars and must be accepted."""
        scorer = StreamingScorer(fitted_pipeline)
        result = scorer.score_point(np.float64(1.23))
        assert result is None

    def test_channel_mismatch_raises(self, fitted_pipeline):
        """Feeding a 2-channel value after a scalar must raise ValueError."""
        scorer = StreamingScorer(fitted_pipeline)
        scorer.score_point(0.1)  # establishes channel count = 1
        with pytest.raises(ValueError, match="Channel count mismatch"):
            scorer.score_point(np.array([0.1, 0.2]))  # 2 channels != 1

    def test_channel_mismatch_with_fitted_pipeline_raises_immediately(self, fitted_pipeline):
        """A stream must match the channel count used to fit the pipeline."""
        scorer = StreamingScorer(fitted_pipeline)

        with pytest.raises(ValueError, match="pipeline expects 1 channel"):
            scorer.score_point(np.array([0.1, 0.2]))

        assert scorer.buffer_fullness == 0

    def test_channel_mismatch_reversed_raises(self, fitted_pipeline):
        """Feeding a scalar after a 2-channel value must raise ValueError."""
        t = np.arange(500, dtype=np.float64)
        multivariate = np.column_stack([np.sin(2 * np.pi * t / 50), np.cos(2 * np.pi * t / 50)])
        multivariate_pipeline = SynfirePipeline(fitted_pipeline.config).fit(multivariate)
        scorer = StreamingScorer(multivariate_pipeline)
        scorer.score_point(np.array([0.1, 0.2]))  # establishes channel count = 2
        with pytest.raises(ValueError, match="Channel count mismatch"):
            scorer.score_point(0.3)  # 1 channel != 2

    def test_consistent_channels_do_not_raise(self, fitted_pipeline):
        """Consistent scalar inputs throughout must never raise."""
        scorer = StreamingScorer(fitted_pipeline)
        window_size = fitted_pipeline.config.window.window_size
        # Feed window_size + 1 consistent scalar values.
        result = None
        for i in range(window_size + 1):
            result = scorer.score_point(float(i) * 0.01)
        assert result is not None
        assert isinstance(result, float)

    def test_shape_error_message_contains_counts(self, fitted_pipeline):
        """Error message must report both expected and got channel counts."""
        scorer = StreamingScorer(fitted_pipeline)
        scorer.score_point(0.5)  # 1 channel
        with pytest.raises(ValueError, match=r"expected 1 channel"):
            scorer.score_point(np.array([0.1, 0.2, 0.3]))

    def test_multi_dimensional_input_rejected(self, fitted_pipeline):
        """Feeding a 2D array must raise ValueError."""
        scorer = StreamingScorer(fitted_pipeline)
        with pytest.raises(ValueError, match="expects a scalar or 1-D array"):
            scorer.score_point(np.array([[1.0, 2.0], [3.0, 4.0]]))

    def test_empty_vector_rejected(self, fitted_pipeline):
        """A zero-channel point must be rejected before it reaches model scoring."""
        scorer = StreamingScorer(fitted_pipeline)
        with pytest.raises(ValueError, match="non-empty 1-D array"):
            scorer.score_point(np.array([]))


class TestNonFiniteInputRejected:
    """Non-finite values must raise, mirroring the batch API's validation."""

    def test_nan_scalar_raises(self, fitted_pipeline):
        """A NaN point must raise ValueError instead of poisoning the buffer."""
        scorer = StreamingScorer(fitted_pipeline)
        with pytest.raises(ValueError, match="non-finite values"):
            scorer.score_point(float("nan"))

    def test_inf_scalar_raises(self, fitted_pipeline):
        """An infinite point must raise ValueError like NaN does."""
        scorer = StreamingScorer(fitted_pipeline)
        with pytest.raises(ValueError, match="non-finite values"):
            scorer.score_point(float("inf"))

    def test_nan_inside_vector_raises(self, fitted_pipeline):
        """A NaN in one channel of a multivariate point must raise."""
        scorer = StreamingScorer(fitted_pipeline)
        with pytest.raises(ValueError, match="non-finite values"):
            scorer.score_point(np.array([0.1, float("nan")]))

    def test_rejected_value_does_not_enter_buffer(self, fitted_pipeline):
        """A rejected point must leave the buffer untouched for later points."""
        scorer = StreamingScorer(fitted_pipeline)
        scorer.score_point(0.1)
        fullness_before = scorer.buffer_fullness
        with pytest.raises(ValueError, match="non-finite values"):
            scorer.score_point(float("nan"))
        assert scorer.buffer_fullness == fullness_before

    def test_scorer_usable_after_rejected_value(self, fitted_pipeline):
        """After a rejected point, valid input must still produce scores."""
        scorer = StreamingScorer(fitted_pipeline)
        window_size = fitted_pipeline.config.window.window_size
        t = np.arange(window_size + 10, dtype=np.float64)
        series = np.sin(2 * np.pi * t / 50)
        result = None
        for i, v in enumerate(series):
            if i == 3:
                with pytest.raises(ValueError, match="non-finite values"):
                    scorer.score_point(float("nan"))
            result = scorer.score_point(v)
        assert result is not None
        assert np.isfinite(result)

    def test_finite_spike_after_valid_data_scores_normally(self, fitted_pipeline):
        """A large but finite spike must yield a finite score, not an error."""
        scorer = StreamingScorer(fitted_pipeline)
        window_size = fitted_pipeline.config.window.window_size
        t = np.arange(window_size + 1, dtype=np.float64)
        result = None
        for v in np.sin(2 * np.pi * t / 50):
            result = scorer.score_point(v)
        assert result is not None
        assert np.isfinite(result)
        spike_score = scorer.score_point(50.0)
        assert spike_score is not None
        assert np.isfinite(spike_score)


class TestStreamingMatchesBatchAnomalyScores:
    """Verify that StreamingScorer output matches pipeline.anomaly_scores."""

    def test_streaming_matches_batch_default_config(self, fitted_pipeline):
        """Streaming scores must match batch scores at every position."""
        t = np.arange(200, dtype=np.float64)
        series = np.sin(2 * np.pi * t / 50)
        batch_scores = fitted_pipeline.anomaly_scores(series)

        scorer = StreamingScorer(fitted_pipeline)
        stream_scores = []
        for v in series:
            s = scorer.score_point(v)
            if s is not None:
                stream_scores.append(s)

        stream_arr = np.array(stream_scores)
        assert len(stream_arr) == len(batch_scores)
        np.testing.assert_allclose(stream_arr, batch_scores, atol=1e-12)

    def test_streaming_matches_batch_after_reset(self, fitted_pipeline):
        """Resetting the scorer must clear transition state for the next feed."""
        t1 = np.arange(100, dtype=np.float64)
        series1 = np.sin(2 * np.pi * t1 / 50)
        scorer = StreamingScorer(fitted_pipeline)
        for v in series1:
            scorer.score_point(v)

        scorer.reset()

        t2 = np.arange(150, dtype=np.float64)
        series2 = np.cos(2 * np.pi * t2 / 40)
        batch_scores = fitted_pipeline.anomaly_scores(series2)

        stream_scores = []
        for v in series2:
            s = scorer.score_point(v)
            if s is not None:
                stream_scores.append(s)

        stream_arr = np.array(stream_scores)
        assert len(stream_arr) == len(batch_scores)
        np.testing.assert_allclose(stream_arr, batch_scores, atol=1e-12)

    def test_streaming_matches_batch_multivariate(self):
        """Multivariate series streaming must match batch anomaly scores."""
        t = np.arange(200, dtype=np.float64)
        series = np.column_stack([np.sin(2 * np.pi * t / 50), np.cos(2 * np.pi * t / 50)])

        config = SynfireConfig(
            window=WindowConfig(window_size=10, stride=1),
            ff_stack=FFStackConfig(layer_dims=(16,), lr=0.01, threshold=2.0, epochs_per_layer=5),
            hebbian=HebbianConfig(n_prototypes=4, lr=0.05, inhibition_strength=0.01, epochs=5),
        )
        pipeline = SynfirePipeline(config)
        pipeline.fit(series)

        batch_scores = pipeline.anomaly_scores(series)

        scorer = StreamingScorer(pipeline)
        stream_scores = []
        for v in series:
            s = scorer.score_point(v)
            if s is not None:
                stream_scores.append(s)

        stream_arr = np.array(stream_scores)
        assert len(stream_arr) == len(batch_scores)
        np.testing.assert_allclose(stream_arr, batch_scores, atol=1e-12)

    def test_streaming_matches_batch_without_transition(self):
        """Streaming scores must match batch when transition component is disabled."""
        from synfire.core.config import AnomalyConfig

        t = np.arange(150, dtype=np.float64)
        series = np.sin(2 * np.pi * t / 50)

        config = SynfireConfig(
            window=WindowConfig(window_size=10, stride=1),
            ff_stack=FFStackConfig(layer_dims=(16,), lr=0.01, threshold=2.0, epochs_per_layer=5),
            hebbian=HebbianConfig(n_prototypes=4, lr=0.05, inhibition_strength=0.01, epochs=5),
            anomaly=AnomalyConfig(use_transition=False),
        )
        pipeline = SynfirePipeline(config)
        pipeline.fit(series)

        batch_scores = pipeline.anomaly_scores(series)

        scorer = StreamingScorer(pipeline)
        stream_scores = []
        for v in series:
            s = scorer.score_point(v)
            if s is not None:
                stream_scores.append(s)

        stream_arr = np.array(stream_scores)
        assert len(stream_arr) == len(batch_scores)
        np.testing.assert_allclose(stream_arr, batch_scores, atol=1e-12)
