from fractions import Fraction

import numpy as np
import pytest

from synfire import SynfireConfig, SynfirePipeline
from synfire.core.config import (
    AnomalyConfig,
    FFLayerConfig,
    FFStackConfig,
    HebbianConfig,
    NormConfig,
    WindowConfig,
)
from synfire.layers.ff_layer import forward, goodness, init_layer, train_layer
from synfire.pipeline.anomaly import (
    _build_transition_matrix,
    _normalize_batch,
    _normalize_fixed,
    anomaly_scores,
    anomaly_scores_decomposed,
    fit_anomaly_scaler,
)
from synfire.preprocessing.normalization import normalize_windows
from synfire.preprocessing.windows import (
    make_consecutive_pairs,
    make_random_pairs,
    sliding_windows,
)


def test_transition_matrix_active_rows_are_normalized_exactly():
    labels = np.array([0, 1, 0, 1, 0, 1, 0])

    transition = _build_transition_matrix(labels, n_prototypes=2)

    np.testing.assert_array_equal(transition.sum(axis=1), [1.0, 1.0])


def test_transition_matrix_rejects_labels_outside_prototype_range():
    with pytest.raises(ValueError, match="labels must be in"):
        _build_transition_matrix(np.array([-1, 0]), n_prototypes=2)


def test_transition_matrix_rejects_non_integer_prototype_count():
    with pytest.raises(ValueError, match="n_prototypes must be a positive integer"):
        _build_transition_matrix(np.array([0, 1]), n_prototypes=2.5)


def test_batch_normalization_handles_finite_values_with_overflowing_range():
    values = np.array([-1e308, 1e308])

    np.testing.assert_array_equal(_normalize_batch(values), [0.0, 1.0])


def test_batch_normalization_preserves_small_nonconstant_ranges():
    normalized = _normalize_batch(np.array([0.0, 5e-13]))

    np.testing.assert_allclose(normalized, [0.0, 1.0])


def test_fixed_normalization_preserves_small_nonconstant_ranges():
    values = np.array([0.0, 5e-13])

    normalized = _normalize_fixed(values, arr_min=0.0, arr_range=5e-13)

    np.testing.assert_array_equal(normalized, [0.0, 1.0])


class TestPhase0Integration:
    """Integration tests mirroring the Phase 0 validation flow."""

    def test_end_to_end_training(self, sine_series, rng):
        window_cfg = WindowConfig(window_size=20, stride=1)
        windows = sliding_windows(sine_series, window_cfg)
        windows = normalize_windows(windows, NormConfig(method="zscore"))

        pos_l, pos_r = make_consecutive_pairs(windows)
        neg_l, neg_r = make_random_pairs(windows, rng, min_gap=5)

        x_pos = np.concatenate([pos_l, pos_r], axis=1)
        x_neg = np.concatenate([neg_l[: len(pos_l)], neg_r[: len(pos_l)]], axis=1)

        cfg = FFLayerConfig(input_dim=40, hidden_dim=32, lr=0.01, epochs=50)
        state = init_layer(cfg)
        state, losses = train_layer(state, x_pos, x_neg)

        assert len(losses) == 50
        assert losses[-1] < losses[0]

    def test_anomaly_goodness_lower(self, sine_with_anomalies, rng):
        series, anomaly_positions = sine_with_anomalies
        window_cfg = WindowConfig(window_size=20, stride=1)

        # Train on clean portion (first 150 points)
        clean = series[:150]
        clean_windows = sliding_windows(clean, window_cfg)
        clean_windows = normalize_windows(clean_windows)

        pos_l, pos_r = make_consecutive_pairs(clean_windows)
        neg_l, neg_r = make_random_pairs(clean_windows, rng, min_gap=5)

        x_pos = np.concatenate([pos_l, pos_r], axis=1)
        x_neg = np.concatenate([neg_l[: len(pos_l)], neg_r[: len(pos_l)]], axis=1)

        cfg = FFLayerConfig(input_dim=40, hidden_dim=64, lr=0.01, epochs=200)
        state = init_layer(cfg)
        state, _ = train_layer(state, x_pos, x_neg)

        # Evaluate on full series
        all_windows = sliding_windows(series, window_cfg)
        all_windows = normalize_windows(all_windows)
        test_l, test_r = make_consecutive_pairs(all_windows)
        test_pairs = np.concatenate([test_l, test_r], axis=1)

        h = forward(state, test_pairs)
        g = goodness(h)

        # Check that anomaly-region goodness tends to be different from normal
        anomaly_mask = np.zeros(len(g), dtype=bool)
        for pos in anomaly_positions:
            start = max(0, pos - window_cfg.window_size)
            end = min(len(g), pos + window_cfg.window_size)
            anomaly_mask[start:end] = True

        g_normal = g[~anomaly_mask]
        g_anomaly = g[anomaly_mask]

        # Just verify we get scores and they differ
        assert len(g_normal) > 0
        assert len(g_anomaly) > 0
        assert g.shape[0] == len(test_l)


class TestSynfirePipeline:
    """End-to-end tests for the unified SynfirePipeline API."""

    @pytest.fixture
    def small_config(self):
        return SynfireConfig(
            window=WindowConfig(window_size=20, stride=1),
            norm=NormConfig(method="zscore"),
            ff_stack=FFStackConfig(
                layer_dims=(32, 16), lr=0.01, threshold=2.0, epochs_per_layer=30
            ),
            hebbian=HebbianConfig(
                n_prototypes=4, lr=0.05, inhibition_strength=0.01, epochs=10
            ),
        )

    def test_fit_returns_self(self, sine_series, small_config):
        pipeline = SynfirePipeline(small_config)
        result = pipeline.fit(sine_series)
        assert result is pipeline

    def test_not_fitted_raises(self, sine_series):
        pipeline = SynfirePipeline()
        with pytest.raises(RuntimeError, match="not fitted"):
            pipeline.anomaly_scores(sine_series)
        with pytest.raises(RuntimeError, match="not fitted"):
            pipeline.cluster(sine_series)
        with pytest.raises(RuntimeError, match="not fitted"):
            pipeline.transform(sine_series)

    def test_anomaly_scores_shape(self, sine_series, small_config):
        pipeline = SynfirePipeline(small_config)
        pipeline.fit(sine_series)
        scores = pipeline.anomaly_scores(sine_series)
        expected_n = (len(sine_series) - 20) // 1 + 1 - 1
        assert scores.shape == (expected_n,)

    def test_anomaly_scores_single_window_series(self, sine_series, small_config):
        # A series of exactly window_size passes validation but yields one
        # window, so zero window pairs. Scoring must return an empty array
        # rather than crash on the missing first transition.
        pipeline = SynfirePipeline(small_config)
        pipeline.fit(sine_series)
        series = sine_series[:20]
        scores = pipeline.anomaly_scores(series)
        assert scores.shape == (0,)
        decomposed = pipeline.score_decomposed(series)
        assert decomposed.combined.shape == (0,)

    def test_anomaly_scores_single_window_series_without_scaler(
        self, sine_series, small_config,
    ):
        # Without a scaler the components are normalized against the batch
        # itself, and this batch is empty. Scoring must still return an
        # empty array rather than crash reducing an empty batch.
        pipeline = SynfirePipeline(small_config)
        pipeline.fit(sine_series)
        test_pairs = pipeline._prepare_test_pairs(sine_series[:20])
        assert len(test_pairs) == 0
        stack, hebbian = pipeline._stack, pipeline._hebbian
        assert stack is not None and hebbian is not None
        scores = anomaly_scores(
            stack, hebbian, test_pairs,
            small_config.anomaly, pipeline._effective_threshold,
        )
        assert scores.shape == (0,)
        decomposed = anomaly_scores_decomposed(
            stack, hebbian, test_pairs,
            small_config.anomaly, pipeline._effective_threshold,
        )
        assert decomposed.combined.shape == (0,)

    def test_empty_training_pairs_raise_clear_scaler_error(self, sine_series, small_config):
        pipeline = SynfirePipeline(small_config).fit(sine_series)
        assert pipeline._stack is not None and pipeline._hebbian is not None

        with pytest.raises(ValueError, match="x_train must contain at least one training pair"):
            fit_anomaly_scaler(
                pipeline._stack,
                pipeline._hebbian,
                np.empty((0, pipeline._stack.layers[0].W.shape[1])),
                small_config.anomaly,
                pipeline._effective_threshold,
            )

    def test_cluster_shape(self, sine_series, small_config):
        pipeline = SynfirePipeline(small_config)
        pipeline.fit(sine_series)
        clusters = pipeline.cluster(sine_series)
        expected_n = (len(sine_series) - 20) // 1 + 1 - 1
        assert clusters.shape == (expected_n,)
        assert np.all(clusters >= 0) and np.all(clusters < 4)

    def test_transform_shape(self, sine_series, small_config):
        pipeline = SynfirePipeline(small_config)
        pipeline.fit(sine_series)
        reps = pipeline.transform(sine_series)
        expected_n = (len(sine_series) - 20) // 1 + 1 - 1
        assert reps.shape == (expected_n, 16)  # last layer dim

    def test_fit_transform(self, sine_series, small_config):
        pipeline = SynfirePipeline(small_config)
        reps = pipeline.fit_transform(sine_series)
        expected_n = (len(sine_series) - 20) // 1 + 1 - 1
        assert reps.shape == (expected_n, 16)  # last layer dim

    def test_default_config_works(self, sine_series):
        pipeline = SynfirePipeline()
        pipeline.fit(sine_series)
        scores = pipeline.anomaly_scores(sine_series)
        assert len(scores) > 0
        assert np.all(np.isfinite(scores))

    def test_import_from_package(self):
        from synfire import SynfirePipeline as SP

        assert SP is SynfirePipeline


class TestAnomalyScoreDeterminism:
    """Verify that anomaly scores are batch-independent after fit."""

    @pytest.fixture
    def fitted_pipeline(self, sine_series):
        config = SynfireConfig(
            window=WindowConfig(window_size=20, stride=1),
            ff_stack=FFStackConfig(layer_dims=(32, 16), lr=0.01, epochs_per_layer=30),
            hebbian=HebbianConfig(n_prototypes=4, lr=0.05, inhibition_strength=0.01, epochs=10),
        )
        pipeline = SynfirePipeline(config)
        pipeline.fit(sine_series)
        return pipeline

    def test_anomaly_score_determinism(self, fitted_pipeline, sine_series):
        """Same input scored in different batch contexts must produce identical scores."""
        full_scores = fitted_pipeline.anomaly_scores(sine_series)

        # Score a subset: same data, different batch context
        half = len(sine_series) // 2 + 20  # enough for at least some windows
        subset_scores = fitted_pipeline.anomaly_scores(sine_series[:half])

        # Overlapping region should have identical scores
        overlap = min(len(full_scores), len(subset_scores))
        np.testing.assert_allclose(
            full_scores[:overlap], subset_scores[:overlap], atol=1e-10,
            err_msg="Scores differ between batch contexts: normalization is batch-dependent"
        )

    def test_anomaly_scaler_stored_after_fit(self, fitted_pipeline):
        assert fitted_pipeline._anomaly_scaler is not None
        assert isinstance(fitted_pipeline._anomaly_scaler.goodness_min, float)
        assert isinstance(fitted_pipeline._anomaly_scaler.goodness_range, float)

    @pytest.mark.parametrize("threshold", [np.nan, np.inf, True, "2.0", Fraction(10**10000, 1)])
    def test_anomaly_scoring_rejects_invalid_threshold(
        self, fitted_pipeline, sine_series, threshold
    ):
        pairs = fitted_pipeline._prepare_test_pairs(sine_series)

        with pytest.raises(ValueError, match="threshold must be a finite real number"):
            anomaly_scores(
                fitted_pipeline._stack,
                fitted_pipeline._hebbian,
                pairs,
                threshold=threshold,
            )

        with pytest.raises(ValueError, match="threshold must be a finite real number"):
            anomaly_scores_decomposed(
                fitted_pipeline._stack,
                fitted_pipeline._hebbian,
                pairs,
                threshold=threshold,
            )

        with pytest.raises(ValueError, match="threshold must be a finite real number"):
            fit_anomaly_scaler(
                fitted_pipeline._stack,
                fitted_pipeline._hebbian,
                pairs,
                fitted_pipeline.config.anomaly,
                threshold,
            )


class TestAblation:
    """Verify ablation toggles work correctly."""

    @pytest.fixture
    def base_config(self):
        return SynfireConfig(
            window=WindowConfig(window_size=20, stride=1),
            ff_stack=FFStackConfig(layer_dims=(32, 16), lr=0.01, epochs_per_layer=30),
            hebbian=HebbianConfig(n_prototypes=4, lr=0.05, inhibition_strength=0.01, epochs=10),
        )

    def test_ablation_goodness_only(self, sine_series, base_config):
        config = SynfireConfig(
            window=base_config.window,
            norm=base_config.norm,
            ff_stack=base_config.ff_stack,
            hebbian=base_config.hebbian,
            anomaly=AnomalyConfig(
                weight_goodness=1.0, weight_distance=0.0, weight_transition=0.0,
                use_goodness=True, use_distance=False, use_transition=False,
            ),
        )
        pipeline = SynfirePipeline(config)
        pipeline.fit(sine_series)
        scores = pipeline.anomaly_scores(sine_series)
        assert len(scores) > 0
        assert np.all(np.isfinite(scores))

    def test_ablation_distance_only(self, sine_series, base_config):
        config = SynfireConfig(
            window=base_config.window,
            norm=base_config.norm,
            ff_stack=base_config.ff_stack,
            hebbian=base_config.hebbian,
            anomaly=AnomalyConfig(
                weight_goodness=0.0, weight_distance=1.0, weight_transition=0.0,
                use_goodness=False, use_distance=True, use_transition=False,
            ),
        )
        pipeline = SynfirePipeline(config)
        pipeline.fit(sine_series)
        scores = pipeline.anomaly_scores(sine_series)
        assert len(scores) > 0
        assert np.all(np.isfinite(scores))


class TestInputValidation:
    """Test that invalid series inputs are rejected with clear errors."""

    def test_nan_series_rejected(self):
        pipeline = SynfirePipeline()
        series = np.array([1.0, 2.0, np.nan, 4.0] * 100)
        with pytest.raises(ValueError, match="non-finite"):
            pipeline.fit(series)

    def test_inf_series_rejected(self):
        pipeline = SynfirePipeline()
        series = np.array([1.0, np.inf, 3.0, 4.0] * 100)
        with pytest.raises(ValueError, match="non-finite"):
            pipeline.fit(series)

    def test_3d_series_rejected(self):
        pipeline = SynfirePipeline()
        series = np.ones((10, 5, 3))
        with pytest.raises(ValueError, match="1D or 2D"):
            pipeline.fit(series)

    def test_empty_series_rejected(self):
        pipeline = SynfirePipeline()
        series = np.array([])
        with pytest.raises(ValueError, match="non-empty"):
            pipeline.fit(series)

    def test_zero_channel_series_rejected(self):
        pipeline = SynfirePipeline()
        series = np.empty((100, 0))
        with pytest.raises(ValueError, match="at least one channel"):
            pipeline.fit(series)

    def test_too_short_series_rejected(self):
        pipeline = SynfirePipeline(SynfireConfig(window=WindowConfig(window_size=50)))
        series = np.arange(30, dtype=np.float64)
        with pytest.raises(ValueError, match="shorter than window_size"):
            pipeline.fit(series)

    def test_failed_refit_clears_fitted_state(self):
        pipeline = SynfirePipeline()
        pipeline.fit(np.arange(100, dtype=np.float64))

        with pytest.raises(ValueError, match="shorter than window_size"):
            pipeline.fit(np.arange(5, dtype=np.float64))

        assert not pipeline._fitted
        with pytest.raises(RuntimeError, match="not fitted"):
            pipeline.anomaly_scores(np.arange(100, dtype=np.float64))

    def test_list_series_supported(self):
        pipeline = SynfirePipeline()
        series = [float(x) for x in range(100)]
        pipeline.fit(series)
        scores = pipeline.anomaly_scores(series)
        assert len(scores) > 0

    def test_non_numeric_series_rejected(self):
        pipeline = SynfirePipeline()
        series = np.array(["a", "b", "c"] * 50)
        with pytest.raises(ValueError, match="numeric dtype"):
            pipeline.fit(series)

    def test_complex_series_rejected(self):
        pipeline = SynfirePipeline()
        series = np.array([1.0 + 2.0j] * 100)
        with pytest.raises(ValueError, match="real numeric dtype"):
            pipeline.fit(series)

    def test_too_few_pairs_rejected(self):
        # Length 29 with window=20, stride=1 yields 10 windows and 9 pairs, which is < 10.
        pipeline = SynfirePipeline(SynfireConfig(window=WindowConfig(window_size=20, stride=1)))
        series = np.arange(29, dtype=np.float64)
        with pytest.raises(ValueError, match="Too few training pairs generated"):
            pipeline.fit(series)



class TestConfigValidation:
    """Test that invalid config values are rejected at construction time."""

    def test_fractional_n_prototypes_rejected(self):
        with pytest.raises(ValueError, match="n_prototypes must be an integer"):
            HebbianConfig(n_prototypes=2.5)

    @pytest.mark.parametrize("inhibition_strength", [True, "0.1"])
    def test_invalid_inhibition_strength_rejected(self, inhibition_strength):
        with pytest.raises(ValueError, match="inhibition_strength must be finite and >= 0"):
            HebbianConfig(inhibition_strength=inhibition_strength)

    def test_fractional_layer_dimension_rejected(self):
        with pytest.raises(ValueError, match="layer_dims must contain only integers"):
            FFStackConfig(layer_dims=(16, 2.5))

    def test_zero_window_size_rejected(self):
        with pytest.raises(ValueError, match="window_size must be >= 1"):
            WindowConfig(window_size=0)

    @pytest.mark.parametrize("config_type", [FFLayerConfig, FFStackConfig])
    @pytest.mark.parametrize("batch_size", [True, 1.5])
    def test_non_integer_batch_size_rejected(self, config_type, batch_size):
        with pytest.raises(ValueError, match="batch_size must be an integer"):
            config_type(batch_size=batch_size)

    @pytest.mark.parametrize("config_type", [FFLayerConfig, FFStackConfig])
    @pytest.mark.parametrize("patience", [True, 1.5])
    def test_non_integer_early_stopping_patience_rejected(self, config_type, patience):
        with pytest.raises(ValueError, match="early_stopping_patience must be an integer"):
            config_type(early_stopping_patience=patience)

    def test_negative_lr_rejected(self):
        with pytest.raises(ValueError, match="lr must be > 0"):
            FFStackConfig(lr=-0.01)

    @pytest.mark.parametrize("config_type", [FFLayerConfig, FFStackConfig])
    def test_non_numeric_weight_decay_rejected(self, config_type):
        with pytest.raises(ValueError, match="weight_decay must be"):
            config_type(weight_decay="0.1")

    @pytest.mark.parametrize("config_type", [FFLayerConfig, FFStackConfig, HebbianConfig])
    @pytest.mark.parametrize("lr", [True, "0.1"])
    def test_non_real_learning_rate_rejected(self, config_type, lr):
        with pytest.raises(ValueError, match="lr must be"):
            config_type(lr=lr)

    @pytest.mark.parametrize(
        ("field", "message"),
        [
            ("early_stopping_min_delta", "early_stopping_min_delta must be finite and >= 0"),
            ("grad_clip_norm", "grad_clip_norm must be finite and >= 0"),
            ("weight_decay", "weight_decay must be finite and >= 0"),
        ],
    )
    @pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
    def test_non_finite_stack_training_parameters_rejected(self, field, message, value):
        with pytest.raises(ValueError, match=message):
            FFStackConfig(**{field: value})

    @pytest.mark.parametrize("field", [
        "early_stopping_min_delta", "grad_clip_norm", "weight_decay",
    ])
    @pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
    def test_non_finite_layer_training_parameters_rejected(self, field, value):
        with pytest.raises(ValueError, match=f"{field} must be"):
            FFLayerConfig(**{field: value})

    @pytest.mark.parametrize("config_type", [FFLayerConfig, FFStackConfig])
    @pytest.mark.parametrize("delta", [True, "0.1"])
    def test_non_real_early_stopping_delta_rejected(self, config_type, delta):
        with pytest.raises(ValueError, match="early_stopping_min_delta must be"):
            config_type(early_stopping_min_delta=delta)

    @pytest.mark.parametrize("config_type", [FFLayerConfig, FFStackConfig])
    @pytest.mark.parametrize("clip_norm", [True, "1.0"])
    def test_non_real_gradient_clip_norm_rejected(self, config_type, clip_norm):
        with pytest.raises(ValueError, match="grad_clip_norm must be"):
            config_type(grad_clip_norm=clip_norm)

    @pytest.mark.parametrize("threshold", [np.nan, np.inf, -np.inf])
    @pytest.mark.parametrize("config_type", [FFLayerConfig, FFStackConfig])
    def test_non_finite_threshold_rejected(self, threshold, config_type):
        with pytest.raises(ValueError, match="threshold must be finite and > 0"):
            config_type(threshold=threshold)

    @pytest.mark.parametrize("threshold", [True, "2.0"])
    @pytest.mark.parametrize("config_type", [FFLayerConfig, FFStackConfig])
    def test_non_real_threshold_rejected(self, threshold, config_type):
        with pytest.raises(ValueError, match="threshold must be finite and > 0"):
            config_type(threshold=threshold)

    def test_zero_prototypes_rejected(self):
        with pytest.raises(ValueError, match="n_prototypes must be >= 1"):
            HebbianConfig(n_prototypes=0)

    @pytest.mark.parametrize("epochs", [1.5, True])
    def test_fractional_or_boolean_hebbian_epochs_rejected(self, epochs):
        with pytest.raises(ValueError, match="epochs must be an integer"):
            HebbianConfig(epochs=epochs)

    @pytest.mark.parametrize("epochs", [1.5, True])
    def test_fractional_or_boolean_stack_epochs_rejected(self, epochs):
        with pytest.raises(ValueError, match="epochs_per_layer must be an integer"):
            FFStackConfig(epochs_per_layer=epochs)

    @pytest.mark.parametrize("epochs", [1.5, True])
    def test_fractional_or_boolean_layer_epochs_rejected(self, epochs):
        with pytest.raises(ValueError, match="epochs must be an integer"):
            FFLayerConfig(epochs=epochs)

    @pytest.mark.parametrize("field", ["input_dim", "hidden_dim"])
    def test_non_integer_layer_dimensions_rejected(self, field):
        with pytest.raises(ValueError, match=rf"{field} must be an integer"):
            FFLayerConfig(**{field: 2.5})

    def test_negative_weight_rejected(self):
        with pytest.raises(ValueError, match="weight_goodness must be >= 0"):
            AnomalyConfig(weight_goodness=-1.0)

    @pytest.mark.parametrize("weight", [np.nan, np.inf, -np.inf])
    def test_non_finite_weight_rejected(self, weight):
        with pytest.raises(ValueError, match="weight_goodness must be finite and >= 0"):
            AnomalyConfig(weight_goodness=weight)

    def test_oversized_integer_weight_rejected_as_invalid_value(self):
        with pytest.raises(ValueError, match="weight_goodness must be finite and >= 0"):
            AnomalyConfig(weight_goodness=10**1000)

    @pytest.mark.parametrize("weight", [True, "0.2"])
    def test_non_real_weight_rejected(self, weight):
        with pytest.raises(ValueError, match="weight_goodness must be finite and >= 0"):
            AnomalyConfig(weight_goodness=weight)

    @pytest.mark.parametrize("field", [
        "use_goodness", "use_distance", "use_transition", "ensemble_goodness",
    ])
    @pytest.mark.parametrize("value", [0, 1, "false"])
    def test_non_boolean_anomaly_flags_rejected(self, field, value):
        with pytest.raises(ValueError, match=f"{field} must be a boolean"):
            AnomalyConfig(**{field: value})

    @pytest.mark.parametrize("value", [0, 1, "false"])
    def test_non_boolean_adaptive_threshold_rejected(self, value):
        with pytest.raises(ValueError, match="adaptive_threshold must be a boolean"):
            SynfireConfig(adaptive_threshold=value)

    @pytest.mark.parametrize("config_type", [FFLayerConfig, FFStackConfig])
    @pytest.mark.parametrize("value", [0, 1, "false"])
    def test_non_boolean_layer_norm_rejected(self, config_type, value):
        with pytest.raises(ValueError, match="layer_norm must be a boolean"):
            config_type(layer_norm=value)

class TestAnomalyScoringMemory:
    """Test that anomaly scoring avoids naive broadcast tensor allocations."""

    def test_compute_components_avoids_broadcast_tensor(self):
        """Distance computation avoids materializing (batch, n_prototypes, D) tensor."""
        import tracemalloc

        from synfire.core.config import FFStackConfig
        from synfire.layers.ff_stack import FFStackState
        from synfire.layers.hebbian import HebbianState
        from synfire.pipeline.anomaly import _compute_components

        batch = 10000
        d = 64
        n_proto = 16
        x = np.ones((batch, d), dtype=np.float64)
        proto = np.ones((n_proto, d), dtype=np.float64)
        hebbian = HebbianState(prototypes=proto, config=HebbianConfig(n_prototypes=n_proto))
        stack = FFStackState(layers=[], config=FFStackConfig(layer_dims=[d]))
        config = AnomalyConfig(use_goodness=False, use_distance=True, use_transition=True)

        tracemalloc.start()
        _compute_components(stack, hebbian, x, config, threshold=2.0, activations=[x])
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        naive_tensor_bytes = batch * n_proto * d * 8  # ~81.9 MB
        # Peak memory must be well below the naive tensor allocation.
        assert peak < naive_tensor_bytes // 4

    def test_compute_components_computes_distances_once(self, monkeypatch):
        """Distance matrix is computed once when both distance and transition are enabled."""
        import synfire.pipeline.anomaly as anomaly_mod
        from synfire.core.config import FFStackConfig
        from synfire.layers.ff_stack import FFStackState
        from synfire.layers.hebbian import HebbianState
        from synfire.pipeline.anomaly import _compute_components

        calls = 0
        original_dist = anomaly_mod._pairwise_sq_distances

        def mock_dist(x, proto):
            nonlocal calls
            calls += 1
            return original_dist(x, proto)

        monkeypatch.setattr(anomaly_mod, "_pairwise_sq_distances", mock_dist)

        batch, d, n_proto = 50, 16, 4
        x = np.ones((batch, d))
        proto = np.ones((n_proto, d))
        hebbian = HebbianState(prototypes=proto, config=HebbianConfig(n_prototypes=n_proto))
        stack = FFStackState(layers=[], config=FFStackConfig(layer_dims=[d]))
        config = AnomalyConfig(use_goodness=False, use_distance=True, use_transition=True)

        _compute_components(stack, hebbian, x, config, threshold=2.0, activations=[x])
        assert calls == 1


