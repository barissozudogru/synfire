import numpy as np
import pytest

from synfire.core.config import HebbianConfig
from synfire.layers.hebbian import (
    HebbianState,
    _pairwise_sq_distances,
    assign,
    distances_to_prototypes,
    init_hebbian,
    train_hebbian,
)


def _make_clustered_data(rng, n_per_cluster=100):
    """Create 3 well-separated clusters in 2D."""
    centers = np.array([[0.0, 0.0], [5.0, 5.0], [10.0, 0.0]])
    data = []
    for c in centers:
        data.append(rng.standard_normal((n_per_cluster, 2)) * 0.3 + c)
    return np.vstack(data), centers


class TestHebbianInit:
    def test_init_rejects_zero_features(self):
        with pytest.raises(ValueError, match="data must contain at least one feature"):
            init_hebbian(np.empty((3, 0)), HebbianConfig(n_prototypes=2))

    def test_finite_extreme_values_do_not_create_nan_sampling_probabilities(self):
        data = np.array([[1e200], [-1e200], [2e200]], dtype=np.float64)
        config = HebbianConfig(n_prototypes=2, seed=0)

        state = init_hebbian(data, config)

        assert np.all(np.isfinite(state.prototypes))

    def test_array_like_data_is_converted_before_validation(self):
        state = init_hebbian([[0.0, 0.0], [1.0, 1.0]], HebbianConfig(n_prototypes=1))

        assert state.prototypes.shape == (1, 2)

    def test_init_rejects_non_2d_data_with_clear_error(self):
        with pytest.raises(ValueError, match=r"data must be 2D"):
            init_hebbian(np.ones(3), HebbianConfig(n_prototypes=1))

    @pytest.mark.parametrize("invalid_value", [1.0 + 1.0j, np.nan, np.inf])
    def test_init_rejects_invalid_data(self, invalid_value):
        data = np.array([[invalid_value, 0.0]])

        with pytest.raises(ValueError, match="data must contain"):
            init_hebbian(data, HebbianConfig(n_prototypes=1))

    @pytest.mark.parametrize("lr", [np.nan, np.inf, -np.inf])
    def test_non_finite_learning_rate_raises(self, lr):
        with pytest.raises(ValueError, match="lr must be finite and > 0"):
            HebbianConfig(lr=lr)

    @pytest.mark.parametrize(
        ("field", "message"),
        [
            ("lr", "lr must be finite and > 0"),
            ("inhibition_strength", "inhibition_strength must be finite and >= 0"),
        ],
    )
    def test_oversized_integer_numeric_config_raises_value_error(self, field, message):
        with pytest.raises(ValueError, match=message):
            HebbianConfig(**{field: 10**1000})

    @pytest.mark.parametrize("inhibition_strength", [np.nan, np.inf, -np.inf])
    def test_non_finite_inhibition_strength_raises(self, inhibition_strength):
        with pytest.raises(ValueError, match="inhibition_strength must be finite and >= 0"):
            HebbianConfig(inhibition_strength=inhibition_strength)

    def test_prototype_count(self, rng):
        data = rng.standard_normal((100, 16))
        cfg = HebbianConfig(n_prototypes=5)
        state = init_hebbian(data, cfg)
        assert state.prototypes.shape == (5, 16)

    def test_prototypes_from_data(self, rng):
        data = rng.standard_normal((50, 8))
        cfg = HebbianConfig(n_prototypes=3)
        state = init_hebbian(data, cfg)
        # Each prototype should be a point from the data
        for p in state.prototypes:
            dists = np.sum((data - p) ** 2, axis=1)
            assert np.min(dists) < 1e-10


class TestAssign:
    def test_array_like_input_is_converted_before_validation(self, rng):
        state = init_hebbian(rng.standard_normal((4, 3)), HebbianConfig(n_prototypes=2))

        labels = assign(state, [[0.0, 0.0, 0.0]])

        assert labels.shape == (1,)

    def test_one_dimensional_input_raises_clear_error(self, rng):
        state = init_hebbian(rng.standard_normal((4, 3)), HebbianConfig(n_prototypes=2))

        with pytest.raises(ValueError, match=r"x must be 2D"):
            assign(state, np.ones(3))

    def test_assignment_shape(self, rng):
        data = rng.standard_normal((50, 8))
        cfg = HebbianConfig(n_prototypes=4)
        state = init_hebbian(data, cfg)
        labels = assign(state, data)
        assert labels.shape == (50,)
        assert np.all(labels >= 0) and np.all(labels < 4)

    def test_nearest_prototype(self):
        cfg = HebbianConfig(n_prototypes=2)
        from synfire.layers.hebbian import HebbianState

        state = HebbianState(
            prototypes=np.array([[0.0, 0.0], [10.0, 10.0]]),
            config=cfg,
        )
        x = np.array([[0.1, 0.1], [9.9, 9.9], [0.0, 0.0]])
        labels = assign(state, x)
        np.testing.assert_array_equal(labels, [0, 1, 0])

    def test_large_int64_values_keep_nearest_prototype_order(self):
        base = 2**53
        state = HebbianState(
            prototypes=np.array([[base], [base + 3]], dtype=np.int64),
            config=HebbianConfig(n_prototypes=2),
        )

        labels = assign(state, np.array([[base + 2]], dtype=np.int64))

        np.testing.assert_array_equal(labels, [1])


class TestDistances:
    def test_distances_preserve_large_integer_precision(self):
        base = 2**53
        state = HebbianState(
            prototypes=np.array([[base], [base + 3]], dtype=np.int64),
            config=HebbianConfig(n_prototypes=2),
        )

        distances = distances_to_prototypes(
            state, np.array([[base + 2]], dtype=np.int64)
        )

        np.testing.assert_array_equal(distances, [1])

    @pytest.mark.parametrize("array_name", ["x", "prototypes"])
    @pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
    def test_pairwise_sq_distances_rejects_non_finite_values(self, array_name, invalid_value):
        x = np.array([[invalid_value, 0.0]]) if array_name == "x" else np.zeros((1, 2))
        proto = np.zeros((1, 2))
        if array_name == "prototypes":
            proto[0, 0] = invalid_value

        with pytest.raises(ValueError, match="only finite values"):
            _pairwise_sq_distances(x, proto)

    @pytest.mark.parametrize("array_name", ["x", "prototypes"])
    def test_pairwise_sq_distances_rejects_complex_values(self, array_name):
        x = np.array([[1.0 + 1.0j, 0.0]]) if array_name == "x" else np.zeros((1, 2))
        proto = np.zeros((1, 2))
        if array_name == "prototypes":
            proto = np.array([[1.0 + 1.0j, 0.0]])

        with pytest.raises(ValueError, match="real numeric values"):
            _pairwise_sq_distances(x, proto)

    def test_pairwise_sq_distances_rejects_mismatched_feature_counts(self):
        x = np.ones((2, 3))
        proto = np.ones((4, 2))

        with pytest.raises(ValueError, match=r"same number of features"):
            _pairwise_sq_distances(x, proto)

    def test_distance_shape(self, rng):
        data = rng.standard_normal((30, 8))
        cfg = HebbianConfig(n_prototypes=3)
        state = init_hebbian(data, cfg)
        dists = distances_to_prototypes(state, data)
        assert dists.shape == (30,)
        assert np.all(dists >= 0)

    def test_pairwise_sq_distances_matches_broadcast(self, rng):
        """Pairwise squared distances match naive broadcasting."""
        x = rng.standard_normal((50, 16))
        proto = rng.standard_normal((6, 16))
        state = HebbianState(prototypes=proto, config=HebbianConfig(n_prototypes=6))

        diff = x[:, np.newaxis, :] - proto[np.newaxis, :, :]
        expected_dists = np.sum(diff ** 2, axis=2)
        expected_labels = np.argmin(expected_dists, axis=1)
        expected_min_dists = np.min(expected_dists, axis=1)

        got_dists = _pairwise_sq_distances(x, proto)
        got_labels = assign(state, x)
        got_min_dists = distances_to_prototypes(state, x)

        np.testing.assert_allclose(got_dists, expected_dists, atol=1e-12)
        np.testing.assert_array_equal(got_labels, expected_labels)
        np.testing.assert_allclose(got_min_dists, expected_min_dists, atol=1e-12)

    def test_pairwise_sq_distances_empty(self):
        """Empty batch returns empty distance array."""
        x = np.empty((0, 16))
        proto = np.ones((4, 16))
        state = HebbianState(prototypes=proto, config=HebbianConfig(n_prototypes=4))

        dists = _pairwise_sq_distances(x, proto)
        assert dists.shape == (0, 4)
        assert assign(state, x).shape == (0,)
        assert distances_to_prototypes(state, x).shape == (0,)

    def test_pairwise_sq_distances_non_negative(self, rng):
        """Distance values are non-negative even for near-identical rows."""
        proto = rng.standard_normal((5, 8))
        x = proto + rng.standard_normal((5, 8)) * 1e-9
        dists = _pairwise_sq_distances(x, proto)
        assert np.all(dists >= 0.0)

    def test_pairwise_sq_distances_promotes_integer_inputs_before_squaring(self):
        x = np.array([[4_000_000_000, 0]], dtype=np.int64)
        proto = np.array([[0, 0]], dtype=np.int64)

        dists = _pairwise_sq_distances(x, proto)

        np.testing.assert_allclose(dists, [[16e18]])

    def test_pairwise_sq_distances_handles_large_identical_finite_values(self):
        values = np.array([[1e200]])

        dists = _pairwise_sq_distances(values, values)

        np.testing.assert_array_equal(dists, [[0.0]])

    def test_pairwise_sq_distances_preserves_small_differences_at_large_scale(self):
        x = np.array([[1e150, 1e150]])
        offset = 1e140
        prototypes = np.array([[1e150, 1e150], [1e150 + offset, 1e150]])

        dists = _pairwise_sq_distances(x, prototypes)

        expected_distance = (prototypes[1, 0] - x[0, 0]) ** 2
        np.testing.assert_array_equal(dists, [[0.0, expected_distance]])

    def test_pairwise_sq_distances_accounts_for_high_dimensional_cancellation(self):
        x = np.full((1, 1024), 1e150)
        prototypes = x.copy()
        prototypes[0, :16] += 1e142

        dists = _pairwise_sq_distances(x, prototypes)

        expected_distance = np.sum((prototypes[0] - x[0]) ** 2)
        np.testing.assert_array_equal(dists, [[expected_distance]])

    def test_assign_preserves_nearest_prototype_when_distances_overflow(self):
        prototypes = np.array([[2e200], [1e200]])
        state = HebbianState(prototypes, HebbianConfig(n_prototypes=2))

        labels = assign(state, np.array([[0.0]]))

        np.testing.assert_array_equal(labels, [1])

    @pytest.mark.skipif(
        np.finfo(np.longdouble).max <= np.finfo(np.float64).max,
        reason="longdouble has no wider finite range than float64 on this platform",
    )
    def test_assign_preserves_nearest_prototype_for_wide_longdouble(self):
        prototypes = np.array(
            [[np.longdouble("2e400")], [np.longdouble("1e400")]],
            dtype=np.longdouble,
        )
        state = HebbianState(prototypes, HebbianConfig(n_prototypes=2))

        labels = assign(state, np.array([[np.longdouble(0)]], dtype=np.longdouble))

        np.testing.assert_array_equal(labels, [1])



class TestKmeansPlusPlusEdgeCases:
    def test_all_identical_data(self, rng):
        """k-means++ should not crash when all data points are identical."""
        data = np.ones((50, 8))
        cfg = HebbianConfig(n_prototypes=5, seed=42)
        state = init_hebbian(data, cfg)
        assert state.prototypes.shape == (5, 8)
        # All prototypes should be the same point
        for p in state.prototypes:
            np.testing.assert_allclose(p, 1.0)


class TestTrainHebbian:
    def test_scalar_data_raises_clear_shape_error(self, rng):
        state = init_hebbian(rng.standard_normal((10, 2)), HebbianConfig(n_prototypes=2))

        with pytest.raises(ValueError, match=r"data must be 2D"):
            train_hebbian(state, np.array(1.0))

    @pytest.mark.parametrize(
        "invalid_value", [np.nan, np.inf, 1.0 + 1.0j, "not numeric"]
    )
    def test_invalid_data_raises_from_train_preflight(self, rng, invalid_value):
        state = init_hebbian(rng.standard_normal((10, 2)), HebbianConfig(n_prototypes=2))
        data = np.array([[invalid_value, 0.0]])

        with pytest.raises(ValueError, match=r"data must contain"):
            train_hebbian(state, data)

    def test_empty_data_raises_clear_error(self, rng):
        state = init_hebbian(rng.standard_normal((10, 2)), HebbianConfig(n_prototypes=2))

        with pytest.raises(ValueError, match="data must contain at least one sample"):
            train_hebbian(state, np.empty((0, 2)))

    @pytest.mark.parametrize("batch_size", [True, 1.5])
    def test_non_integer_batch_size_raises(self, rng, batch_size):
        data = rng.standard_normal((10, 2))
        state = init_hebbian(data, HebbianConfig(n_prototypes=2))

        with pytest.raises(ValueError, match="batch_size must be an integer"):
            train_hebbian(state, data, batch_size=batch_size)

    @pytest.mark.parametrize("batch_size", [0, -1])
    def test_non_positive_batch_size_raises(self, rng, batch_size):
        data = rng.standard_normal((10, 2))
        state = init_hebbian(data, HebbianConfig(n_prototypes=2))

        with pytest.raises(ValueError, match="batch_size must be >= 1"):
            train_hebbian(state, data, batch_size=batch_size)

    def test_prototypes_converge_to_clusters(self, rng):
        data, true_centers = _make_clustered_data(rng)
        cfg = HebbianConfig(
            n_prototypes=3, lr=0.05, inhibition_strength=0.01, epochs=20, seed=42
        )
        state = init_hebbian(data, cfg)
        state = train_hebbian(state, data, batch_size=32)

        # Each true center should have a nearby prototype
        for center in true_centers:
            dists = np.sqrt(np.sum((state.prototypes - center) ** 2, axis=1))
            assert np.min(dists) < 2.0, f"No prototype near center {center}"

    def test_cluster_assignment_accuracy(self, rng):
        data, true_centers = _make_clustered_data(rng, n_per_cluster=200)
        cfg = HebbianConfig(
            n_prototypes=3, lr=0.05, inhibition_strength=0.01, epochs=30, seed=42
        )
        state = init_hebbian(data, cfg)
        state = train_hebbian(state, data, batch_size=32)

        labels = assign(state, data)
        # Points from the same true cluster should mostly get the same label
        for i in range(3):
            cluster_labels = labels[i * 200 : (i + 1) * 200]
            most_common = np.bincount(cluster_labels).argmax()
            purity = np.mean(cluster_labels == most_common)
            assert purity > 0.8, f"Cluster {i} purity too low: {purity}"
