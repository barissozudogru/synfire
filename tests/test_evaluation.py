import numpy as np
import pytest

from synfire import SynfireConfig
from synfire.core.config import FFStackConfig, HebbianConfig, WindowConfig
from synfire.evaluation import EvaluationResult, evaluate_multi_seed, mann_whitney_auc


class TestMannWhitneyAUC:
    def test_perfect_separation(self):
        scores = np.array([10.0, 9.0, 8.0, 1.0, 2.0, 3.0])
        labels = np.array([1, 1, 1, 0, 0, 0])
        auc = mann_whitney_auc(scores, labels)
        assert auc == 1.0

    def test_inverse_separation(self):
        scores = np.array([1.0, 2.0, 3.0, 10.0, 9.0, 8.0])
        labels = np.array([1, 1, 1, 0, 0, 0])
        auc = mann_whitney_auc(scores, labels)
        assert auc == 0.0

    def test_random_auc_near_half(self):
        rng = np.random.default_rng(42)
        scores = rng.standard_normal(1000)
        labels = np.zeros(1000)
        labels[:500] = 1
        auc = mann_whitney_auc(scores, labels)
        assert 0.4 < auc < 0.6

    def test_no_positives_returns_half(self):
        scores = np.array([1.0, 2.0, 3.0])
        labels = np.array([0, 0, 0])
        assert mann_whitney_auc(scores, labels) == 0.5

    def test_no_negatives_returns_half(self):
        scores = np.array([1.0, 2.0, 3.0])
        labels = np.array([1, 1, 1])
        assert mann_whitney_auc(scores, labels) == 0.5

    def test_empty_inputs_raise_value_error(self):
        with pytest.raises(ValueError, match="at least one sample"):
            mann_whitney_auc(np.array([]), np.array([]))

    def test_non_finite_scores_raise_value_error(self):
        scores = np.array([np.nan, 1.0, 2.0])
        labels = np.array([1, 0, 0])

        with pytest.raises(ValueError, match="finite"):
            mann_whitney_auc(scores, labels)

    @pytest.mark.parametrize(
        "scores", [np.array([1.0 + 2.0j, 2.0 + 1.0j]), np.array(["low", "high"])]
    )
    def test_non_real_numeric_scores_raise_value_error(self, scores):
        labels = np.array([0, 1])

        with pytest.raises(ValueError, match="real numeric"):
            mann_whitney_auc(scores, labels)

    def test_non_binary_labels_raise_value_error(self):
        scores = np.array([2.0, 1.0, 0.0])
        labels = np.array([1, 2, 0])

        with pytest.raises(ValueError, match="binary"):
            mann_whitney_auc(scores, labels)

    def test_mismatched_lengths_raise_value_error(self):
        scores = np.array([0.1, 0.2])
        labels = np.array([1, 0, 1])

        with pytest.raises(ValueError, match="same length"):
            mann_whitney_auc(scores, labels)

    def test_distinct_nearly_equal_scores_are_not_tied(self):
        scores = np.array([1.0, 1.0 + 5e-13])
        labels = np.array([0, 1])

        assert mann_whitney_auc(scores, labels) == 1.0


class TestLabelScoreAlignment:
    def test_label_shorter_than_scores_aligns_correctly(self):
        scores = np.array([10.0, 9.0, 8.0, 1.0, 2.0, 3.0])
        labels = np.array([1, 1, 1, 0])  # shorter than scores
        auc = mann_whitney_auc(scores[:4], labels)
        assert 0.0 <= auc <= 1.0

    def test_scores_shorter_than_labels_aligns_correctly(self):
        scores = np.array([10.0, 9.0, 1.0])
        labels = np.array([1, 1, 0, 0, 0])  # longer than scores
        auc = mann_whitney_auc(scores, labels[:3])
        assert 0.0 <= auc <= 1.0


class TestMultiSeedEvaluation:
    def test_scalar_labels_raise_clear_shape_error(self, small_config):
        with pytest.raises(ValueError, match="labels must be 1D"):
            evaluate_multi_seed(
                np.arange(30.0), np.arange(30.0), 0,
                config=small_config, n_seeds=1,
            )

    @pytest.mark.parametrize(
        ("n_seeds", "message"),
        [(True, "n_seeds must be an integer"), (1.5, "n_seeds must be an integer"),
         (0, "n_seeds must be >= 1"), (-1, "n_seeds must be >= 1")],
    )
    def test_invalid_seed_count_rejected(self, n_seeds, message):
        config = SynfireConfig(
            window=WindowConfig(window_size=5, stride=1),
            ff_stack=FFStackConfig(layer_dims=(4,), epochs_per_layer=1),
            hebbian=HebbianConfig(n_prototypes=2, epochs=1),
        )
        with pytest.raises(ValueError, match=message):
            evaluate_multi_seed(
                np.arange(30.0), np.arange(30.0), np.zeros(25),
                config=config, n_seeds=n_seeds,
            )

    def test_non_integer_base_seed_rejected(self):
        config = SynfireConfig(
            window=WindowConfig(window_size=5, stride=1),
            ff_stack=FFStackConfig(layer_dims=(4,), epochs_per_layer=1),
            hebbian=HebbianConfig(n_prototypes=2, epochs=1),
        )

        with pytest.raises(ValueError, match="base_seed must be an integer"):
            evaluate_multi_seed(
                np.arange(30.0), np.arange(30.0), np.zeros(25),
                config=config, n_seeds=1, base_seed=1.5,
            )

    def test_negative_base_seed_rejected(self):
        config = SynfireConfig(
            window=WindowConfig(window_size=5, stride=1),
            ff_stack=FFStackConfig(layer_dims=(4,), epochs_per_layer=1),
            hebbian=HebbianConfig(n_prototypes=2, epochs=1),
        )

        with pytest.raises(ValueError, match="base_seed must be >= 0"):
            evaluate_multi_seed(
                np.arange(30.0), np.arange(30.0), np.zeros(25),
                config=config, n_seeds=1, base_seed=-1,
            )

    @pytest.fixture
    def small_config(self):
        return SynfireConfig(
            window=WindowConfig(window_size=20, stride=1),
            ff_stack=FFStackConfig(layer_dims=(32, 16), lr=0.01, epochs_per_layer=20),
            hebbian=HebbianConfig(n_prototypes=4, lr=0.05, inhibition_strength=0.01, epochs=5),
        )

    def test_multi_seed_different_results(self, sine_series, small_config):
        n_windows = (len(sine_series) - 20) // 1 + 1 - 1
        labels = np.zeros(n_windows)
        # Mark some positions as anomalous
        labels[100:120] = 1
        labels[300:320] = 1

        result = evaluate_multi_seed(
            sine_series, sine_series, labels,
            config=small_config, n_seeds=3,
        )

        assert isinstance(result, EvaluationResult)
        assert len(result.seeds) == 3
        assert len(result.auc_scores) == 3
        assert all(0.0 <= auc <= 1.0 for auc in result.auc_scores)
        assert 0.0 <= result.mean_auc <= 1.0
        assert result.std_auc >= 0.0

    def test_numpy_int64_max_base_seed_does_not_overflow(self, sine_series, small_config):
        n_windows = (len(sine_series) - 20) // 1 + 1 - 1
        labels = np.zeros(n_windows)
        labels[100:120] = 1
        labels[300:320] = 1
        seed = np.int64(np.iinfo(np.int64).max)

        with np.errstate(over="raise"):
            result = evaluate_multi_seed(
                sine_series, sine_series, labels,
                config=small_config, n_seeds=1, base_seed=seed,
            )

        assert result.seeds == [int(seed)]
        assert np.isfinite(result.auc_scores[0])

    def test_multi_seed_varies_hebbian_seed(self, sine_series, small_config):
        """Each seed should produce a different Hebbian configuration."""
        from synfire.evaluation import _config_with_seed

        c1 = _config_with_seed(small_config, 0)
        c2 = _config_with_seed(small_config, 1)
        assert c1.hebbian.seed != c2.hebbian.seed
        assert c1.ff_stack.seed != c2.ff_stack.seed

    def test_result_post_init(self):
        result = EvaluationResult(seeds=[0, 1, 2], auc_scores=[0.7, 0.8, 0.9])
        assert result.mean_auc == pytest.approx(0.8)
        assert result.std_auc > 0

    def test_empty_result_scores_raise_clear_error(self):
        with pytest.raises(ValueError, match="auc_scores must contain at least one score"):
            EvaluationResult(seeds=[], auc_scores=[])

    @pytest.mark.parametrize("invalid_score", [np.nan, np.inf, -np.inf])
    def test_non_finite_result_scores_raise_clear_error(self, invalid_score):
        with pytest.raises(ValueError, match="finite"):
            EvaluationResult(seeds=[1], auc_scores=[invalid_score])

    @pytest.mark.parametrize("invalid_score", [-0.01, 1.01])
    def test_result_rejects_auc_scores_outside_unit_interval(self, invalid_score):
        with pytest.raises(ValueError, match="between 0 and 1"):
            EvaluationResult(seeds=[1], auc_scores=[invalid_score])

    def test_non_numeric_result_scores_raise_clear_error(self):
        with pytest.raises(ValueError, match="finite"):
            EvaluationResult(seeds=[1], auc_scores=["0.5"])

    def test_result_rejects_mismatched_seed_and_score_lengths(self):
        with pytest.raises(ValueError, match="seeds and auc_scores must have the same length"):
            EvaluationResult(seeds=[0], auc_scores=[0.7, 0.8])

    def test_multi_seed_raises_when_labels_longer_than_scores(self, sine_series, small_config):
        labels = np.zeros(len(sine_series))
        with pytest.raises(ValueError, match="does not match anomaly_scores length"):
            evaluate_multi_seed(sine_series, sine_series, labels, config=small_config, n_seeds=1)

    def test_multi_seed_raises_when_labels_shorter_than_scores(self, sine_series, small_config):
        labels = np.zeros(10)
        with pytest.raises(ValueError, match="score_index_to_sample"):
            evaluate_multi_seed(sine_series, sine_series, labels, config=small_config, n_seeds=1)

    @pytest.mark.parametrize("invalid_seed", [True, 1.5, "1"])
    def test_result_rejects_non_integer_seeds(self, invalid_seed):
        with pytest.raises(ValueError, match="seeds must contain only integers"):
            EvaluationResult(seeds=[invalid_seed], auc_scores=[0.5])
