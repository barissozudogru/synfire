import numpy as np

from synfire.core.backend import backend


def test_sigmoid_preserves_fractional_values_for_integer_input():
    values = backend.sigmoid(np.array([0, 2], dtype=np.int64))

    np.testing.assert_allclose(values, [0.5, 1.0 / (1.0 + np.exp(-2.0))])


def test_relu_preserves_large_unsigned_integer_values():
    values = np.array([2**60 + 1], dtype=np.uint64)

    result = backend.relu(values)

    assert result.dtype == values.dtype
    np.testing.assert_array_equal(result, values)


def test_relu_preserves_boolean_dtype():
    values = np.array([False, True], dtype=np.bool_)

    result = backend.relu(values)

    assert result.dtype == values.dtype
    np.testing.assert_array_equal(result, values)
