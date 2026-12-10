import numpy as np
import pytest
from scipy.stats import median_abs_deviation

from qlivecell.celltrack.core.segmentation.preprocessing import (
    check_preprocessing_args,
    preprocess_image,
    preprocess_planes,
)


@pytest.mark.parametrize("scope,axes", [("plane", (-2, -1)), ("volume", (0, 2, 3))])
def test_robust_zscore_matches_scipy_and_preserves_input(scope, axes):
    rng = np.random.default_rng(42)
    stack = rng.integers(-100, 110, (3, 2, 9, 5), dtype=np.int16)
    stack[0, 0, 0, 0] = 30000
    native = stack.copy()
    selected = stack[:, [1, 0]]
    ops = check_preprocessing_args([dict(method="robust_zscore_normalizer", scope=scope)])
    medians = np.median(selected, axis=axes, keepdims=True)
    scales = median_abs_deviation(selected, axis=axes, scale="normal")
    scales = scales[..., None, None] if scope == "plane" else scales[None, :, None, None]
    np.testing.assert_allclose(preprocess_image(selected, ops), (selected - medians) / scales)
    output = np.stack(list(preprocess_planes(stack, [1, 0], ops)))
    np.testing.assert_array_equal(output, preprocess_image(selected, ops))
    np.testing.assert_array_equal(stack, native)
    assert output.dtype == np.float64 and output[0, 1, 0, 0] > 100


def test_robust_zscore_handles_constant_and_rejects_nonconstant_zero_mad():
    ops = check_preprocessing_args([dict(method="robust_zscore_normalizer", scope="plane")])
    np.testing.assert_array_equal(preprocess_image(np.full((3, 4), -2.), ops), 0)
    with pytest.raises(ValueError, match="nonconstant intensities with zero MAD"):
        preprocess_image(np.array([[0, 0, 0, 0, 7]], dtype=np.uint16), ops)


def test_robust_zscore_retains_small_signed_contrasts():
    image = np.array([[-2e-40, -1e-40, 0, 1e-40, 2e-40]], dtype=np.float32)
    ops = check_preprocessing_args([dict(method="robust_zscore_normalizer", scope="plane")])
    np.testing.assert_allclose(preprocess_image(image, ops),
                               [[-1.34898, -.67449, 0, .67449, 1.34898]], atol=2e-5)


def test_robust_zscore_preserves_the_midpoint_between_wide_integer_counts():
    image = np.array([[2**53 - 1, 2**53]], dtype=np.uint64)
    ops = check_preprocessing_args([dict(method="robust_zscore_normalizer", scope="plane")])
    np.testing.assert_allclose(preprocess_image(image, ops), [[-.67448975, .67448975]])


def test_robust_zscore_rejects_nonfinite_intensity_and_bad_scope():
    ops = check_preprocessing_args([dict(method="robust_zscore_normalizer", scope="volume")])
    with pytest.raises(ValueError, match="volume scope requires ZCYX"):
        preprocess_image(np.zeros((3, 4)), ops)
    with pytest.raises(ValueError, match="finite"):
        preprocess_image(np.full((2, 1, 3, 4), np.nan), ops)
