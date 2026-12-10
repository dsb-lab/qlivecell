import numpy as np
import pytest

from qlivecell.celltrack.core.segmentation.preprocessing import (
    check_preprocessing_args,
    preprocess_image,
    preprocess_planes,
)


def test_gamma_uses_the_same_pointwise_map_on_every_selected_plane():
    stack = np.arange(48, dtype=np.float32).reshape(2, 2, 3, 4) / 47
    native = stack.copy()
    ops = check_preprocessing_args([dict(method="gamma_correction", scope="plane", gamma=.5)])
    output = np.stack(list(preprocess_planes(stack, [1, 0, 1], ops)))
    np.testing.assert_array_equal(output, np.sqrt(stack[:, [1, 0, 1]]))
    np.testing.assert_array_equal(output, preprocess_image(stack[:, [1, 0, 1]], ops))
    np.testing.assert_array_equal(stack, native)
    assert output.dtype == np.float32


def test_gamma_runs_after_explicit_normalization():
    image = np.array([[-10, 0, 10]], dtype=np.int16)
    settings = [dict(method="minmax_normalizer", scope="plane"),
                dict(method="gamma_correction", scope="plane", gamma=2)]
    output = preprocess_image(image, check_preprocessing_args(settings))
    np.testing.assert_array_equal(output, [[0, .25, 1]])


def test_small_positive_gamma_preserves_zero():
    image = np.array([[0, .5, 1]], dtype=np.float16)
    ops = check_preprocessing_args([dict(method="gamma_correction", scope="plane", gamma=1e-80)])
    output = preprocess_image(image, ops)
    np.testing.assert_array_equal(output, [[0, 1, 1]])
    assert output.dtype == np.float32


@pytest.mark.parametrize("gamma", [0, -1, True, np.inf, np.nan])
def test_invalid_gamma_settings(gamma):
    with pytest.raises(ValueError, match="finite and positive"):
        check_preprocessing_args([dict(method="gamma_correction", scope="plane", gamma=gamma)])


def test_gamma_requires_finite_scaled_float_input():
    ops = check_preprocessing_args([dict(method="gamma_correction", scope="plane")])
    with pytest.raises(TypeError, match="floating intensities"):
        preprocess_image(np.array([[0, 1]], dtype=np.uint16), ops)
    for value in (np.nan, np.inf, -0.01, 1.01):
        with pytest.raises(ValueError, match="finite"):
            preprocess_image(np.array([[0, value]]), ops)
