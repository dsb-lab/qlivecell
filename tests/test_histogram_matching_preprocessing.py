import numpy as np
import pytest

from qlivecell.celltrack.core.segmentation.preprocessing import (
    check_preprocessing_args,
    preprocess_image,
    preprocess_planes,
)


def test_histogram_matching_uses_reference_cumulative_quantiles():
    image = np.array([[0, 0, 2, 2**45]], dtype=np.uint64)
    reference = np.array([[[-10, 0, 10]]])
    ops = check_preprocessing_args([dict(method="histogram_matching", scope="plane", reference=reference)])
    output = preprocess_image(image, ops)
    # Source CDF levels 1/2, 3/4 and 1 map to -5, 2.5 and 10.
    np.testing.assert_allclose(output, [[-5, -5, 2.5, 10]])
    assert output.dtype == np.float64


def test_histogram_matching_streams_channels_in_model_order():
    stack = np.array([[[[0, 1, 2]], [[2, 1, 0]]],
                      [[[1, 0, 2]], [[0, 2, 1]]]], dtype=np.uint16)
    native = stack.copy()
    reference = np.array([[[10, 20, 30]], [[-8, -4, 0]]])
    ops = check_preprocessing_args([dict(method="histogram_matching", scope="plane", reference=reference)])
    output = np.stack(list(preprocess_planes(stack, [1, 0], ops)))
    np.testing.assert_array_equal(output, preprocess_image(stack[:, [1, 0]], ops))
    np.testing.assert_array_equal(output[0, 0], [[30, 20, 10]])
    np.testing.assert_array_equal(output[1, 1], [[-4, -8, 0]])
    np.testing.assert_array_equal(stack, native)
    np.testing.assert_array_equal(reference, [[[10, 20, 30]], [[-8, -4, 0]]])


def test_volume_histogram_matching_pools_z_quantiles():
    image = np.array([[[[1, 5]]], [[[0, 2]]]])
    reference = np.array([[[[-4, -2, 14, 18]]]])
    ops = check_preprocessing_args([dict(method="histogram_matching", scope="volume", reference=reference)])
    out = preprocess_image(image, ops)
    np.testing.assert_array_equal(out, [[[[-2, 18]]], [[[-4, 14]]]])
    np.testing.assert_array_equal(np.stack(list(preprocess_planes(image, None, ops))), out)


def test_histogram_matching_validates_reference_shape_channels_and_values():
    settings = dict(method="histogram_matching", scope="plane")
    with pytest.raises(ValueError, match="CYX plane"):
        check_preprocessing_args([dict(settings, reference=np.zeros((3, 4)))])
    with pytest.raises(ValueError, match="finite"):
        check_preprocessing_args([dict(settings, reference=np.full((1, 3, 4), np.nan))])
    ops = check_preprocessing_args([dict(settings, reference=np.zeros((2, 3, 4)))])
    with pytest.raises(ValueError, match="same number"):
        preprocess_image(np.zeros((1, 3, 4)), ops)
