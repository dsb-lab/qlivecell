import numpy as np
import pytest

from qlivecell.celltrack.core.segmentation.preprocessing import (
    check_preprocessing_args,
    preprocess_image,
    preprocess_planes,
)


def test_invert_signed_counts_without_changing_channels_or_native_input():
    stack = np.array([[[[-10, 0, 5]], [[2, 4, 8]]],
                      [[[1, 2, 3]], [[-8, -4, 0]]]], dtype=np.int16)
    native = stack.copy()
    ops = check_preprocessing_args([dict(method="intensity_inversion", scope="plane", low=-10, high=8)])
    output = np.stack(list(preprocess_planes(stack, [1, 0], ops)))
    np.testing.assert_array_equal(output, -2 - stack[:, [1, 0]].astype(np.float64))
    np.testing.assert_array_equal(preprocess_image(output, ops), stack[:, [1, 0]])
    np.testing.assert_array_equal(stack, native)
    assert output.dtype == np.float64


def test_invert_camera_counts_against_explicit_range():
    image = np.array([[10, 25, 50]], dtype=np.uint16)
    ops = check_preprocessing_args([dict(method="intensity_inversion", scope="plane", low=0, high=255)])
    np.testing.assert_array_equal(preprocess_image(image, ops), [[245, 230, 205]])


def test_invert_scaled_input_and_wide_signed_float_interval():
    image = np.array([[0, .25, 1]], dtype=np.float32)
    options = dict(method="intensity_inversion", scope="plane", low=0, high=1)
    np.testing.assert_array_equal(preprocess_image(image, check_preprocessing_args([options])), [[1, .75, 0]])
    limit = np.finfo(np.float64).max
    image = np.array([[-limit, 0, limit]])
    options.update(low=-limit, high=limit)
    np.testing.assert_array_equal(preprocess_image(image, check_preprocessing_args([options])), [[limit, 0, -limit]])


@pytest.mark.parametrize("low,high", [(None, 1), (0, 0), (1, 0), (0, np.inf), (False, 1), (0, 2**54)])
def test_invalid_inversion_bounds(low, high):
    with pytest.raises(ValueError):
        check_preprocessing_args([dict(method="intensity_inversion", scope="plane", low=low, high=high)])


def test_inversion_rejects_out_of_range_values():
    ops = check_preprocessing_args([dict(method="intensity_inversion", scope="plane", low=0, high=1)])
    with pytest.raises(ValueError, match="inside"):
        preprocess_image(np.array([[np.nan]]), ops)
    with pytest.raises(ValueError, match="inside"):
        preprocess_image(np.array([[2]], dtype=np.uint8), ops)
    with pytest.raises(ValueError, match="integer input"):
        preprocess_image(np.array([[2**53 + 1]], dtype=np.uint64), ops)
