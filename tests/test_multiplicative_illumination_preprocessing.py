import numpy as np
import pytest

from qlivecell.celltrack.core.segmentation.preprocessing import (
    check_preprocessing_args,
    preprocess_image,
    preprocess_planes,
)


def test_plane_gain_correction_recovers_counts_in_selected_channel_order():
    signal = np.arange(48, dtype=np.float32).reshape(2, 2, 3, 4) - 5
    gain = np.array([[[.25, .5, 1, 2]]*3, [[1, .5, .25, 2]]*3])
    image = signal * gain
    native = image.copy()
    settings = dict(method="multiplicative_illumination", scope="plane", gain=gain[[1, 0]], min_gain=.2)
    ops = check_preprocessing_args([settings], spatial_shape=(2, 3, 4))
    expected = signal[:, [1, 0]]
    np.testing.assert_array_equal(preprocess_image(image[:, [1, 0]], ops), expected)
    np.testing.assert_array_equal(np.stack(list(preprocess_planes(image, [1, 0], ops))), expected)
    np.testing.assert_array_equal(image, native)


def test_volume_gain_correction_preserves_axial_differences():
    signal = np.arange(24, dtype=np.float64).reshape(2, 1, 3, 4)
    gain = np.ones_like(signal)
    gain[1] = .125
    settings = dict(method="multiplicative_illumination", scope="volume", gain=gain, min_gain=.1)
    ops = check_preprocessing_args([settings])
    output = np.stack(list(preprocess_planes(signal * gain, None, ops)))
    np.testing.assert_array_equal(output, signal)
    assert output.dtype == np.float64


def test_gain_correction_requires_in_range_aligned_calibration():
    gain = np.ones((1, 5, 6))
    settings = dict(method="multiplicative_illumination", scope="plane", gain=gain, min_gain=.2)
    with pytest.raises(ValueError, match="min_gain"):
        check_preprocessing_args([dict(settings, gain=gain/10)])
    with pytest.raises(ValueError, match="spatial shape"):
        check_preprocessing_args([settings], spatial_shape=(2, 6, 5))
    ops = check_preprocessing_args([settings])
    with pytest.raises(ValueError, match="match the image"):
        preprocess_image(np.zeros((2, 5, 6)), ops)
