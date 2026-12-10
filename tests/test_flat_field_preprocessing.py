import numpy as np
import pytest

from qlivecell.celltrack.core.segmentation.preprocessing import (
    check_preprocessing_args,
    preprocess_image,
    preprocess_planes,
)


def test_flat_field_recovers_exact_signed_counts_and_streams():
    signal = np.arange(24, dtype=np.float32).reshape(2, 2, 2, 3) - 6
    gain = np.array([[[.5, 1, 1.5]]*2, [[1.5, 1, .5]]*2])
    dark = np.array([[[2, 4, 6]]*2, [[6, 4, 2]]*2])
    flat = 100 * gain + dark
    image = gain * signal + dark
    native = image.copy()
    settings = dict(method="flat_field_correction", scope="plane",
                    flat=flat[[1, 0]], dark=dark[[1, 0]], min_signal=20)
    ops = check_preprocessing_args([settings])
    streamed = np.stack(list(preprocess_planes(image, [1, 0], ops)))
    np.testing.assert_array_equal(streamed, signal[:, [1, 0]])
    np.testing.assert_array_equal(streamed, preprocess_image(image[:, [1, 0]], ops))
    np.testing.assert_array_equal(image, native)
    np.testing.assert_array_equal(flat, 100 * gain + dark)
    assert streamed.dtype == np.float64 and streamed.min() == -6


def test_volume_flat_field_uses_one_spatial_mean_per_channel():
    flat = np.array([[[[30, 60]]], [[[150, 210]]]], dtype=np.uint16)
    dark = np.full_like(flat, 10)
    ops = check_preprocessing_args([dict(method="flat_field_correction", scope="volume",
                                         flat=flat, dark=dark, min_signal=15)])
    np.testing.assert_allclose(preprocess_image(flat, ops), 102.5)


def test_flat_field_rejects_mismatched_images_and_insufficient_calibration_signal():
    flat = np.full((1, 3, 5), 10, dtype=np.uint16)
    settings = dict(method="flat_field_correction", scope="plane", flat=flat, dark=flat-8, min_signal=9)
    with pytest.raises(ValueError, match="reach min_signal"):
        check_preprocessing_args([settings])
    with pytest.raises(ValueError, match="same shape"):
        check_preprocessing_args([dict(settings, dark=np.zeros((1, 5, 3)))])
