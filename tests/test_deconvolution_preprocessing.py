import numpy as np
import pytest
from scipy.signal import convolve, convolve2d

from qlivecell.celltrack.core.segmentation.preprocessing import (
    check_preprocessing_args,
    preprocess_image,
    preprocess_planes,
)


def test_richardson_lucy_one_iteration_zero_boundary_and_native_units():
    image = np.full((2, 2, 7, 9), 12, dtype=np.uint16)
    image[0, 1, 2:5, 3:6] = 80
    native = image.copy()
    psf = np.array([[0, 1, 0], [1, 6, 2], [0, 1, 1]], dtype=np.float64)
    settings = dict(method="deconvolution", scope="plane", psf=psf, num_iter=1)
    ops = check_preprocessing_args([settings])
    kernel = psf / psf.sum()
    initial = np.full(image.shape[-2:], .5)
    projected = convolve2d(initial, kernel, mode="same") + 1e-12
    output = np.stack(list(preprocess_planes(image, [1, 0], ops)))
    np.testing.assert_array_equal(output, preprocess_image(image[:, [1, 0]], ops))
    for z, region in enumerate(image[:, [1, 0]]):
        for channel, plane in enumerate(region):
            expected = initial * convolve2d(plane / projected, kernel[::-1, ::-1], mode="same")
            np.testing.assert_allclose(output[z, channel], expected)
    np.testing.assert_array_equal(image, native)
    assert output.dtype == np.float64 and output.max() > 1


def test_deconvolution_volume_uses_calibrated_axial_psf():
    image = np.zeros((5, 1, 5, 7))
    image[2, 0, 2, 3] = 70
    psf = np.array([.15, .7, .15])[:, None, None]
    blurred = convolve(image[:, 0], psf, mode="same")[:, None]
    ops = check_preprocessing_args([dict(method="deconvolution", scope="volume", psf=psf, num_iter=6)])
    output = preprocess_image(blurred, ops)
    assert np.unravel_index(output.argmax(), output.shape) == (2, 0, 2, 3)
    assert np.linalg.norm(output - image) < np.linalg.norm(blurred - image)


def test_deconvolution_requires_positive_psf_and_nonnegative_input():
    settings = dict(method="deconvolution", scope="plane", psf=np.ones((3, 3)))
    with pytest.raises(ValueError, match="positive mass"):
        check_preprocessing_args([dict(settings, psf=np.zeros((3, 3)))])
    with pytest.raises(ValueError, match="odd"):
        check_preprocessing_args([dict(settings, psf=np.ones((2, 3)))])
    ops = check_preprocessing_args([settings])
    with pytest.raises(ValueError, match="nonnegative"):
        preprocess_image(np.full((4, 5), -1), ops)
