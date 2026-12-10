import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from qlivecell.celltrack.core.segmentation.preprocessing import (
    check_preprocessing_args,
    preprocess_image,
    preprocess_planes,
)


def test_unsharp_mask_matches_gaussian_formula_and_streams():
    stack = np.zeros((2, 2, 11, 13), dtype=np.uint16)
    stack[0, 0, 4:7, 5:8] = 100
    stack[1, 1, 2:8, 3:10] = 250
    native = stack.copy()
    settings = dict(method="unsharp_mask", scope="plane", sigma=1.5, sigma_units="px", amount=.8)
    ops = check_preprocessing_args([settings])
    selected = stack[:, [1, 0]].astype(np.float64)
    expected = selected + .8 * (selected - gaussian_filter(selected, (0, 0, 1.5, 1.5)))
    output = np.stack(list(preprocess_planes(stack, [1, 0], ops)))
    np.testing.assert_array_equal(output, preprocess_image(stack[:, [1, 0]], ops))
    np.testing.assert_allclose(output, expected)
    np.testing.assert_array_equal(stack, native)
    assert output.min() < 0 and output.max() > 250


def test_unsharp_mask_volume_uses_calibrated_axis_scales():
    image = np.zeros((5, 2, 5, 7), dtype=np.float64)
    image[2, 0, 2, 3] = 20
    image[:, 1] = -4
    settings = dict(method="unsharp_mask", scope="volume", sigma=2)
    ops = check_preprocessing_args([settings], voxel_size=(4, 2, 1))
    expected = 2 * image - gaussian_filter(image, (.5, 0, 1., 2.))
    output = preprocess_image(image, ops)
    np.testing.assert_allclose(output, expected)
    # Gaussian accumulation can round a constant channel.
    np.testing.assert_allclose(output[:, 1], -4, rtol=np.finfo(np.float64).eps, atol=0)
    assert output[1, 0, 2, 3] < 0


def test_unsharp_mask_validates_amount_and_finite_values():
    settings = dict(method="unsharp_mask", scope="plane", sigma=2, sigma_units="px")
    for amount in (True, np.inf, -.1):
        with pytest.raises(ValueError, match="amount"):
            check_preprocessing_args([dict(settings, amount=amount)])
    ops = check_preprocessing_args([settings])
    with pytest.raises(ValueError, match="finite"):
        preprocess_image(np.full((1, 5, 5), np.inf), ops)
