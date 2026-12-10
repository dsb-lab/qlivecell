import numpy as np
import pytest
from skimage.filters import difference_of_gaussians

from qlivecell.celltrack.core.segmentation.preprocessing import (
    check_preprocessing_args,
    preprocess_image,
    preprocess_planes,
)


@pytest.mark.parametrize("scope,sigmas", [("plane", (1.2, 2.4)), ("volume", ((.6, 1.2, 2.4), (1.2, 2.4, 4.8)))])
def test_difference_of_gaussians_matches_skimage_and_keeps_native_pixels(scope, sigmas):
    image = np.full((5, 2, 11, 13), -2., dtype=np.float64)
    image[2, 0, 5, 6] = 100
    native = image.copy()
    low, high = sigmas
    settings = dict(method="difference_of_gaussians", scope=scope, low_sigma=low, high_sigma=high, sigma_units="px")
    ops = check_preprocessing_args([settings])
    output = preprocess_image(image, ops)
    for channel in range(2):
        if scope == "volume":
            expected = difference_of_gaussians(image[:, channel], low, high, mode="reflect")
            np.testing.assert_array_equal(output[:, channel], expected)
        else:
            for z in range(len(image)):
                expected = difference_of_gaussians(image[z, channel], low, high, mode="reflect")
                np.testing.assert_array_equal(output[z, channel], expected)
    np.testing.assert_array_equal(output, np.stack(list(preprocess_planes(image, None, ops))))
    np.testing.assert_array_equal(image, native)
    assert output.min() < 0 and output.max() > 0


def test_difference_of_gaussians_resolves_physical_axes_and_rejects_reversed_order():
    settings = dict(method="difference_of_gaussians", scope="volume", low_sigma=2, high_sigma=4)
    ops = check_preprocessing_args([settings], voxel_size=(4, 1, .5))
    assert ops[0]["low_sigma"] == (.5, 2, 4)
    assert ops[0]["high_sigma"] == (1, 4, 8)
    with pytest.raises(ValueError, match="low_sigma <= high_sigma"):
        check_preprocessing_args([dict(settings, high_sigma=1)], voxel_size=(4, 1, .5))
