import numpy as np
import pytest
from scipy.ndimage import grey_closing
from skimage.morphology import disk

from qlivecell.celltrack.core.segmentation.preprocessing import (
    check_preprocessing_args,
    preprocess_image,
    preprocess_planes,
)


def test_black_tophat_recovers_dark_features_and_streams():
    stack = np.full((2, 2, 9, 10), 80, dtype=np.uint16)
    stack[0, 0, 3:6, 3:6] = 15
    stack[1, 1, 2:5, 6:8] = 5
    native = stack.copy()
    ops = check_preprocessing_args([dict(method="black_tophat", scope="plane", radius=3, radius_units="px")])
    output = np.stack(list(preprocess_planes(stack, [1, 0], ops)))
    np.testing.assert_array_equal(output, preprocess_image(stack[:, [1, 0]], ops))
    for z, plane in enumerate(stack[:, [1, 0]]):
        for channel, region in enumerate(plane):
            np.testing.assert_array_equal(output[z, channel], grey_closing(region, footprint=disk(3)) - region)
    np.testing.assert_array_equal(stack, native)
    assert output.dtype == np.uint16 and output.max() == 75


def test_black_tophat_volume_and_signed_constant_padding():
    image = np.full((5, 1, 9, 9), 20, dtype=np.int16)
    image[2, 0, 4, 4] = -70
    settings = dict(method="black_tophat", scope="volume", radius=2, mode="constant", cval=-80)
    ops = check_preprocessing_args([settings], voxel_size=(2, 1, 1))
    z, y, x = np.ogrid[-1:2, -2:3, -2:3]
    footprint = 4*z**2 + y**2 + x**2 <= 4
    expected = grey_closing(image[:, 0], footprint=footprint, mode="constant", cval=-80) - image[:, 0]
    output = preprocess_image(image, ops)
    np.testing.assert_array_equal(output[:, 0], expected)
    np.testing.assert_array_equal(output, np.stack(list(preprocess_planes(image, None, ops))))
    assert output.dtype == np.int32 and output.min() < 0 and output.max() == 90


def test_black_tophat_oversized_reflection_and_white_tophat_duality():
    image = np.array([[[4, 80, 42], [120, -30, 5], [0, -20, 85]]], dtype=np.float64)
    settings = dict(method="black_tophat", scope="plane", radius=4, radius_units="px")
    ops = check_preprocessing_args([settings])
    padded = np.pad(image[0], 8, mode="symmetric")
    expected = grey_closing(padded, footprint=disk(4))[8:-8, 8:-8] - image[0]
    black = preprocess_image(image, ops)
    np.testing.assert_array_equal(black[0], expected)
    settings["method"] = "white_tophat"
    np.testing.assert_array_equal(black, preprocess_image(-image, check_preprocessing_args([settings])))


def test_black_tophat_rejects_bad_scope_and_footprint():
    settings = dict(method="black_tophat", scope="plane", radius=.5, radius_units="px")
    with pytest.raises(ValueError, match="neighbouring"):
        check_preprocessing_args([settings])
    with pytest.raises(ValueError, match="scope"):
        check_preprocessing_args([dict(settings, scope="channel")])
