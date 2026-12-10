import numpy as np
import pytest

from qlivecell.celltrack.core.segmentation.preprocessing import (
    check_preprocessing_args,
    preprocess_image,
    preprocess_planes,
)


def test_attenuation_recovers_intrinsic_differences_by_depth_and_channel():
    signal = np.arange(60, dtype=np.float32).reshape(3, 2, 2, 5) - 6
    transmission = np.array([[1, 1], [.5, .25], [.25, .125]])
    image = signal * transmission[:, :, None, None]
    native = image.copy()
    settings = dict(method="depth_attenuation", scope="volume",
                    transmission=transmission[:, [1, 0]], min_transmission=.1)
    ops = check_preprocessing_args([settings], spatial_shape=(3, 2, 5))
    expected = signal[:, [1, 0]]
    np.testing.assert_array_equal(preprocess_image(image[:, [1, 0]], ops), expected)
    np.testing.assert_array_equal(np.stack(list(preprocess_planes(image, [1, 0], ops))), expected)
    np.testing.assert_array_equal(image, native)


def test_attenuation_rejects_mismatched_and_low_transmission_profiles():
    profile = np.array([[1.], [.4], [.2]])
    settings = dict(method="depth_attenuation", scope="volume", transmission=profile,
                    min_transmission=.15)
    with pytest.raises(ValueError, match="between"):
        check_preprocessing_args([dict(settings, min_transmission=.3)])
    with pytest.raises(ValueError, match="one entry"):
        check_preprocessing_args([settings], spatial_shape=(4, 2, 5))
    with pytest.raises(ValueError, match="native Z"):
        check_preprocessing_args([settings], make_isotropic=True)
    ops = check_preprocessing_args([settings])
    with pytest.raises(ValueError, match="ZC dimensions"):
        preprocess_image(np.ones((3, 2, 2, 5)), ops)
