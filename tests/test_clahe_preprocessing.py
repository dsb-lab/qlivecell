import numpy as np
import pytest
from skimage.exposure import equalize_adapthist

from qlivecell.celltrack.core.segmentation.preprocessing import (
    check_preprocessing_args,
    preprocess_image,
    preprocess_planes,
)


def test_plane_clahe_matches_grayscale_reference_and_streams():
    rng = np.random.default_rng(42)
    stack = rng.integers(0, 4096, (3, 2, 13, 17), dtype=np.uint16)
    native = stack.copy()
    ops = check_preprocessing_args(
        [dict(method="clahe", scope="plane", kernel_size=(5, 7), clip_limit=.03, nbins=64)]
    )
    output = np.stack(list(preprocess_planes(stack, [1, 0, 1], ops)))
    np.testing.assert_array_equal(output, preprocess_image(stack[:, [1, 0, 1]], ops))
    for z, plane in enumerate(stack):
        for i, channel in enumerate((1, 0, 1)):
            expected = equalize_adapthist(plane[channel], (5, 7), .03, 64)
            np.testing.assert_array_equal(output[z, i], expected)
    np.testing.assert_array_equal(stack, native)
    assert output.dtype == np.float64 and output.min() == 0 and output.max() == 1


def test_volume_clahe_handles_narrow_x_without_rgb_conversion():
    rng = np.random.default_rng(25)
    stack = rng.random((5, 2, 9, 4), dtype=np.float32)
    ops = check_preprocessing_args(
        [dict(method="clahe", scope="volume", kernel_size=(3, 5, 2), nbins=32)]
    )
    output = preprocess_image(stack, ops)
    for channel in range(stack.shape[1]):
        # A permuted volume has its nine-pixel Y axis in the last position.
        reference = equalize_adapthist(stack[:, channel].transpose(0, 2, 1), (3, 2, 5), .01, 32)
        # Changing interpolation order can round one internal grey level differently.
        np.testing.assert_allclose(output[:, channel], reference.transpose(0, 2, 1), atol=1e-4)
    np.testing.assert_array_equal(output, np.stack(list(preprocess_planes(stack, None, ops))))
    assert output.dtype == np.float32


def test_clahe_constant_and_explicit_signed_input_scaling():
    settings = dict(method="clahe", scope="plane", kernel_size=3)
    constant = np.full((1, 5, 7), .4, dtype=np.float32)
    np.testing.assert_array_equal(preprocess_image(constant, check_preprocessing_args([settings])), 1)
    image = np.linspace(-1, 1, 35, dtype=np.float32).reshape(1, 5, 7)
    with pytest.raises(ValueError, match="floating intensities"):
        preprocess_image(image, check_preprocessing_args([settings]))
    ops = check_preprocessing_args([dict(method="minmax_normalizer", scope="plane"), settings])
    expected = equalize_adapthist((image[0] + 1) / 2, (3, 3))
    np.testing.assert_array_equal(preprocess_image(image, ops)[0], expected)


@pytest.mark.parametrize("overrides", [
    dict(scope="row"), dict(kernel_size=(4,)), dict(kernel_size=True),
    dict(clip_limit=1.1), dict(nbins=0),
])
def test_invalid_clahe_settings(overrides):
    settings = dict(method="clahe", scope="plane", kernel_size=3)
    settings.update(overrides)
    with pytest.raises(ValueError):
        check_preprocessing_args([settings])


def test_clahe_rejects_nonfinite_values_and_oversized_tiles():
    ops = check_preprocessing_args([dict(method="clahe", scope="plane", kernel_size=3)])
    with pytest.raises(ValueError, match="finite"):
        preprocess_image(np.full((4, 5), np.inf), ops)
    with pytest.raises(ValueError, match="fit"):
        preprocess_image(np.zeros((2, 2)), ops)
