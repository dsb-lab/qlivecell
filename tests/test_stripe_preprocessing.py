import numpy as np
import pytest

from qlivecell.celltrack.core.segmentation.preprocessing import (
    check_preprocessing_args,
    preprocess_image,
    preprocess_planes,
)


def test_stripe_removal_corrects_additive_rows_and_preserves_a_local_structure():
    signal = np.full((2, 2, 9, 17), 25, dtype=np.int16)
    signal[:, 0, 3:6, 5:9] += 65
    signal[:, 1, 4, 3:10] += 20
    degraded = signal.copy()
    degraded[0, 0, 2] += 80
    degraded[1, 1, 5:7] -= 40
    native = degraded.copy()
    settings = dict(method="stripe_removal", scope="plane", direction="X", radius=3)
    ops = check_preprocessing_args([settings])
    restored = np.stack(list(preprocess_planes(degraded, [1, 0], ops)))
    np.testing.assert_array_equal(restored, signal[:, [1, 0]])
    np.testing.assert_array_equal(restored, preprocess_image(degraded[:, [1, 0]], ops))
    np.testing.assert_array_equal(degraded, native)
    assert restored.dtype == np.float64


def test_stripe_removal_honors_axis_and_cannot_distinguish_a_true_full_line():
    image = np.full((1, 11, 12), 10, dtype=np.float32)
    image[0, :, 3] -= 6
    image[0, :, 7] += 15
    settings = dict(method="stripe_removal", scope="plane", radius=2)
    vertical = check_preprocessing_args([dict(settings, direction="Y")])
    horizontal = check_preprocessing_args([dict(settings, direction="X")])
    np.testing.assert_array_equal(preprocess_image(image, vertical), 10)
    np.testing.assert_array_equal(preprocess_image(image, horizontal), image)


def test_stripe_removal_rejects_unsupported_scope_and_direction():
    settings = dict(method="stripe_removal", scope="plane", radius=2, direction="X")
    with pytest.raises(ValueError, match="scope"):
        check_preprocessing_args([dict(settings, scope="volume")])
    with pytest.raises(ValueError, match="direction"):
        check_preprocessing_args([dict(settings, direction="Z")])
