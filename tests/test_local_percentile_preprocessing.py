import numpy as np
import pytest

from qlivecell.celltrack.core.segmentation.preprocessing import (
    check_preprocessing_args,
    preprocess_image,
    preprocess_planes,
)


def test_local_percentile_interpolates_between_overlapping_windows():
    image = np.array([[0, 2, 4, 6, 8, 10]], dtype=np.uint16)
    args = dict(method="local_percentile_normalizer", scope="plane", radius=(1, 2),
                pmin=0, pmax=100, min_span=1)
    # Anchors at x=0, 2, 4, 5 give lower [0, 0, 4, 6]
    # and upper [4, 8, 10, 10], with linear interpolation in between.
    expected = [[0, 2/6, 4/8, 4/7, 4/6, 1]]
    np.testing.assert_allclose(preprocess_image(image, check_preprocessing_args([args])), expected)
    np.testing.assert_array_equal(image, [[0, 2, 4, 6, 8, 10]])


def test_local_percentile_reuses_spatial_statistics_only_within_the_scope():
    signal = np.arange(60, dtype=np.float32).reshape(3, 1, 4, 5)
    stack = np.concatenate((signal, 3*signal - 20), axis=1)
    settings = dict(method="local_percentile_normalizer", radius=2, min_span=1)
    plane = check_preprocessing_args([dict(settings, scope="plane")])
    volume = check_preprocessing_args([dict(settings, scope="volume")])
    for ops in (plane, volume):
        output = preprocess_image(stack[:, [1, 0]], ops)
        np.testing.assert_allclose(output[:, 0], output[:, 1])
        np.testing.assert_array_equal(output, np.stack(list(preprocess_planes(stack, [1, 0], ops))))
        assert output.dtype == np.float64
    assert not np.allclose(preprocess_image(stack, plane), preprocess_image(stack, volume))


def test_local_percentile_uses_explicit_contrast_floor_and_rejects_bad_settings():
    settings = dict(method="local_percentile_normalizer", scope="plane", radius=3, pmin=0, pmax=100, min_span=20)
    ops = check_preprocessing_args([settings])
    image = np.array([[3, 5]], dtype=np.int16)
    np.testing.assert_allclose(preprocess_image(image, ops), [[0, .1]])
    np.testing.assert_array_equal(preprocess_image(np.full((3, 4), 500), ops), 0)
    with pytest.raises(ValueError, match="min_span"):
        check_preprocessing_args([dict(settings, min_span=0)])
    with pytest.raises(ValueError, match="finite"):
        preprocess_image(np.array([[np.inf, 0]]), ops)
