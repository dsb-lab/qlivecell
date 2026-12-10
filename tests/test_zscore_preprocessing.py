from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from qlivecell.celltrack.core.segmentation.preprocessing import (
    check_preprocessing_args, preprocess_image, preprocess_planes,
)
from qlivecell.celltrack.core.segmentation.segmentation import cell_segmentation3D
from qlivecell.celltrack.core.segmentation.zscore import _zscore_moments


def settings(scope="plane"):
    return {"method": "zscore_normalizer", "scope": scope}


def standardize(data, axes):
    values = data.astype(np.float64)
    return (values - values.mean(axis=axes, keepdims=True)) / values.std(axis=axes, keepdims=True)


@pytest.mark.parametrize("dtype,out", [
    (np.bool_, np.float32), (np.uint8, np.float32), (np.int16, np.float32),
    (np.uint16, np.float32), (np.float16, np.float32), (np.float32, np.float32),
    (np.int32, np.float64), (np.uint32, np.float64), (np.int64, np.float64),
    (np.uint64, np.float64), (np.float64, np.float64),
])
def test_plane_dtype_population_and_ownership(dtype, out):
    image = np.array([[0, 0, 0, 1], [1, 0, 0, 0]], dtype=dtype)
    original = image.copy()
    result = preprocess_image(image, check_preprocessing_args([settings()]))
    assert result.dtype == out and result.shape == image.shape
    assert not np.shares_memory(result, image)
    np.testing.assert_array_equal(image, original)
    np.testing.assert_allclose(result, standardize(image, (0, 1)), atol=1e-7)
    assert result.min() < 0 and result.max() > 1
    assert abs(result.mean()) < 1e-7
    assert abs(result.std() - 1) < 1e-7


@pytest.mark.parametrize("scope", ["plane", "volume"])
def test_scopes_affine_channels_and_time_points(scope):
    z, c, y, x = np.indices((4, 2, 5, 6))
    signed = (-300 + 15*z + 200*c + 4*y - x + z*y).astype(np.int16)
    observations = [signed, 3 * signed + 800]
    axes = (-2, -1) if scope == "plane" else (0, 2, 3)
    channels = [1, 0, 1]
    ops = check_preprocessing_args([settings(scope)])
    for stack in observations:
        selected = stack[:, channels]
        expected = standardize(selected, axes)
        direct = preprocess_image(selected, ops)
        streamed = np.stack(list(preprocess_planes(stack, channels, ops)))
        np.testing.assert_allclose(direct, expected, atol=3e-7)
        np.testing.assert_array_equal(direct, streamed)
        np.testing.assert_allclose(direct.mean(axis=axes), 0, atol=1e-7)
        np.testing.assert_allclose(direct.std(axis=axes), 1, atol=1e-7)


@pytest.mark.parametrize("dtype,values", [
    (np.uint64, [2**64 - 4, 2**64 - 3, 2**64 - 1]),
    (np.int64, [-2**63, -2**63 + 1, -2**63 + 3]),
    (np.float64, [2.**53, 2.**53 + 2, 2.**53 + 6]),
    (np.float64, [0, np.finfo(np.float64).smallest_subnormal, 3*np.finfo(np.float64).smallest_subnormal]),
])
def test_narrow_ranges(dtype, values):
    image = np.array(values, dtype=dtype).reshape(3, 1, 1, 1)
    ops = check_preprocessing_args([settings("volume")])
    expected = standardize(np.array([0., 1., 3.]), (0,))
    np.testing.assert_allclose(preprocess_image(image, ops).ravel(), expected, atol=1e-15)
    np.testing.assert_allclose(np.array(list(preprocess_planes(image, [0], ops))).ravel(),
                               expected, atol=1e-15)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_opposite_extreme_values(dtype):
    big = np.finfo(dtype).max
    image = np.array([[[0, big, -big]], [[-big, -big, -big]]], dtype=dtype)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        actual = preprocess_image(image, check_preprocessing_args([settings()]))
    np.testing.assert_allclose(actual[:, 0], [[0, np.sqrt(1.5), -np.sqrt(1.5)], [0, 0, 0]],
                               atol=1e-7)


def test_constant_negative_and_blank_volume():
    stack = np.broadcast_to(np.array([0, -71], dtype=np.int32)[None, :, None, None], (5, 2, 3, 6))
    for scope in ("plane", "volume"):
        ops = check_preprocessing_args([settings(scope)])
        np.testing.assert_array_equal(preprocess_image(stack, ops), np.zeros_like(stack))
        np.testing.assert_array_equal(list(preprocess_planes(stack, None, ops)), np.zeros_like(stack))


def test_nonfinite_and_bad_parameters():
    with pytest.raises(ValueError, match="scope"):
        check_preprocessing_args([settings("time")])
    with pytest.raises(ValueError, match="Unknown"):
        check_preprocessing_args([dict(settings(), ddof=1)])
    with pytest.raises(TypeError, match="dtype"):
        preprocess_image(np.ones((2, 2), dtype=complex), check_preprocessing_args([settings()]))
    ops = check_preprocessing_args([settings("volume")])
    for value in (np.nan, np.inf, -np.inf):
        stack = np.array([1., 2., value]).reshape(3, 1, 1, 1)
        with pytest.raises(ValueError, match="finite"):
            preprocess_image(stack, ops)
        with pytest.raises(ValueError, match="finite"):
            next(preprocess_planes(stack, [0], ops))


def test_unequal_chunk_boundaries():
    values = np.array([0, 3, 4, 1, 2, 2, 8, 7, 5, 1], dtype=np.float64)
    minimum, maximum = np.float64(0), np.float64(8)
    expected = np.array([values.mean(), values.std()]) / 8
    for chunks in ([values], np.split(values, [1, 3, 7]), np.split(values, [5, 8, 9])):
        np.testing.assert_allclose(_zscore_moments(chunks, minimum, maximum), expected, atol=1e-15)


def test_streamed_path_and_sequential_statistics():
    rng = np.random.default_rng(42)
    stack = rng.integers(10, 2500, (4, 2, 7, 9), dtype=np.uint16)
    sequence = [
        {"method": "gaussian", "scope": "plane", "sigma": 1.2, "sigma_units": "px"},
        settings("volume"),
        settings(),
    ]
    blurred = gaussian_filter(stack, (0, 0, 1.2, 1.2), output=np.float32)
    expected_volume = standardize(blurred, (0, 2, 3))
    expected = standardize(expected_volume, (2, 3))

    # A final volume Z-score can use the streamed path without materializing
    # its normalized output. The preceding Gaussian runs before its statistics.
    ops = check_preprocessing_args(sequence[:2])
    with patch("qlivecell.celltrack.core.segmentation.preprocessing.zscore_normalizer") as materialize:
        actual = np.stack(list(preprocess_planes(stack, [1, 0, 1], ops)))
        materialize.assert_not_called()
    np.testing.assert_allclose(actual, expected_volume[:, [1, 0, 1]], atol=4e-7)
    ops = check_preprocessing_args(sequence)
    np.testing.assert_allclose(preprocess_image(stack, ops), expected, atol=6e-7)
    np.testing.assert_allclose(list(preprocess_planes(stack, None, ops)), expected, atol=6e-7)


@pytest.mark.parametrize("method", ["cellpose2D", "cellpose3D", "stardist2D", "stardist3D"])
def test_adapters_preserve_reference_and_geometry(method):
    z, c, y, x = np.indices((2, 2, 4, 6))
    stack = (900 + 50*z + 70*c + 3*y - x).astype(np.uint16)
    before = stack.copy()
    expected = standardize(stack[:, [1, 0]], (0, 2, 3))
    labels = np.zeros((2, 4, 6), dtype=np.uint16)
    labels[:, 1:3, 2:5] = 4
    direct = method.endswith("3D")
    star = method.startswith("stardist")
    calls = []

    def infer(image, **kwargs):
        wanted = expected if direct else expected[len(calls)]
        np.testing.assert_allclose(image, wanted, atol=3e-7)
        if star:
            assert kwargs["axes"] == ("ZCYX" if direct else "CYX")
        else:
            assert kwargs["channel_axis"] == (1 if direct else 0)
            assert kwargs.get("z_axis") == (0 if direct else None)
        assert not np.shares_memory(image, stack)
        calls.append(True)
        image.fill(0)
        return (labels if direct else labels[0]), {}

    model = SimpleNamespace(predict_instances=infer) if star else SimpleNamespace(eval=infer)
    ops = check_preprocessing_args([settings("volume")])
    if direct:
        image, channels = stack[:, [1, 0]], None
    else:
        image, channels = stack, [1, 0]
    outlines, masks, _ = cell_segmentation3D(
        image, dict(method=method, model=model), {},
        reference=stack, analysis_channel=0, channel_selection=channels, preprocessing_args=ops,
    )
    np.testing.assert_array_equal(stack, before)
    assert len(calls) == (1 if direct else 2)
    for z, (plane_masks, plane_outlines) in enumerate(zip(masks, outlines)):
        assert len(plane_masks) == len(plane_outlines) == 1
        np.testing.assert_array_equal(plane_masks[0], np.argwhere(labels[z] == 4)[:, ::-1])
        np.testing.assert_array_equal(plane_outlines[0], plane_masks[0])
