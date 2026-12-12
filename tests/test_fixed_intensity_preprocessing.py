from unittest.mock import patch

import numpy as np
import pytest
import tifffile
from scipy import ndimage as ndi
from skimage.filters import sobel
from skimage.util import img_as_float32

from qlivecell import cellSegTrack
from qlivecell.celltrack.core.segmentation.preprocessing import (
    check_preprocessing_args,
    preprocess_image,
    preprocess_planes,
)
from qlivecell.celltrack.core.segmentation.sobel import sobel2D


DTYPES = [np.bool_, np.uint8, np.uint16, np.uint32, np.uint64,
          np.int8, np.int16, np.int32, np.int64, np.float16, np.float32, np.float64]


@pytest.mark.parametrize("dtype", DTYPES)
def test_dtype_range_conversion_matches_skimage(dtype):
    kind = np.dtype(dtype).kind
    if kind in "iu":
        limits = np.iinfo(dtype)
        values = [limits.min, limits.min + 1, 0, limits.max // 2, limits.max - 1, limits.max]
    elif kind == "b":
        values = [False, True]
    else:
        values = [-3.5, 0, .3, 5.2]
    image = np.array([values], dtype=dtype)
    original = image.copy()
    operations = check_preprocessing_args([dict(method="dtype_range_to_float32", scope="plane")])
    result = preprocess_image(image, operations)
    np.testing.assert_array_equal(result, img_as_float32(image))
    np.testing.assert_array_equal(image, original)
    assert result.dtype == np.float32
    assert np.shares_memory(result, image) == (dtype is np.float32)
    if kind == "i":
        assert result[0, 0] == result[0, 1] == -1
    if kind == "u" and image.itemsize >= 4:
        assert result[0, -2] == result[0, -1] == 1
    if kind == "f":
        assert result[0, 0] == -3.5 and result[0, -1] > 1


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("gain", [.7, 1.3])
def test_intensity_gain_preserves_the_working_precision(dtype, gain):
    kind = np.dtype(dtype).kind
    if kind == "b":
        values = [False, True, True]
    elif kind == "u":
        values = [0, 3, 255]
    elif kind == "i":
        values = [-120, 0, 120]
    else:
        values = [-.7321, .12345678, 4.50001]
    image = np.array([values], dtype=dtype)
    original = image.copy()
    options = dict(method="intensity_gain", scope="volume", gain=gain)
    result = preprocess_image(image, check_preprocessing_args([options]))
    expected_dtype = np.float32 if dtype in (np.float16, np.float32) else np.float64
    np.testing.assert_array_equal(result, image.astype(expected_dtype) * gain)
    np.testing.assert_array_equal(image, original)
    assert result.dtype == expected_dtype and not np.shares_memory(result, image)


@pytest.mark.parametrize("dtype", DTYPES)
def test_intensity_clip_uses_explicit_fractional_bounds(dtype):
    kind = np.dtype(dtype).kind
    if kind == "b":
        values = [False, True, True]
    elif kind == "u":
        values = [0, 2, 5]
    elif kind == "i":
        values = [-4, 2, 5]
    else:
        values = [-.4, .7123456, 3.2]
    image = np.array([values], dtype=dtype)
    original = image.copy()
    lower = -.25 if kind in "if" else .25
    upper = .75 if kind == "b" else 2.5
    options = dict(method="intensity_clip", scope="plane", lower=lower, upper=upper)
    result = preprocess_image(image, check_preprocessing_args([options]))
    expected_dtype = np.float32 if dtype in (np.float16, np.float32) else np.float64
    np.testing.assert_array_equal(result, np.clip(image.astype(expected_dtype), lower, upper))
    np.testing.assert_array_equal(image, original)
    assert result.dtype == expected_dtype and not np.shares_memory(result, image)


def test_intensity_clip_equal_bounds():
    image = np.array([[-2, 0, .25, 4]], dtype=np.float64)
    operations = check_preprocessing_args([dict(method="intensity_clip", scope="volume", lower=.5, upper=.5)])
    np.testing.assert_array_equal(preprocess_image(image, operations), [[.5, .5, .5, .5]])


@pytest.mark.parametrize("options", [
    dict(method="dtype_range_to_float32"),
    dict(method="dtype_range_to_float32", scope="volume", dtype="float64"),
    dict(method="intensity_gain", scope="time", gain=2),
    dict(method="intensity_gain", scope="plane"),
    dict(method="intensity_gain", scope="plane", gain=False),
    dict(method="intensity_gain", scope="plane", gain=0),
    dict(method="intensity_gain", scope="plane", gain=-1),
    dict(method="intensity_gain", scope="plane", gain=np.inf),
    dict(method="intensity_gain", scope="plane", gain=2, offset=0),
    dict(method="intensity_clip", scope="plane", upper=1),
    dict(method="intensity_clip", scope="plane", lower=1, upper=0),
    dict(method="intensity_clip", scope="plane", lower=0, upper=np.nan),
    dict(method="intensity_clip", scope="plane", lower=False, upper=1),
    dict(method="intensity_clip", scope="plane", lower=0, upper=2**53 + 1),
    dict(method="intensity_clip", scope="time", lower=0, upper=1),
])
def test_invalid_fixed_intensity_settings(options):
    with pytest.raises(ValueError):
        check_preprocessing_args([options])


@pytest.mark.parametrize("method, options", [
    ("intensity_gain", dict(gain=2)),
    ("intensity_clip", dict(lower=0, upper=1)),
])
@pytest.mark.parametrize("image", [
    np.array([[np.inf]]), np.array([[np.nan]]), np.array([[2**53 + 1]], dtype=np.uint64),
])
def test_gain_and_clip_reject_invalid_intensities(method, options, image):
    operations = check_preprocessing_args([dict(method=method, scope="plane", **options)])
    with pytest.raises(ValueError, match="finite intensities|integer counts"):
        preprocess_image(image, operations)


@pytest.mark.parametrize("options, value, message", [
    (dict(method="intensity_gain", gain=1e40), 1, "gain exceeds"),
    (dict(method="intensity_gain", gain=2), np.finfo(np.float32).max, "overflow"),
    (dict(method="intensity_clip", lower=-1e40, upper=1), 0, "bounds exceed"),
    (dict(method="intensity_clip", lower=0, upper=1e40), 1, "bounds exceed"),
])
def test_fixed_intensity_overflow_is_explicit(options, value, message):
    image = np.array([[value]], dtype=np.float32)
    operations = check_preprocessing_args([dict(scope="plane", **options)])
    with pytest.raises(FloatingPointError, match=message):
        preprocess_image(image, operations)


@pytest.mark.parametrize("scope", ["plane", "volume"])
@pytest.mark.parametrize("dtype", [np.uint16, np.int16, np.float32, np.float64])
def test_fixed_sobel_preparation_on_selected_channels(scope, dtype):
    rng = np.random.default_rng(42)
    if np.dtype(dtype).kind in "iu":
        limit = np.iinfo(dtype)
        stack = rng.integers(limit.min, limit.max, (3, 2, 13, 19), dtype=dtype)
    else:
        stack = rng.uniform(-.4, 1.2, (3, 2, 13, 19)).astype(dtype)
    native = stack.copy()
    options = [
        dict(method="dtype_range_to_float32", scope=scope),
        dict(method="gaussian", scope="plane", sigma=1.3, sigma_units="px"),
        dict(method="intensity_gain", scope=scope, gain=1.3),
        dict(method="intensity_clip", scope=scope, lower=0, upper=1),
    ]
    operations = check_preprocessing_args(options)
    streamed = np.stack(list(preprocess_planes(stack, [1, 0, 1], operations)))
    volume = preprocess_image(stack[:, [1, 0, 1]], operations)
    for z in range(len(stack)):
        for channel, original_channel in enumerate([1, 0, 1]):
            expected = ndi.gaussian_filter(img_as_float32(stack[z, original_channel]), 1.3)
            expected = np.clip(expected * 1.3, 0, 1)
            np.testing.assert_array_equal(streamed[z, channel], expected)
            np.testing.assert_array_equal(volume[z, channel], expected)
            np.testing.assert_array_equal(sobel(streamed[z, channel]), sobel(expected))
    np.testing.assert_array_equal(stack, native)


def test_plane_operations_stream_in_order_and_keep_the_reference():
    stack = np.full((3, 2, 4, 7), 64, dtype=np.uint8)
    stack[:, 1] = 192
    native = stack.copy()
    operations = check_preprocessing_args([
        dict(method="dtype_range_to_float32", scope="plane"),
        dict(method="intensity_gain", scope="plane", gain=2),
        dict(method="intensity_clip", scope="plane", lower=0, upper=1),
        dict(method="intensity_gain", scope="plane", gain=.5),
    ])
    with patch("qlivecell.celltrack.core.segmentation.preprocessing.preprocess_image", wraps=preprocess_image) as run:
        planes = preprocess_planes(stack, [1, 0], operations, native_reference=stack)
        assert run.call_count == 0
        plane = next(planes)
        assert run.call_count == 1 and run.call_args.args[0].shape == (2, 4, 7)
        assert len(list(planes)) == 2 and run.call_count == 3
    np.testing.assert_array_equal(plane, np.clip(img_as_float32(stack[0, [1, 0]]) * 2, 0, 1) * .5)
    np.testing.assert_array_equal(stack, native)


def test_fixed_transformation_sequence_through_sobel_segmentation(tmp_path):
    image = np.zeros((31, 47), dtype=np.uint16)
    image[6:24, 10:34] = 45000
    source = tmp_path / "source.ome.tif"
    tifffile.imwrite(source, image, ome=True, photometric="minisblack", metadata={"axes": "YX"})
    results = tmp_path / "results"
    tracker = cellSegTrack(
        source, str(results), segmentation_args=dict(method="sobel2D"),
        preprocessing_args=[
            dict(method="dtype_range_to_float32", scope="plane"),
            dict(method="gaussian", scope="plane", sigma=1.3, sigma_units="px"),
            dict(method="intensity_gain", scope="plane", gain=1.3),
            dict(method="intensity_clip", scope="plane", lower=0, upper=1),
        ],
    )
    tracker.cell_segmentation()
    expected = ndi.gaussian_filter(img_as_float32(image), 1.3)
    expected = sobel2D(np.clip(expected * 1.3, 0, 1)[None])
    assert expected.any()
    np.testing.assert_array_equal(np.load(results / "0.npy")[0] > 0, expected > 0)
    np.testing.assert_array_equal(tifffile.imread(source), image)


def test_fixed_intensity_operation_respects_last_spatial_step():
    with pytest.raises(ValueError, match="must be last"):
        check_preprocessing_args([
            dict(method="spatial_resampling", scope="plane", scale=2),
            dict(method="intensity_gain", scope="plane", gain=2),
        ], spatial_shape=(1, 4, 7))
